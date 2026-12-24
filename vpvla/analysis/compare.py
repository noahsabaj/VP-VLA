"""Composable Run loader, paired statistical comparisons, Holm families, and offline ASM scoring.

Replaces the 18 one-off legacy `score_*.py` scripts: everyday comparisons run from the CLI
(`vpvla summarize`, `vpvla compare`), while formal pre-registered studies take ~40 lines on
top of `Run`, `compare_runs` and `offline_asm_eval`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vpvla.codec import differences, flat
from vpvla.controllers.selector import TwoModelASM, first_look
from vpvla.scenes import TASKS
from vpvla.schema import EpisodeRecord, load_episodes, matched_keys, read_manifest
from vpvla.spec import Manifest

from .stats import bootstrap_interval, cluster_bootstrap_interval, sign_flip, unit_sums

UnitMode = Literal["episode", "index"]

# Settings that choose the trials, which are matched one by one, or only how they are executed and recorded.
_TRIALS = ("name", "tasks", "layouts", "execution", "save_videos", "record_demos")


class Run:
    """In-memory view of one unified run directory (`run.json` + `episodes.jsonl`)."""

    def __init__(self, path: str | Path, manifest: Manifest | None, records: list[EpisodeRecord]) -> None:
        self.path = Path(path)
        self.manifest = manifest
        self.records = list(records)
        self.by_key: dict[tuple[str, int], EpisodeRecord] = {(r.task, r.episode_id): r for r in self.records}

    @classmethod
    def load(cls, path: str | Path) -> Run:
        root = Path(path)
        return cls(root, read_manifest(root), load_episodes(root))

    @property
    def name(self) -> str:
        return self.manifest.spec.name if self.manifest else self.path.name

    @property
    def tasks(self) -> list[str]:
        present = {r.task for r in self.records}
        ordered = [t for t in TASKS if t in present]
        extras = sorted(present - set(ordered))
        return ordered + extras

    def per_task_rates(self) -> dict[str, tuple[int, int, float]]:
        out: dict[str, tuple[int, int, float]] = {}
        for task in self.tasks:
            recs = [r for r in self.records if r.task == task]
            ok = sum(1 for r in recs if r.success)
            out[task] = (ok, len(recs), ok / len(recs) if recs else float("nan"))
        return out

    def failure_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for r in self.records:
            if not r.success:
                reason = r.controller.get("failure") or r.controller.get("end") or "failed"
                counts[str(reason)] += 1
        return dict(counts.most_common())

    def summary_lines(self) -> list[str]:
        ctrl = type(self.manifest.spec.controller).__name__ if self.manifest else "unknown"
        ok = sum(1 for r in self.records if r.success)
        n = len(self.records)
        mean_wall = float(np.mean([r.wall_seconds for r in self.records])) if n else 0.0
        lines = [
            f"Run: {self.name} ({ctrl}) — {ok}/{n} ({100 * ok / n if n else 0.0:.1f}%), mean {mean_wall:.1f}s/ep",
            "| Task | Success | Rate |",
            "|---|---:|---:|",
        ]
        for task, (t_ok, t_n, rate) in self.per_task_rates().items():
            short = TASKS[task].short_name if task in TASKS else task
            lines.append(f"| {short} ({task}) | {t_ok}/{t_n} | {100 * rate:.1f}% |")
        failures = self.failure_counts()
        if failures:
            top = ", ".join(f"{k}: {v}" for k, v in list(failures.items())[:6])
            lines.append(f"Failures: {top}")
        return lines


@dataclass
class PairComparison:
    """Exact paired comparison between two arms (`new - base`) over matched episodes."""

    label: str
    new_name: str
    base_name: str
    n_episodes: int
    n_units: int
    new_rate: float
    base_rate: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    units_up: int
    units_down: int
    unit_mode: UnitMode = "episode"
    n_dropped: int = 0
    # Set for an exploratory comparison: the reasons why the runs are not comparable, or () when none was found.
    exploratory: tuple[str, ...] | None = None

    def format_line(self, *, significant: bool | None = None) -> str:
        if self.exploratory is not None:
            reasons = "; ".join(self.exploratory) or "requested, although the recorded provenance matches"
            sig = f" [exploratory, no significance claim: {reasons}]"
        else:
            sig = "" if significant is None else (" [SIGNIFICANT]" if significant else " [ns]")
        dropped = f"; {self.n_dropped} matched eps dropped (index not in every task)" if self.n_dropped else ""
        return (
            f"{self.label}: {100 * self.new_rate:.1f}% vs {100 * self.base_rate:.1f}% "
            f"({100 * self.diff:+.1f} pp, 95% CI {100 * self.ci_low:+.1f} to {100 * self.ci_high:+.1f}; "
            f"{self.n_episodes} eps, {self.n_units} units: {self.units_up} up, {self.units_down} down; "
            f"exact p = {self.p_value:.3g}{dropped}){sig}"
        )


def _complete_keys(
    new_map: dict[tuple[str, int], float],
    base_map: dict[tuple[str, int], float],
    unit_mode: UnitMode,
) -> list[tuple[str, int]]:
    shared = sorted(set(new_map) & set(base_map))
    if unit_mode == "episode":
        return shared
    # Cluster by episode_id: keep only episode indices present across ALL shared tasks in both runs
    tasks = sorted({t for t, _ in shared})
    by_idx: dict[int, list[tuple[str, int]]] = {}
    for t, e in shared:
        by_idx.setdefault(e, []).append((t, e))
    return [k for e in sorted(by_idx) if len(by_idx[e]) == len(tasks) for k in by_idx[e]]


def compare_arms(
    new_outcomes: dict[tuple[str, int], float],
    base_outcomes: dict[tuple[str, int], float],
    *,
    label: str = "comparison",
    new_name: str = "new",
    base_name: str = "base",
    unit_mode: UnitMode = "episode",
    draws: int = 10000,
    seed: int = 0,
) -> PairComparison:
    """Compare two outcome dicts `{(task, episode_id): success_float}` with exact sign-flip + bootstrap CI.

    Outcomes have no provenance, so nothing here checks that the two arms are comparable. `compare_runs` does.
    """
    keys = _complete_keys(new_outcomes, base_outcomes, unit_mode)
    if not keys:
        raise ValueError(f"{label}: no matched episodes between {new_name!r} and {base_name!r}")
    y_new = np.array([float(new_outcomes[k]) for k in keys], dtype=np.float64)
    y_base = np.array([float(base_outcomes[k]) for k in keys], dtype=np.float64)
    d = y_new - y_base
    if unit_mode == "episode":
        strata = np.array([k[0] for k in keys])
        lo, hi = bootstrap_interval(d, strata, draws=draws, seed=seed)
        per = d
    else:
        units = np.array([str(k[1]) for k in keys])
        lo, hi = cluster_bootstrap_interval(d, units, draws=draws, seed=seed)
        per = unit_sums(d, units)
    p = sign_flip(per, scale=1)
    return PairComparison(
        label=label,
        new_name=new_name,
        base_name=base_name,
        n_episodes=len(keys),
        n_units=len(per),
        new_rate=float(y_new.mean()),
        base_rate=float(y_base.mean()),
        diff=float(d.mean()),
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        units_up=int((per > 0).sum()),
        units_down=int((per < 0).sum()),
        unit_mode=unit_mode,
    )


def _choice(run: Manifest, role: str) -> Any:
    """The settings that name an input. The lab names all others, whose bytes must therefore be the same in both runs."""
    if role.startswith("policy"):
        settings = flat(run.spec.policy)
        return {name: value for name, value in settings.items() if name == "kind" or isinstance(value, Path)}
    return run.spec.controller.model if role == "selector" else None


def confounds(new: Manifest, base: Manifest, reworded: int = 0) -> Iterator[str]:
    """Reasons why a difference in success may not come from the settings in which two runs differ.

    `reworded` is the number of trials with another instruction.
    """
    for run in (new, base):
        if not (run.code.clean and run.simulator_code.clean):
            yield f"Modified or unknown source revision in {run.spec.name}"
    if new.code.sha256 != base.code.sha256:
        yield "different source digests"
    if new.simulator_code != base.simulator_code:
        yield "different simulators"
    shared = new.environment.keys() & base.environment.keys()
    if changed := differences(*(flat({role: run.environment[role] for role in shared}) for run in (base, new))):
        yield f"different software ({', '.join(changed)})"
    for role in sorted(new.inputs.keys() & base.inputs.keys()):
        if new.inputs[role].sha256 != base.inputs[role].sha256 and _choice(new, role) == _choice(base, role):
            yield f"different {role} files under the same settings"
    if reworded:
        same = {name: getattr(base.spec, name) for name in (*_TRIALS, "instructions")}
        if new.spec.instructions == base.spec.instructions or replace(new.spec, **same) != base.spec:
            yield f"different instructions in {reworded} trials, and not as the only change"


def compare_runs(
    new_run: Run,
    base_run: Run,
    *,
    label: str | None = None,
    unit_mode: UnitMode = "episode",
    draws: int = 10000,
    seed: int = 0,
    allow_partial: bool = False,
    exploratory: bool = False,
) -> PairComparison:
    """Compare two `Run` objects on their matched episodes.

    The runs must come from the same clean code and simulator and may differ only in their settings. Otherwise, or
    without provenance, the comparison needs `exploratory`, and the result then states the reasons instead of a
    significance. Trials on different layouts are never paired.

    `unit_mode='index'` can only use episode indices present in every task. Losing matched episodes
    that way is an error unless `allow_partial` is set, and the result then reports how many were lost.
    """
    matched = matched_keys(new_run.by_key, base_run.by_key, allow_partial=allow_partial)
    if new_run.manifest and base_run.manifest:
        reworded = sum(new_run.by_key[k].instruction != base_run.by_key[k].instruction for k in matched)
        found = list(confounds(new_run.manifest, base_run.manifest, reworded))
    else:
        unread = [run.name for run in (new_run, base_run) if not run.manifest]
        found = [f"{name} has no provenance that this version reads" for name in unread]
    if found and not exploratory:
        raise ValueError(
            f"{new_run.name} and {base_run.name} are not comparable: {'; '.join(found)}. "
            "Use --exploratory (exploratory=True) to compare them without a significance claim"
        )
    new_map = {k: float(r.success) for k, r in new_run.by_key.items()}
    base_map = {k: float(r.success) for k, r in base_run.by_key.items()}
    dropped = len(matched) - len(_complete_keys(new_map, base_map, unit_mode))
    if dropped and not allow_partial:
        raise ValueError(
            f"{dropped} of {len(matched)} matched episodes have an index that is not in every task; "
            "use --unit episode, or --allow-partial to drop them"
        )
    comparison = compare_arms(
        new_map,
        base_map,
        label=label or f"{new_run.name} vs {base_run.name}",
        new_name=new_run.name,
        base_name=base_run.name,
        unit_mode=unit_mode,
        draws=draws,
        seed=seed,
    )
    return replace(comparison, n_dropped=dropped, exploratory=tuple(found) if exploratory else None)


def offline_asm_eval(
    planner_run: Run,
    policy_run: Run,
    asm: TwoModelASM,
) -> dict[str, Any]:
    """Score a trained TwoModelASM offline on paired planner & policy Runs."""
    keys = matched_keys(planner_run.by_key, policy_run.by_key, same_instruction=True)
    planner_out: dict[tuple[str, int], float] = {}
    policy_out: dict[tuple[str, int], float] = {}
    asm_out: dict[tuple[str, int], float] = {}
    oracle_out: dict[tuple[str, int], float] = {}
    choices: dict[tuple[str, int], str] = {}
    for k in keys:
        pr, vr = planner_run.by_key[k], policy_run.by_key[k]
        decision = asm.decide(first_look(pr.controller), k[0], pr.instruction)
        choice = str(decision["choice"])
        choices[k] = choice
        yp, yv = float(pr.success), float(vr.success)
        planner_out[k] = yp
        policy_out[k] = yv
        asm_out[k] = yp if choice == "planner" else yv
        oracle_out[k] = max(yp, yv)
    planner_share = float(np.mean([c == "planner" for c in choices.values()]))
    return {
        "n_episodes": len(keys),
        "planner_rate": float(np.mean(list(planner_out.values()))),
        "policy_rate": float(np.mean(list(policy_out.values()))),
        "asm_rate": float(np.mean(list(asm_out.values()))),
        "oracle_rate": float(np.mean(list(oracle_out.values()))),
        "planner_share": planner_share,
        "outcomes": {"planner": planner_out, "policy": policy_out, "asm": asm_out, "oracle": oracle_out},
        "choices": choices,
    }
