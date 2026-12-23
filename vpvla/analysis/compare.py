"""Composable Run loader, paired statistical comparisons, Holm families, and offline ASM scoring.

Replaces the 18 one-off legacy `score_*.py` scripts: everyday comparisons run from the CLI
(`vpvla summarize`, `vpvla compare`), while formal pre-registered studies take ~40 lines on
top of `Run`, `compare_runs`, `holm_report`, and `offline_asm_eval`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vpvla.controllers.selector import ENERGY_PLANNER_KJ, ENERGY_VLA_KJ, TwoModelASM
from vpvla.environment import difference
from vpvla.provenance import require_clean
from vpvla.scenes import TASKS
from vpvla.schema import EpisodeRecord, RunManifest, load_episodes, matched_keys, read_manifest

from .stats import bootstrap_interval, cluster_bootstrap_interval, holm, sign_flip, unit_sums

UnitMode = Literal["episode", "index"]

# The settings that choose each recorded model input. When two runs both load an input, its bytes may differ only if
# one of these settings does, because that difference is then what the comparison is about.
_INPUT_SETTINGS: dict[str, tuple[str, ...]] = {
    "vlm": ("policy.vlm_extra_args",),
    "vp_sam": ("policy.sam_extra_args",),
    "planner_sam": ("planner.sam_extra_args", "policy.sam_extra_args"),
    "depth": ("planner.depth_model",),
    "depth_bank": (),
    "selector": ("selector_path",),
    "policy": ("policy.kind", "policy.ckpt_path", "policy.policy_extra_args"),
}
# Settings that choose the trials, which are matched one by one, or only how they are executed and recorded.
_EXECUTION_SETTINGS = set(
    "name suite tasks layouts episode_range resume gpu workers spread_tasks mps batch_wait_ms use_unix_sockets use_shm "
    "save_videos record_demos measure_energy".split()
)


class Run:
    """In-memory view of one unified run directory (`run.json` + `episodes.jsonl`)."""

    def __init__(self, path: str | Path, manifest: RunManifest | None, records: list[EpisodeRecord]) -> None:
        self.path = Path(path)
        self.manifest = manifest
        self.records = list(records)
        self.by_key: dict[tuple[str, int], EpisodeRecord] = {(r.task, r.episode_id): r for r in self.records}

    @classmethod
    def load(cls, path: str | Path) -> Run:
        root = Path(path)
        manifest = read_manifest(root) if (root / "run.json").is_file() else None
        records = load_episodes(root)
        return cls(root, manifest, records)

    @property
    def name(self) -> str:
        return self.manifest.run_name if self.manifest is not None else self.path.name

    @property
    def tasks(self) -> list[str]:
        present = {r.task for r in self.records}
        ordered = [t for t in TASKS if t in present]
        extras = sorted(present - set(ordered))
        return ordered + extras

    def success_rate(self, task: str | None = None) -> float:
        recs = [r for r in self.records if task is None or r.task == task]
        return float(np.mean([float(r.success) for r in recs])) if recs else float("nan")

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
        ctrl = (self.manifest.config.get("controller") if self.manifest else None) or "unknown"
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
    The study scorers call this function on archived trials and make their own checks: `require_clean` and exact
    settings where a run recorded its provenance, and complete, matched trials for the older paper runs.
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


def _setting(config: dict[str, Any], name: str) -> Any:
    value: Any = config
    for part in name.split("."):
        value = (value or {}).get(part)
    return value


def _model_inputs(provenance: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Recorded identities of the files of each model. Their location is not part of the identity."""
    models: dict[str, dict[str, Any]] = {}
    for name, entry in (provenance.get("inputs") or {}).items():
        model = name.partition("/")[0]
        identity = {key: value for key, value in entry.items() if key != "path"}
        models.setdefault(model if model in _INPUT_SETTINGS else "policy", {})[name] = identity
    return models


def _confounds(new_run: Run, base_run: Run, keys: Sequence[tuple[str, int]]) -> list[str]:
    """Reasons why a difference in success may not come from the settings in which the two runs differ."""
    found = []
    for run in (new_run, base_run):
        if run.manifest is None or not run.manifest.provenance:
            found.append(f"{run.name} has no provenance")
            continue
        try:
            require_clean(run.manifest.provenance, run.manifest.git_commit, run.name)
        except ValueError as exc:
            found.append(str(exc))
    new_config, base_config = (run.manifest.config if run.manifest else {} for run in (new_run, base_run))
    new, base = (run.manifest.provenance if run.manifest else {} for run in (new_run, base_run))
    if new and base:
        if not new.get("source_sha256") or new.get("source_sha256") != base.get("source_sha256"):
            found.append("different or unrecorded source digests")
        if new.get("simulator") != base.get("simulator"):
            found.append("different simulators")
        packages, others = new.get("environment") or {}, base.get("environment") or {}
        roles = packages.keys() & others.keys()
        if changes := list(difference({r: others[r] for r in roles}, {r: packages[r] for r in roles})):
            found.append(f"different software ({', '.join(changes)})")
        new_models, base_models = _model_inputs(new), _model_inputs(base)
        for model in sorted(new_models.keys() & base_models.keys()):
            chosen = any(_setting(new_config, s) != _setting(base_config, s) for s in _INPUT_SETTINGS[model])
            if new_models[model] != base_models[model] and not chosen:
                found.append(f"different {model} files under the same settings")
    reworded = sum(new_run.by_key[k].instruction != base_run.by_key[k].instruction for k in keys)
    if reworded:
        changed = {s for s in new_config.keys() | base_config.keys() if new_config.get(s) != base_config.get(s)}
        if changed - _EXECUTION_SETTINGS != {"instruction_set"}:
            found.append(f"different instructions in {reworded} of {len(keys)} trials, and not as the only change")
    return found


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
    confounds = _confounds(new_run, base_run, matched)
    if confounds and not exploratory:
        raise ValueError(
            f"{new_run.name} and {base_run.name} are not comparable: {'; '.join(confounds)}. "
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
    return replace(comparison, n_dropped=dropped, exploratory=tuple(confounds) if exploratory else None)


def holm_report(comparisons: list[PairComparison], alpha: float = 0.05) -> tuple[list[bool], list[str]]:
    """Apply Holm step-down correction to a family of `PairComparison`s and return formatted lines."""
    flags = holm([c.p_value for c in comparisons], alpha=alpha)
    lines = [c.format_line(significant=sig) for c, sig in zip(comparisons, flags, strict=True)]
    return flags, lines


def offline_asm_eval(
    planner_run: Run,
    policy_run: Run,
    asm: TwoModelASM,
    *,
    energy_lambda: float = 0.0,
    energy_planner_kj: float = ENERGY_PLANNER_KJ,
    energy_vla_kj: float = ENERGY_VLA_KJ,
) -> dict[str, Any]:
    """Score a trained TwoModelASM offline on paired planner & policy Runs (optional Lagrangian energy weight)."""
    keys = matched_keys(planner_run.by_key, policy_run.by_key, same_instruction=True)
    planner_out: dict[tuple[str, int], float] = {}
    policy_out: dict[tuple[str, int], float] = {}
    asm_out: dict[tuple[str, int], float] = {}
    oracle_out: dict[tuple[str, int], float] = {}
    choices: dict[tuple[str, int], str] = {}
    for k in keys:
        pr, vr = planner_run.by_key[k], policy_run.by_key[k]
        decision = asm.decide(
            pr.controller,
            k[0],
            instruction=pr.instruction,
            energy_lambda=energy_lambda,
            energy_planner_kj=energy_planner_kj,
            energy_vla_kj=energy_vla_kj,
        )
        choice = str(decision["choice"])
        choices[k] = choice
        yp, yv = float(pr.success), float(vr.success)
        planner_out[k] = yp
        policy_out[k] = yv
        asm_out[k] = yp if choice == "planner" else yv
        oracle_out[k] = max(yp, yv)
    planner_share = float(np.mean([c == "planner" for c in choices.values()]))
    est_kj = planner_share * energy_planner_kj + (1.0 - planner_share) * energy_vla_kj
    return {
        "n_episodes": len(keys),
        "planner_rate": float(np.mean(list(planner_out.values()))),
        "policy_rate": float(np.mean(list(policy_out.values()))),
        "asm_rate": float(np.mean(list(asm_out.values()))),
        "oracle_rate": float(np.mean(list(oracle_out.values()))),
        "planner_share": planner_share,
        "energy_lambda": float(energy_lambda),
        "estimated_kj": est_kj,
        "outcomes": {"planner": planner_out, "policy": policy_out, "asm": asm_out, "oracle": oracle_out},
        "choices": choices,
    }


def offline_energy_pareto(
    planner_run: Run,
    policy_run: Run,
    asm: TwoModelASM,
    *,
    lambdas: Sequence[float] = (0.0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15),
    energy_planner_kj: float = ENERGY_PLANNER_KJ,
    energy_vla_kj: float = ENERGY_VLA_KJ,
) -> list[dict[str, float]]:
    """Sweep Lagrangian energy weight `lambda` to trace the accuracy-vs-energy Pareto frontier."""
    curve: list[dict[str, float]] = []
    for lam in lambdas:
        res = offline_asm_eval(
            planner_run,
            policy_run,
            asm,
            energy_lambda=float(lam),
            energy_planner_kj=energy_planner_kj,
            energy_vla_kj=energy_vla_kj,
        )
        curve.append(
            {
                "lambda": float(lam),
                "asm_rate": res["asm_rate"],
                "planner_share": res["planner_share"],
                "estimated_kj": res["estimated_kj"],
            }
        )
    return curve
