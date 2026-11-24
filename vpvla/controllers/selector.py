"""Two-model Adaptive Selector (TwoModelASM) and SelectorController meta-controller.

Pruned to the clean production model (v3 features + TwoModelASM logistic regression);
legacy ThresholdASM, BoostedTrees, v1/v2 features, and .mp4-filename parsing are retired.
Reads unified `EpisodeRecord` lists directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.scenes import fixed_layout_group, get_task, suite_tasks
from vpvla.schema import EpisodeRecord, load_episodes

from .base import Controller, Observation, StepAction
from .planner import PickAndPlaceController

PLANNER_FEATURES = ["plan_ok", "plan_path_ratio"]
VLA_FEATURES = ["grasp_turn_rad", "grasp_reach_m"]
DEFAULT_TASKS = list(suite_tasks("simpler"))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def extract_features(controller_data: dict[str, Any], names: list[str]) -> np.ndarray:
    """Extract feature vector from a planner controller payload (`EpisodeRecord.controller`)."""
    f = dict(controller_data.get("features") or {})
    plans = controller_data.get("plans") or []
    first = plans[0] if plans else {}
    f["plan_ok"] = float(bool(first.get("success", False)))
    f["plan_time"] = float(first.get("time", 0.0))
    f["plan_ee_length"] = float(first.get("ee_path_length", 0.0))
    straight = float(first.get("ee_straight_length", 0.0))
    f["plan_path_ratio"] = float(first["ee_path_length"]) / straight if f["plan_ok"] and straight > 1e-3 else 1.0
    return np.array([float(f.get(k, 0.0) or 0.0) for k in names], dtype=np.float64)


def vlm_plan_gate(controller_data: dict[str, Any]) -> dict[str, Any] | None:
    """Gate to policy before ASM when a VLM task planner found the instruction infeasible."""
    source = controller_data.get("task_source")
    if source in ("vlm", "vp") and not controller_data.get("vlm_plan_feasible", True):
        reason = "VLM plan: not pick-and-place" if source == "vlm" else "VLM marks: no target"
        return {"choice": "vla", "reason": reason}
    return None


class LogisticRegression:
    """L2-regularized standardized logistic regression (pure NumPy)."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = l2
        self.mean = np.zeros(0, dtype=np.float64)
        self.std = np.ones(0, dtype=np.float64)
        self.w = np.zeros(0, dtype=np.float64)
        self.b = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray, steps: int = 3000, lr: float = 0.1) -> LogisticRegression:
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + 1e-6
        z = (x - self.mean) / self.std
        self.w = np.zeros(z.shape[1], dtype=np.float64)
        self.b = 0.0
        n = float(len(y))
        for _ in range(steps):
            p = sigmoid(z @ self.w + self.b)
            self.w -= lr * (z.T @ (p - y) / n + self.l2 * self.w / n)
            self.b -= lr * float(np.mean(p - y))
        return self

    def prob(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(((x - self.mean) / self.std) @ self.w + self.b)

    def to_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": float(self.b)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LogisticRegression:
        m = cls()
        m.mean = np.asarray(d["mean"], dtype=np.float64)
        m.std = np.asarray(d["std"], dtype=np.float64)
        m.w = np.asarray(d["w"], dtype=np.float64)
        m.b = float(d["b"])
        return m


class SuccessModel:
    """P(method succeeds) logistic regression over first-frame features + optional task one-hot columns."""

    def __init__(self, features: list[str], tasks: list[str] | None = None, l2: float = 1.0) -> None:
        self.features = list(features)
        self.tasks = list(DEFAULT_TASKS if tasks is None else tasks)
        self.model = LogisticRegression(l2=l2)

    def design_matrix(self, controller_records: list[dict[str, Any]], tasks: np.ndarray) -> np.ndarray:
        x = np.stack([extract_features(r, self.features) for r in controller_records])
        if not self.tasks:
            return x
        unknown = sorted(set(np.asarray(tasks).tolist()) - set(self.tasks))
        if unknown:
            raise ValueError(f"No task column for {', '.join(unknown)}")
        task_cols = np.stack([(tasks == k).astype(float) for k in self.tasks], axis=1)
        return np.hstack([x, task_cols])

    def fit(self, controller_records: list[dict[str, Any]], tasks: np.ndarray, y: np.ndarray) -> SuccessModel:
        self.model.fit(self.design_matrix(controller_records, tasks), y)
        return self

    def prob(self, controller_records: list[dict[str, Any]], tasks: np.ndarray) -> np.ndarray:
        return self.model.prob(self.design_matrix(controller_records, tasks))

    def plain(self) -> tuple[dict[str, float], dict[str, float]]:
        k = len(self.features)
        slope = self.model.w / self.model.std
        base = self.model.b - float(slope @ self.model.mean)
        intercepts = {t: base + float(slope[k + i]) for i, t in enumerate(self.tasks)} if self.tasks else {"all": base}
        slopes = {f: float(slope[i]) for i, f in enumerate(self.features)}
        return intercepts, slopes

    def to_json(self) -> dict[str, Any]:
        return {"features": self.features, "tasks": self.tasks, **self.model.to_json()}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SuccessModel:
        if len(d["w"]) != len(d["features"]) + len(d["tasks"]):
            raise ValueError(f"Weight count {len(d['w'])} != {len(d['features'])} features + {len(d['tasks'])} tasks")
        m = cls(d["features"], tasks=d["tasks"])
        m.model = LogisticRegression.from_json(d)
        return m


class TwoModelASM:
    """Chooses planner when P(planner succeeds) >= P(policy succeeds), else policy."""

    def __init__(self, planner: SuccessModel, vla: SuccessModel, trained_on: dict[str, Any] | None = None) -> None:
        self.planner = planner
        self.vla = vla
        self.trained_on = dict(trained_on or {})

    def probs(self, controller_records: list[dict[str, Any]], tasks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(tasks)
        return self.planner.prob(controller_records, t), self.vla.prob(controller_records, t)

    def decide(self, controller_data: dict[str, Any], task: str) -> dict[str, Any]:
        gate = vlm_plan_gate(controller_data)
        if gate is not None:
            return gate
        p_plan, p_vla = (float(p[0]) for p in self.probs([controller_data], np.array([task])))
        return {"p_planner": p_plan, "p_vla": p_vla, "choice": "planner" if p_plan >= p_vla else "vla"}

    def describe(self) -> list[str]:
        lines = []
        for name, model in (("planner", self.planner), ("VLA", self.vla)):
            intercepts, slopes = model.plain()
            slope_str = " + ".join(f"{v:.3f}*{f}" for f, v in slopes.items())
            ic_str = ", ".join(f"{t.split('-')[0]} {v:.3f}" for t, v in intercepts.items())
            lines.append(f"P({name}): logit = {slope_str} + intercept ({ic_str})")
        return lines

    def to_json(self) -> dict[str, Any]:
        return {
            "rule": "two-model",
            "planner": self.planner.to_json(),
            "vla": self.vla.to_json(),
            "trained_on": self.trained_on,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> TwoModelASM:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("rule") != "two-model":
            raise ValueError(f"{path}: expected rule='two-model', got {data.get('rule')!r}")
        return cls(SuccessModel.from_json(data["planner"]), SuccessModel.from_json(data["vla"]), data.get("trained_on"))


@dataclass(frozen=True)
class TrainingPair:
    """One paired planner-run + policy-run(s) partition for training a TwoModelASM."""

    planner_dir: str | Path
    policy_dirs: tuple[str | Path, ...]


def _layout_groups(records: list[EpisodeRecord]) -> np.ndarray:
    def idx(r: EpisodeRecord) -> int:
        fixed = r.layout_seed is None and not r.layout_per_episode
        if fixed and get_task(r.task).suite == "harder":
            return fixed_layout_group(r.task, r.episode_id)
        return r.episode_id

    keys = [(str(r.layout_seed), r.layout_per_episode, idx(r)) for r in records]
    mapping = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([mapping[k] for k in keys])


def _grouped_folds(groups: np.ndarray, k: int = 10, seed: int = 0) -> np.ndarray:
    order = np.random.default_rng(seed).permutation(sorted(set(groups.tolist())))
    fold = {g: i % k for i, g in enumerate(order.tolist())}
    return np.array([fold[g] for g in groups.tolist()])


def cv_logloss(
    controller_records: list[dict[str, Any]],
    tasks: np.ndarray,
    y: np.ndarray,
    features: list[str],
    groups: np.ndarray,
    *,
    task_columns: list[str] | None = None,
    k: int = 10,
    seed: int = 0,
) -> float:
    folds = _grouped_folds(groups, k=k, seed=seed)
    p = np.zeros(len(y), dtype=np.float64)
    for i in range(k):
        test = folds == i
        if test.any() and (~test).any():
            train_recs = [r for r, flag in zip(controller_records, ~test, strict=True) if flag]
            test_recs = [r for r, flag in zip(controller_records, test, strict=True) if flag]
            m = SuccessModel(features, tasks=task_columns).fit(train_recs, tasks[~test], y[~test])
            p[test] = m.prob(test_recs, tasks[test])
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_two_model(
    planner_records: list[EpisodeRecord],
    y_policy: np.ndarray,
    *,
    planner_features: list[str] | None = None,
    planner_candidates: list[list[str]] | None = None,
    task_columns: list[str] | None = None,
    trained_on: dict[str, Any] | None = None,
) -> TwoModelASM:
    """Fit a TwoModelASM from matched planner EpisodeRecords and policy success array."""
    ctrl_dicts = [r.controller for r in planner_records]
    tasks = np.array([r.task for r in planner_records])
    y_plan = np.array([float(r.success) for r in planner_records], dtype=np.float64)
    cols = sorted(set(tasks.tolist())) if task_columns is None else list(task_columns)

    chosen_features = list(planner_features or PLANNER_FEATURES)
    if planner_candidates:
        groups = _layout_groups(planner_records)
        losses = [cv_logloss(ctrl_dicts, tasks, y_plan, list(c), groups, task_columns=cols) for c in planner_candidates]
        chosen_features = list(planner_candidates[int(np.argmin(losses))])

    planner_model = SuccessModel(chosen_features, tasks=cols).fit(ctrl_dicts, tasks, y_plan)
    policy_model = SuccessModel(VLA_FEATURES, tasks=cols).fit(ctrl_dicts, tasks, y_policy)
    return TwoModelASM(planner_model, policy_model, trained_on=trained_on)


def train_two_model_from_runs(
    pairs: list[TrainingPair],
    *,
    planner_candidates: list[list[str]] | None = None,
    task_columns: list[str] | None = None,
) -> TwoModelASM:
    """Load unified run folders, pair on (task, episode_id), filter gated episodes, and train TwoModelASM."""
    matched_records: list[EpisodeRecord] = []
    matched_y_vla: list[float] = []
    for pair in pairs:
        p_by_key = {(r.task, r.episode_id): r for r in load_episodes(pair.planner_dir)}
        v_lists: dict[tuple[str, int], list[float]] = {}
        for pdir in pair.policy_dirs:
            for r in load_episodes(pdir):
                v_lists.setdefault((r.task, r.episode_id), []).append(float(r.success))
        for key, rec in p_by_key.items():
            if key not in v_lists:
                continue
            if vlm_plan_gate(rec.controller) is not None:
                continue
            matched_records.append(rec)
            matched_y_vla.append(float(np.mean(v_lists[key])))
    if not matched_records:
        raise ValueError("No matched non-gated episodes found across training pairs")
    return fit_two_model(
        matched_records,
        np.array(matched_y_vla, dtype=np.float64),
        planner_candidates=planner_candidates,
        task_columns=task_columns,
        trained_on={"pairs": [str(p.planner_dir) for p in pairs]},
    )


class SelectorController:
    """Thin meta-controller: inspects frame 0 with planner + TwoModelASM, then delegates episode to planner or policy.

    Defers `policy.reset()` until `choice == "vla"` so planner-routed episodes pay zero policy/VLM
    setup cost, and optionally hands off Planner First Look's frame-0 VLM plan to avoid duplicate
    frame-0 VLM queries on VLA fallback episodes.
    """

    def __init__(
        self,
        planner: PickAndPlaceController,
        policy: Controller,
        asm: TwoModelASM,
        *,
        handoff_first_look: bool = True,
    ) -> None:
        self.planner = planner
        self.policy = policy
        self.asm = asm
        self.handoff_first_look = bool(handoff_first_look)
        self.episode_key = ""
        self._instruction = ""
        self._policy_initialized = False
        self.choice: str | None = None
        self.decision: dict[str, Any] = {}

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self._instruction = instruction
        self._policy_initialized = False
        self.choice = None
        self.decision = {}
        self.planner.reset(episode_key, instruction)

    def step(self, obs: Observation) -> StepAction:
        if self.choice is None:
            stats = self.planner.first_look(obs)
            task = self.episode_key.split("/")[0] if "/" in self.episode_key else self.episode_key
            self.decision = self.asm.decide(stats, task)
            self.choice = str(self.decision["choice"])
            if self.choice == "vla":
                if self.handoff_first_look and hasattr(self.policy, "reset_with_first_look"):
                    self.policy.reset_with_first_look(self.episode_key, self._instruction, stats, obs.rgb)
                else:
                    self.policy.reset(self.episode_key, self._instruction)
                self._policy_initialized = True
        if self.choice == "vla":
            if not self._policy_initialized:
                self.policy.reset(self.episode_key, self._instruction)
                self._policy_initialized = True
            return self.policy.step(obs)
        return self.planner.step(obs)

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        planner_data = self.planner.finish_episode(success, info)
        policy_data = self.policy.finish_episode(success, info) if self.choice == "vla" else {}
        return {
            **planner_data,
            "mode": "selector",
            "selector": dict(self.decision),
            "policy_data": policy_data,
        }
