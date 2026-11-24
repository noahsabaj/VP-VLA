"""Two-model Adaptive Selector (TwoModelASM) and SelectorController meta-controller.

Supports:
- Rich depth-quality / geometry candidate feature sets (`RICH_PLANNER_CANDIDATES`) and optional
  frame-0 VLA grounding / counterfactual sensitivity features (`VLA_CONFIDENCE_FEATURES`).
- Lagrangian energy-aware decision boundary: `P(plan) - lambda * E_plan >= P(vla) - lambda * E_vla`.
- Online `Planner -> VLA` escalation on hardware-real planner failures (grasp miss via `finger_mean`
  or infeasible place plan) to close the oracle gap while avoiding premature VLA calls.
- Per-subtask (`MoveStep`) mixed-controller execution for multi-step unseen (`T5`) tasks.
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
VLA_CONFIDENCE_FEATURES = [
    "grasp_turn_rad",
    "grasp_reach_m",
    "vla_target_align",
    "vla_vp_sensitivity",
    "vla_chunk_disp_var",
]
RICH_PLANNER_CANDIDATES: tuple[list[str], ...] = (
    ["plan_ok", "plan_path_ratio"],
    ["plan_ok", "plan_path_ratio", "grasp_valid_depth_frac", "place_valid_depth_frac"],
    [
        "plan_ok",
        "plan_path_ratio",
        "grasp_valid_depth_frac",
        "place_valid_depth_frac",
        "grasp_depth_roughness_rel",
        "place_depth_roughness_rel",
    ],
    [
        "plan_ok",
        "plan_path_ratio",
        "grasp_valid_depth_frac",
        "place_valid_depth_frac",
        "grasp_depth_roughness_rel",
        "grasp_depth_spread",
        "grasp_grip_margin",
        "pregrasp_corridor_points",
    ],
    [
        "plan_ok",
        "plan_path_ratio",
        "grasp_valid_depth_frac",
        "place_valid_depth_frac",
        "grasp_depth_roughness",
        "place_depth_roughness",
        "grasp_sam3_score",
        "place_sam3_score",
    ],
)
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
    """Chooses planner when `P(plan) - lambda*E_plan >= P(vla) - lambda*E_vla`, else policy."""

    def __init__(self, planner: SuccessModel, vla: SuccessModel, trained_on: dict[str, Any] | None = None) -> None:
        self.planner = planner
        self.vla = vla
        self.trained_on = dict(trained_on or {})

    def probs(self, controller_records: list[dict[str, Any]], tasks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(tasks)
        return self.planner.prob(controller_records, t), self.vla.prob(controller_records, t)

    def decide(
        self,
        controller_data: dict[str, Any],
        task: str,
        *,
        energy_lambda: float = 0.0,
        energy_planner_kj: float = 0.58,
        energy_vla_kj: float = 9.5,
    ) -> dict[str, Any]:
        gate = vlm_plan_gate(controller_data)
        if gate is not None:
            return gate
        p_plan, p_vla = (float(p[0]) for p in self.probs([controller_data], np.array([task])))
        lam = float(energy_lambda)
        u_plan = p_plan - lam * float(energy_planner_kj)
        u_vla = p_vla - lam * float(energy_vla_kj)
        out: dict[str, Any] = {
            "p_planner": p_plan,
            "p_vla": p_vla,
            "choice": "planner" if u_plan >= u_vla else "vla",
        }
        if lam != 0.0:
            out["energy_lambda"] = lam
            out["utility_planner"] = u_plan
            out["utility_vla"] = u_vla
        return out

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
    vla_features: list[str] | None = None,
    vla_candidates: list[list[str]] | None = None,
    task_columns: list[str] | None = None,
    trained_on: dict[str, Any] | None = None,
) -> TwoModelASM:
    """Fit a TwoModelASM from matched planner EpisodeRecords and policy success array."""
    ctrl_dicts = [r.controller for r in planner_records]
    tasks = np.array([r.task for r in planner_records])
    y_plan = np.array([float(r.success) for r in planner_records], dtype=np.float64)
    cols = sorted(set(tasks.tolist())) if task_columns is None else list(task_columns)
    groups = _layout_groups(planner_records) if (planner_candidates or vla_candidates) else None

    chosen_features = list(planner_features or PLANNER_FEATURES)
    if planner_candidates:
        assert groups is not None
        losses = [cv_logloss(ctrl_dicts, tasks, y_plan, list(c), groups, task_columns=cols) for c in planner_candidates]
        chosen_features = list(planner_candidates[int(np.argmin(losses))])

    chosen_vla = list(vla_features or VLA_FEATURES)
    if vla_candidates:
        assert groups is not None
        v_losses = [cv_logloss(ctrl_dicts, tasks, y_policy, list(c), groups, task_columns=cols) for c in vla_candidates]
        chosen_vla = list(vla_candidates[int(np.argmin(v_losses))])

    planner_model = SuccessModel(chosen_features, tasks=cols).fit(ctrl_dicts, tasks, y_plan)
    policy_model = SuccessModel(chosen_vla, tasks=cols).fit(ctrl_dicts, tasks, y_policy)
    return TwoModelASM(planner_model, policy_model, trained_on=trained_on)


def train_two_model_from_runs(
    pairs: list[TrainingPair],
    *,
    planner_candidates: list[list[str]] | None = None,
    vla_candidates: list[list[str]] | None = None,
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
        vla_candidates=vla_candidates,
        task_columns=task_columns,
        trained_on={"pairs": [str(p.planner_dir) for p in pairs]},
    )


class SelectorController:
    """Meta-controller supporting frame-0 routing, Lagrangian energy weights, online Planner->VLA escalation,
    per-subtask (`MoveStep`) mixed execution, and optional frame-0 VLA grounding confidence probing.
    """

    def __init__(
        self,
        planner: PickAndPlaceController,
        policy: Controller,
        asm: TwoModelASM,
        *,
        handoff_first_look: bool = True,
        energy_lambda: float = 0.0,
        energy_planner_kj: float = 0.58,
        energy_vla_kj: float = 9.5,
        escalate_on_failure: bool = False,
        escalate_margin: float = 0.25,
        per_subtask_routing: bool = False,
        subtask_vla_max_steps: int = 55,
        vla_confidence_probe: bool = False,
    ) -> None:
        self.planner = planner
        self.policy = policy
        self.asm = asm
        self.handoff_first_look = bool(handoff_first_look)
        self.energy_lambda = float(energy_lambda)
        self.energy_planner_kj = float(energy_planner_kj)
        self.energy_vla_kj = float(energy_vla_kj)
        self.escalate_on_failure = bool(escalate_on_failure)
        self.escalate_margin = float(escalate_margin)
        self.per_subtask_routing = bool(per_subtask_routing)
        self.subtask_vla_max_steps = max(5, int(subtask_vla_max_steps))
        self.vla_confidence_probe = bool(vla_confidence_probe)
        if self.per_subtask_routing:
            self.planner.pause_between_steps = True

        self.episode_key = ""
        self._instruction = ""
        self._policy_initialized = False
        self._step_count = 0
        self.choice: str | None = None
        self.decision: dict[str, Any] = {}
        self.escalated = False
        self.escalation_events: list[dict[str, Any]] = []
        self.subtask_decisions: list[dict[str, Any]] = []
        self._vla_step_count = 0
        self._vla_grasped = False
        self._vla_open_streak = 0
        self._escalated_steps: set[int] = set()
        self._policy_ever_used = False

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self._instruction = instruction
        self._policy_initialized = False
        self._step_count = 0
        self.choice = None
        self.decision = {}
        self.escalated = False
        self.escalation_events = []
        self.subtask_decisions = []
        self._vla_step_count = 0
        self._vla_grasped = False
        self._vla_open_streak = 0
        self._escalated_steps = set()
        self._policy_ever_used = False
        self.planner.reset(episode_key, instruction)

    def _task_name(self) -> str:
        return self.episode_key.split("/")[0] if "/" in self.episode_key else self.episode_key

    def _maybe_probe_vla(self, obs: Observation, stats: dict[str, Any]) -> None:
        if not self.vla_confidence_probe or not hasattr(self.policy, "probe_frame0_confidence"):
            return
        grasp_obj, place_tgt, grasp_xyz = "", None, None
        steps = getattr(self.planner, "steps", None) or []
        idx = int(getattr(self.planner, "step_index", 0))
        if idx < len(steps):
            grasp_obj = steps[idx].object_name
            place_tgt = steps[idx].target_name or None
        grasp = getattr(self.planner, "grasp", None)
        if grasp is not None:
            grasp_xyz = np.array([grasp.center[0], grasp.center[1], 0.5 * (grasp.top + grasp.bottom)])
        probe = self.policy.probe_frame0_confidence(obs, grasp_obj, place_tgt, grasp_xyz, counterfactual=True)
        stats.setdefault("features", {}).update(probe)

    def _route_stats(self, stats: dict[str, Any], step_idx: int) -> dict[str, Any]:
        dec = self.asm.decide(
            stats,
            self._task_name(),
            energy_lambda=self.energy_lambda,
            energy_planner_kj=self.energy_planner_kj,
            energy_vla_kj=self.energy_vla_kj,
        )
        # Optimistic planner-first trial on borderline scenes when online Planner->VLA escalation is active
        if self.escalate_on_failure and dec["choice"] == "vla" and "reason" not in dec:
            plans = stats.get("plans") or []
            plan_ok = bool(plans and plans[0].get("success", False))
            u_plan = float(dec.get("utility_planner", dec.get("p_planner", 0.0)))
            u_vla = float(dec.get("utility_vla", dec.get("p_vla", 1.0)))
            if plan_ok and (u_vla - u_plan) <= self.escalate_margin:
                dec = {**dec, "choice": "planner", "optimistic_try": True}
        entry: dict[str, Any] = {"step_idx": step_idx, **dec}
        steps = getattr(self.planner, "steps", None) or []
        if step_idx < len(steps):
            entry["object"] = steps[step_idx].object_name
            entry["target"] = steps[step_idx].target_name
        self.subtask_decisions.append(entry)
        return dec

    def _activate_policy(self, obs: Observation, stats: dict[str, Any], *, holding: bool = False) -> None:
        self._policy_ever_used = True
        self._vla_step_count = 0
        self._vla_grasped = bool(holding)
        self._vla_open_streak = 0
        steps = getattr(self.planner, "steps", None) or []
        idx = int(getattr(self.planner, "step_index", 0))

        # Per-subtask atomic conditioning when routing individual MoveSteps (or escalating mid-episode)
        if (
            (self.per_subtask_routing or holding or len(steps) > 1)
            and idx < len(steps)
            and hasattr(self.policy, "reset_for_subtask")
        ):
            mv = steps[idx]
            atomic = (
                f"put the {mv.object_name} on the {mv.target_name}"
                if mv.target_name
                else f"pick up the {mv.object_name}"
            )
            self.policy.reset_for_subtask(
                self.episode_key,
                atomic,
                mv.object_name,
                mv.target_name or None,
                obs.rgb,
                holding=holding,
            )
            self._policy_initialized = True
            return

        if self.handoff_first_look and hasattr(self.policy, "reset_with_first_look"):
            self.policy.reset_with_first_look(self.episode_key, self._instruction, stats, obs.rgb)
        else:
            self.policy.reset(self.episode_key, self._instruction)
        self._policy_initialized = True

    def _escalate_to_vla(self, obs: Observation, reason: str) -> StepAction:
        step_idx = int(getattr(self.planner, "step_index", 0))
        self.escalated = True
        self._escalated_steps.add(step_idx)
        holding = bool(self.planner.is_holding(obs)) if hasattr(self.planner, "is_holding") else False
        self.escalation_events.append(
            {"step": self._step_count, "subtask_idx": step_idx, "reason": reason, "holding": holding}
        )
        self.choice = "vla"
        self._activate_policy(obs, getattr(self.planner, "stats", {}), holding=holding)
        return self._step_vla(obs)

    def _step_vla(self, obs: Observation) -> StepAction:
        if not self._policy_initialized:
            self._activate_policy(obs, getattr(self.planner, "stats", {}))
        action = self.policy.step(obs)
        self._vla_step_count += 1

        # In per-subtask mode with remaining MoveSteps, watch proprioception for atomic step completion
        steps = getattr(self.planner, "steps", None) or []
        idx = int(getattr(self.planner, "step_index", 0))
        if self.per_subtask_routing and idx + 1 < len(steps):
            min_grip = float(getattr(self.planner, "min_grip", 0.0165))
            if action.gripper < 0.0 and float(obs.robot.finger_mean) >= min_grip:
                self._vla_grasped = True
                self._vla_open_streak = 0
            elif self._vla_grasped and action.gripper > 0.0:
                self._vla_open_streak += 1
            else:
                self._vla_open_streak = 0

            done_subtask = (self._vla_grasped and self._vla_open_streak >= 3) or (
                self._vla_step_count >= self.subtask_vla_max_steps
            )
            if done_subtask:
                next_idx = idx + 1
                step_stats = self.planner.inspect_step(obs, next_idx)
                self._maybe_probe_vla(obs, step_stats)
                dec = self._route_stats(step_stats, next_idx)
                self.choice = str(dec["choice"])
                if self.choice == "vla":
                    self._activate_policy(obs, step_stats)
        return action

    def step(self, obs: Observation) -> StepAction:
        self._step_count += 1
        if self.choice is None:
            stats = self.planner.first_look(obs)
            self._maybe_probe_vla(obs, stats)
            self.decision = self._route_stats(stats, 0)
            self.choice = str(self.decision["choice"])
            if self.choice == "vla":
                self._activate_policy(obs, stats)

        if self.choice == "vla":
            return self._step_vla(obs)

        # Planner executing: check per-subtask boundary before stepping
        if self.per_subtask_routing and getattr(self.planner, "phase", None) == "await_next_step":
            next_idx = int(getattr(self.planner, "step_index", 0))
            step_stats = self.planner.inspect_step(obs, next_idx)
            self._maybe_probe_vla(obs, step_stats)
            dec = self._route_stats(step_stats, next_idx)
            self.choice = str(dec["choice"])
            if self.choice == "vla":
                self._activate_policy(obs, step_stats)
                return self._step_vla(obs)

        action = self.planner.step(obs)

        # Online Planner -> VLA escalation on hardware-real failure (grasp miss / infeasible place plan)
        step_idx = int(getattr(self.planner, "step_index", 0))
        failure = getattr(self.planner, "runtime_failure", None)
        if self.escalate_on_failure and failure is not None and step_idx not in self._escalated_steps:
            return self._escalate_to_vla(obs, failure)
        return action

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        planner_data = self.planner.finish_episode(success, info)
        policy_data = self.policy.finish_episode(success, info) if self._policy_ever_used else {}
        return {
            **planner_data,
            "mode": "selector",
            "selector": dict(self.decision),
            "escalated": self.escalated,
            "escalation_events": list(self.escalation_events),
            "subtask_decisions": list(self.subtask_decisions),
            "policy_data": policy_data,
        }
