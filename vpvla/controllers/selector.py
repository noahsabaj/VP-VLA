"""Two-model Adaptive Selector (TwoModelASM) and SelectorController meta-controller."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.files import atomic_write
from vpvla.scenes import fixed_layout_group, get_task, suite_tasks
from vpvla.schema import EpisodeRecord, load_episodes, matched_keys, task_from_episode_key

from .base import MIN_GRIP_M, Controller, Observation, StepAction
from .planner import PickAndPlaceController
from .support import PolicyCalibration, TrainingSupport, geometric_choice

PLANNER_FEATURES = ["plan_ok", "plan_path_ratio"]
VLA_FEATURES = ["grasp_turn_rad", "grasp_reach_m"]
FIRST_PLAN_FEATURES = ("plan_ok", "plan_time", "plan_ee_length", "plan_path_ratio")  # derived by extract_features
_VALID_DEPTH = [*PLANNER_FEATURES, "grasp_valid_depth_frac", "place_valid_depth_frac"]
RICH_PLANNER_CANDIDATES: tuple[list[str], ...] = (
    list(PLANNER_FEATURES),
    list(_VALID_DEPTH),
    [*_VALID_DEPTH, "grasp_depth_roughness_rel", "place_depth_roughness_rel"],
    [
        *_VALID_DEPTH,
        "grasp_depth_roughness_rel",
        "grasp_depth_spread",
        "grasp_grip_margin",
        "pregrasp_corridor_points",
    ],
    [*_VALID_DEPTH, "grasp_depth_roughness", "place_depth_roughness", "grasp_sam3_score", "place_sam3_score"],
)
DEFAULT_TASKS = list(suite_tasks("simpler"))
# Mean energy of one episode, used to weigh the two controllers when energy_lambda > 0.
ENERGY_PLANNER_KJ = 0.58
ENERGY_VLA_KJ = 9.5


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def extract_features(controller_data: dict[str, Any], names: list[str]) -> np.ndarray:
    """Extract feature vector from a planner controller payload (`EpisodeRecord.controller`)."""
    f = dict(controller_data.get("features") or {})
    first = (controller_data.get("plans") or [{}])[0]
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
        return {"choice": "vla", "reason": "VLM plan: not pick-and-place" if source == "vlm" else "VLM marks: no target"}
    return None


class LogisticRegression:
    """L2-regularized standardized logistic regression (pure NumPy)."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = l2
        self.mean = self.w = np.zeros(0, dtype=np.float64)
        self.std = np.ones(0, dtype=np.float64)
        self.b = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray, steps: int = 3000, lr: float = 0.1) -> LogisticRegression:
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-6
        z = (x - self.mean) / self.std
        self.w, self.b, n = np.zeros(z.shape[1], dtype=np.float64), 0.0, float(len(y))
        for _ in range(steps):
            err = sigmoid(z @ self.w + self.b) - y
            self.w -= lr * (z.T @ err / n + self.l2 * self.w / n)
            self.b -= lr * float(np.mean(err))
        return self

    def prob(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(((x - self.mean) / self.std) @ self.w + self.b)

    def to_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": float(self.b)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LogisticRegression:
        m = cls()
        m.mean, m.std, m.w, m.b = (
            np.asarray(d["mean"], dtype=np.float64),
            np.asarray(d["std"], dtype=np.float64),
            np.asarray(d["w"], dtype=np.float64),
            float(d["b"]),
        )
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
        if unknown := sorted(set(np.asarray(tasks).tolist()) - set(self.tasks)):
            raise ValueError(f"No task column for {', '.join(unknown)}")
        return np.hstack([x, np.stack([(tasks == k).astype(float) for k in self.tasks], axis=1)])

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
        return intercepts, {f: float(slope[i]) for i, f in enumerate(self.features)}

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

    def __init__(
        self,
        planner: SuccessModel,
        vla: SuccessModel,
        trained_on: dict[str, Any] | None = None,
        *,
        support: TrainingSupport | None = None,
        calibration: PolicyCalibration | None = None,
    ) -> None:
        if support is not None and (planner.tasks or vla.tasks):
            raise ValueError("Transfer routing requires task-free success models")
        if calibration is not None and support is None:
            raise ValueError("An unrecognized request must have a fallback guard")
        self.calibration = calibration
        self.support = support
        self.planner, self.vla, self.trained_on = planner, vla, dict(trained_on or {})

    def probs(self, controller_records: list[dict[str, Any]], tasks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(tasks)
        return self.planner.prob(controller_records, t), self.vla.prob(controller_records, t)

    def _calibrated_choice(self, calibration: PolicyCalibration, instruction: str, data: dict, task: str) -> dict | None:
        estimate = calibration.estimate(instruction)
        if estimate is None:
            return None
        eligible = geometric_choice(data) == "planner"
        threshold = None
        if eligible:
            threshold = 0.5 if calibration.mode == "request" else float(self.planner.prob([data], np.array([task]))[0])
        return {
            "choice": "planner" if threshold is not None and threshold >= estimate else "vla",
            "calibration": calibration.mode,
            "p_vla": estimate,
            "eligible": eligible,
            "planner_threshold": threshold,
        }

    def decide(
        self,
        controller_data: dict[str, Any],
        task: str,
        *,
        instruction: str | None = None,
        energy_lambda: float = 0.0,
        energy_planner_kj: float = ENERGY_PLANNER_KJ,
        energy_vla_kj: float = ENERGY_VLA_KJ,
    ) -> dict[str, Any]:
        support = None
        if self.support is not None:
            if instruction is None:
                raise ValueError("Transfer routing needs the episode instruction")
            support = self.support.match(instruction, controller_data)
            if self.calibration is not None:
                if energy_lambda:
                    raise ValueError("Calibrated routing uses unweighted task success")
                calibrated = self._calibrated_choice(self.calibration, instruction, controller_data, task)
                if calibrated is not None:
                    return {**calibrated, "support": support}
            if support == "none":
                return {"choice": geometric_choice(controller_data), "support": support, "reason": "geometry"}
        if (gate := vlm_plan_gate(controller_data)) is not None:
            return {**gate, "support": support} if support else gate
        p_plan, p_vla = (float(p[0]) for p in self.probs([controller_data], np.array([task])))
        lam = float(energy_lambda)
        u_plan, u_vla = p_plan - lam * float(energy_planner_kj), p_vla - lam * float(energy_vla_kj)
        out: dict[str, Any] = {"p_planner": p_plan, "p_vla": p_vla, "choice": "planner" if u_plan >= u_vla else "vla"}
        if support:
            out["support"] = support
        if lam != 0.0:
            out.update(energy_lambda=lam, utility_planner=u_plan, utility_vla=u_vla)
        return out

    def describe(self) -> list[str]:
        lines = []
        if self.calibration is not None:
            lines.append(f"{self.calibration.mode} calibration. The models below describe the fallback guard.")
        for name, model in (("planner", self.planner), ("VLA", self.vla)):
            intercepts, slopes = model.plain()
            slope_str = " + ".join(f"{v:.3f}*{f}" for f, v in slopes.items())
            ic_str = ", ".join(f"{t.split('-')[0]} {v:.3f}" for t, v in intercepts.items())
            lines.append(f"P({name}): logit = {slope_str} + intercept ({ic_str})")
        return lines

    def to_json(self) -> dict[str, Any]:
        return {
            "rule": "calibrated-two-model"
            if self.calibration
            else "supported-two-model"
            if self.support
            else "two-model",
            **({"calibration": self.calibration.to_json()} if self.calibration else {}),
            **({"support": self.support.to_json()} if self.support else {}),
            "planner": self.planner.to_json(),
            "vla": self.vla.to_json(),
            "trained_on": self.trained_on,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(out, json.dumps(self.to_json(), indent=2) + "\n")
        return out

    @classmethod
    def load(cls, path: str | Path) -> TwoModelASM:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("rule") not in ("two-model", "supported-two-model", "calibrated-two-model"):
            raise ValueError(f"{path}: unknown selector rule {data.get('rule')!r}")
        if ("calibration" in data) != (data["rule"] == "calibrated-two-model"):
            raise ValueError("Expected matching calibration and selector rule")
        support = TrainingSupport.from_json(data["support"]) if data["rule"] != "two-model" else None
        return cls(
            SuccessModel.from_json(data["planner"]),
            SuccessModel.from_json(data["vla"]),
            data.get("trained_on"),
            support=support,
            calibration=PolicyCalibration.from_json(data["calibration"]) if "calibration" in data else None,
        )


@dataclass(frozen=True)
class TrainingPair:
    """One paired planner-run + policy-run(s) partition for training a TwoModelASM."""

    planner_dir: str | Path
    policy_dirs: tuple[str | Path, ...]


def _layout_groups(records: list[EpisodeRecord]) -> np.ndarray:
    def idx(r: EpisodeRecord) -> int:
        fixed = r.layout_seed is None and not r.layout_per_episode
        return (
            fixed_layout_group(r.task, r.episode_id) if (fixed and get_task(r.task).suite == "harder") else r.episode_id
        )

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
            p[test] = (
                SuccessModel(features, tasks=task_columns)
                .fit(train_recs, tasks[~test], y[~test])
                .prob(test_recs, tasks[test])
            )
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_two_model(
    planner_records: list[EpisodeRecord],
    y_policy: np.ndarray,
    *,
    planner_candidates: list[list[str]] | None = None,
    task_columns: list[str] | None = None,
    trained_on: dict[str, Any] | None = None,
) -> TwoModelASM:
    """Fit a TwoModelASM from matched planner EpisodeRecords and policy success array."""
    ctrl_dicts = [r.controller for r in planner_records]
    tasks = np.array([r.task for r in planner_records])
    y_plan = np.array([float(r.success) for r in planner_records], dtype=np.float64)
    cols = sorted(set(tasks.tolist())) if task_columns is None else list(task_columns)
    p_feats = PLANNER_FEATURES
    if planner_candidates:
        # Zero is a valid value in one record, so extract_features cannot tell a misspelled name from a missing object.
        known = set(FIRST_PLAN_FEATURES).union(*(data.get("features") or {} for data in ctrl_dicts))
        if unknown := sorted(set().union(*planner_candidates) - known):
            raise ValueError(f"No training record has the candidate feature {', '.join(unknown)}")
        groups = _layout_groups(planner_records)
        p_feats = min(
            planner_candidates, key=lambda c: cv_logloss(ctrl_dicts, tasks, y_plan, c, groups, task_columns=cols)
        )
    return TwoModelASM(
        SuccessModel(p_feats, tasks=cols).fit(ctrl_dicts, tasks, y_plan),
        SuccessModel(VLA_FEATURES, tasks=cols).fit(ctrl_dicts, tasks, y_policy),
        trained_on=trained_on,
    )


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
            v_by_key = {(r.task, r.episode_id): r for r in load_episodes(pdir)}
            for key in matched_keys(p_by_key, v_by_key, same_instruction=True):
                v_lists.setdefault(key, []).append(float(v_by_key[key].success))
        for key, rec in p_by_key.items():
            if key in v_lists and vlm_plan_gate(rec.controller) is None:
                matched_records.append(rec)
                matched_y_vla.append(float(np.mean(v_lists[key])))
    if not matched_records:
        raise ValueError("No matched non-gated episodes found across training pairs")
    return fit_two_model(
        matched_records,
        np.array(matched_y_vla, dtype=np.float64),
        planner_candidates=planner_candidates,
        task_columns=task_columns,
        trained_on={
            "pairs": [str(p.planner_dir) for p in pairs],
            "policies": [[str(d) for d in p.policy_dirs] for p in pairs],
            "matched_non_gated": len(matched_records),
        },
    )


class SelectorController:
    """Meta-controller: frame-0 routing, energy weights, online Planner->VLA escalation, and per-subtask routing."""

    def __init__(
        self,
        planner: PickAndPlaceController,
        policy: Controller,
        asm: TwoModelASM,
        *,
        handoff_first_look: bool = True,
        energy_lambda: float = 0.0,
        energy_planner_kj: float = ENERGY_PLANNER_KJ,
        energy_vla_kj: float = ENERGY_VLA_KJ,
        escalate_on_failure: bool = False,
        escalate_margin: float = 0.25,
        per_subtask_routing: bool = False,
        subtask_prompt: str = "atomic",
        subtask_vla_max_steps: int = 55,
        vla_confidence_probe: bool = False,
    ) -> None:
        self.planner, self.policy, self.asm = planner, policy, asm
        if getattr(asm, "calibration", None) is not None and (
            handoff_first_look or per_subtask_routing or escalate_on_failure or energy_lambda
        ):
            raise ValueError("Calibrated full-request routing needs independent controllers and one initial decision")
        self.handoff_first_look = bool(handoff_first_look)
        self.energy_lambda = float(energy_lambda)
        self.energy_planner_kj, self.energy_vla_kj = float(energy_planner_kj), float(energy_vla_kj)
        self.escalate_on_failure, self.escalate_margin = bool(escalate_on_failure), float(escalate_margin)
        self.per_subtask_routing = bool(per_subtask_routing)
        if subtask_prompt not in ("atomic", "episode") or subtask_vla_max_steps < 1:
            raise ValueError("Invalid subtask prompt or step limit")
        self.subtask_prompt = subtask_prompt
        self.subtask_vla_max_steps = int(subtask_vla_max_steps)
        self.vla_confidence_probe = bool(vla_confidence_probe)
        models = (getattr(asm, "planner", None), getattr(asm, "vla", None))
        probed = {name for m in models for name in getattr(m, "features", ()) if name.startswith("vla_")}
        if probed and not self.vla_confidence_probe:
            raise ValueError(f"The selector uses {', '.join(sorted(probed))}, which needs vla_confidence_probe=True")
        if self.per_subtask_routing:
            self.planner.pause_between_steps = True
        self._reset_state("", "")

    def _reset_state(self, episode_key: str, instruction: str) -> None:
        self.episode_key, self._instruction = episode_key, instruction
        self._policy_initialized = self.escalated = self._vla_grasped = self._policy_ever_used = False
        self._vla_closed = False  # whether the last executed policy command closed the gripper
        self._step_count = self._vla_step_count = self._vla_open_streak = 0
        self.choice: str | None = None
        self.decision: dict[str, Any] = {}
        self.escalation_events: list[dict[str, Any]] = []
        self.subtask_decisions: list[dict[str, Any]] = []
        self._escalated_steps: set[int] = set()
        self._next_subtask: int | None = None
        self._policy_instruction = instruction
        self.policy_segments: list[dict[str, Any]] = []

    def reset(self, episode_key: str, instruction: str) -> None:
        self._reset_state(episode_key, instruction)
        self.planner.reset(episode_key, instruction)

    def _maybe_probe_vla(self, obs: Observation, stats: dict[str, Any]) -> None:
        if not self.vla_confidence_probe or not hasattr(self.policy, "probe_frame0_confidence"):
            return
        steps, idx = getattr(self.planner, "steps", None) or [], int(getattr(self.planner, "step_index", 0))
        grasp_obj, place_tgt = (
            (steps[idx].object_name, steps[idx].target_name or None) if idx < len(steps) else ("", None)
        )
        grasp_xyz, _ = self.planner.current_targets()
        stats.setdefault("features", {}).update(
            self.policy.probe_frame0_confidence(obs, grasp_obj, place_tgt, grasp_xyz, counterfactual=True)
        )

    def _route_stats(self, stats: dict[str, Any], step_idx: int) -> dict[str, Any]:
        dec = self.asm.decide(
            stats,
            task_from_episode_key(self.episode_key),
            instruction=self._instruction,
            energy_lambda=self.energy_lambda,
            energy_planner_kj=self.energy_planner_kj,
            energy_vla_kj=self.energy_vla_kj,
        )
        if self.escalate_on_failure and dec["choice"] == "vla" and "reason" not in dec:
            plans = stats.get("plans") or []
            u_plan = float(dec.get("utility_planner", dec.get("p_planner", 0.0)))
            u_vla = float(dec.get("utility_vla", dec.get("p_vla", 1.0)))
            if plans and plans[0].get("success", False) and (u_vla - u_plan) <= self.escalate_margin:
                dec = {**dec, "choice": "planner", "optimistic_try": True}
        entry: dict[str, Any] = {"step_idx": step_idx, **dec}
        steps = getattr(self.planner, "steps", None) or []
        if step_idx < len(steps):
            entry["object"], entry["target"] = steps[step_idx].object_name, steps[step_idx].target_name
        self.subtask_decisions.append(entry)
        return dec

    def _route_next_subtask(self, obs: Observation, next_idx: int) -> None:
        step_stats = self.planner.inspect_step(obs, next_idx)
        self._maybe_probe_vla(obs, step_stats)
        self.choice = str(self._route_stats(step_stats, next_idx)["choice"])
        if self.choice == "vla":
            self._activate_policy(obs, step_stats)

    def _record_segment_queries(self) -> None:
        """Copy the policy's query counts into its latest segment. The next policy reset clears them."""
        if self.policy_segments and hasattr(self.policy, "stats"):
            self.policy_segments[-1].update(self.policy.stats())

    def _activate_policy(self, obs: Observation, stats: dict[str, Any], *, holding: bool = False) -> None:
        self._record_segment_queries()
        self._policy_ever_used = True
        self._vla_step_count = self._vla_open_streak = 0
        self._vla_grasped = self._vla_closed = holding
        steps, idx = getattr(self.planner, "steps", None) or [], int(getattr(self.planner, "step_index", 0))
        self._policy_instruction = self._instruction
        known_move = idx < len(steps) and hasattr(self.policy, "reset_for_subtask")
        # A whole-episode policy that starts mid-plan must neither repeat finished moves nor stop after this one.
        if known_move and (self.per_subtask_routing or holding or idx > 0):
            mv = steps[idx]
            atomic = (
                f"put the {mv.object_name} on the {mv.target_name}"
                if mv.target_name
                else f"pick up the {mv.object_name}"
            )
            if self.per_subtask_routing and self.subtask_prompt == "atomic":
                self._policy_instruction = atomic
            self.policy.reset_for_subtask(
                self.episode_key,
                self._policy_instruction,
                mv.object_name,
                mv.target_name or None,
                obs.rgb,
                holding=holding,
                remaining_moves=[]
                if self.per_subtask_routing
                else [(m.object_name, m.target_name or None) for m in steps[idx + 1 :]],
            )
        elif self.handoff_first_look and len(steps) <= 1 and hasattr(self.policy, "reset_with_first_look"):
            self.policy.reset_with_first_look(self.episode_key, self._instruction, stats, obs.rgb)
        else:
            self.policy.reset(self.episode_key, self._instruction)
        self.policy_segments.append(
            {
                "step_idx": idx,
                "start_step": self._step_count,
                "holding": holding,
                "instruction": self._policy_instruction,
                "steps": 0,
            }
        )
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
        # VP-VLA treats a changed instruction as a new task. Preserve the active prompt
        # without mutating the observation seen by the simulator or the planner.
        current = (
            obs if self._policy_instruction == obs.instruction else replace(obs, instruction=self._policy_instruction)
        )
        action = self.policy.step(current)
        self.policy_segments[-1]["steps"] += 1
        self._vla_step_count += 1
        steps, idx = getattr(self.planner, "steps", None) or [], int(getattr(self.planner, "step_index", 0))
        if self.per_subtask_routing and idx + 1 < len(steps):
            # `obs` shows the fingers before `action`, so it can only confirm an earlier close.
            if self._vla_closed:
                self._vla_grasped = float(obs.robot.finger_mean) >= getattr(self.planner, "min_grip", MIN_GRIP_M)
            self._vla_closed = action.gripper < 0.0
            self._vla_open_streak = self._vla_open_streak + 1 if self._vla_grasped and not self._vla_closed else 0
            if self._vla_open_streak >= 3 or self._vla_step_count >= self.subtask_vla_max_steps:
                # Wait for the simulator to apply this action before planning the next move.
                self._next_subtask = idx + 1
                self.policy_segments[-1]["end"] = "release" if self._vla_open_streak >= 3 else "step_limit"
        return action

    def step(self, obs: Observation) -> StepAction:
        self._step_count += 1
        if self._next_subtask is not None:
            next_idx, self._next_subtask = self._next_subtask, None
            self._route_next_subtask(obs, next_idx)
        if self.choice is None:
            stats = self.planner.first_look(obs)
            self._maybe_probe_vla(obs, stats)
            self.decision = self._route_stats(stats, 0)
            self.choice = str(self.decision["choice"])
            if self.choice == "vla":
                self._activate_policy(obs, stats)
        if self.choice == "vla":
            return self._step_vla(obs)
        if self.per_subtask_routing and getattr(self.planner, "phase", None) == "await_next_step":
            self._route_next_subtask(obs, int(getattr(self.planner, "step_index", 0)))
            if self.choice == "vla":
                return self._step_vla(obs)
        action = self.planner.step(obs)
        step_idx = int(getattr(self.planner, "step_index", 0))
        failure = getattr(self.planner, "runtime_failure", None)
        if self.escalate_on_failure and failure is not None and step_idx not in self._escalated_steps:
            return self._escalate_to_vla(obs, failure)
        return action

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        self._record_segment_queries()
        return {
            **self.planner.finish_episode(success, info),
            "mode": "selector",
            "selector": dict(self.decision),
            "escalated": self.escalated,
            "escalation_events": list(self.escalation_events),
            "subtask_decisions": list(self.subtask_decisions),
            "policy_segments": list(self.policy_segments),
            # Only the last activation. `policy_segments` has the query counts of each one.
            "policy_data": self.policy.finish_episode(success, info) if self._policy_ever_used else {},
        }
