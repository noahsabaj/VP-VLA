"""Two-model Adaptive Selector (TwoModelASM), and the controller that lets it choose between planner and policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.config import EvalConfig
from vpvla.scenes import fixed_layout_group, get_task, suite_tasks
from vpvla.schema import EpisodeRecord, load_episodes, matched_keys, task_from_episode_key
from vpvla.store import atomic_write

from .base import GRIPPER_OPEN, Episode, Frame, Move, Session, StepAction
from .mimic_policy import MimicPolicyController
from .planner import PickAndPlaceController, PlannerMove, command
from .support import PolicyCalibration, TrainingSupport, geometric_choice
from .vpvla_policy import VpvlaPolicyController, VpvlaSession

PLANNER_FEATURES = ["plan_ok", "plan_path_ratio"]
VLA_FEATURES = ["grasp_turn_rad", "grasp_reach_m"]
FIRST_PLAN_FEATURES = ("plan_ok", "plan_time", "plan_ee_length", "plan_path_ratio")  # derived by extract_features
DEFAULT_TASKS = list(suite_tasks("simpler"))
SUBTASK_POLICY_STEPS = 55  # of a policy that moves on to a later move
OPTIMISTIC_MARGIN = 0.25  # a planned way is tried first unless the policy looks better by more than this


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def first_look(controller_data: dict[str, Any]) -> dict[str, Any]:
    """What a selector may know: the task plan, and what the planner's first session saw and planned."""
    if "sessions" not in controller_data:
        raise ValueError("This run has an older record format. Use the commit in its run.json")
    return {**controller_data, **(controller_data["sessions"][0] if controller_data["sessions"] else {})}


def extract_features(controller_data: dict[str, Any], names: list[str]) -> np.ndarray:
    """Extract the feature vector from what `first_look` returns."""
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
    if controller_data["task_source"] == "vlm" and not controller_data["vlm_plan_feasible"]:
        return {"choice": "vla", "reason": "VLM plan: not pick-and-place"}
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
    """Chooses the planner when `P(plan) >= P(vla)`, else the policy."""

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

    def decide(self, controller_data: dict[str, Any], task: str, instruction: str) -> dict[str, Any]:
        """The choice for what `first_look` returned, with its reasons."""
        support = None
        if self.support is not None:
            support = self.support.match(instruction, controller_data)
            if self.calibration is not None:
                calibrated = self._calibrated_choice(self.calibration, instruction, controller_data, task)
                if calibrated is not None:
                    return {**calibrated, "support": support}
            if support == "none":
                return {"choice": geometric_choice(controller_data), "support": support, "reason": "geometry"}
        if (gate := vlm_plan_gate(controller_data)) is not None:
            return {**gate, "support": support} if support else gate
        p_plan, p_vla = (float(p[0]) for p in self.probs([controller_data], np.array([task])))
        choice = "planner" if p_plan >= p_vla else "vla"
        return {"p_planner": p_plan, "p_vla": p_vla, "choice": choice, **({"support": support} if support else {})}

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
    ctrl_dicts = [first_look(r.controller) for r in planner_records]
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
            if key in v_lists and vlm_plan_gate(first_look(rec.controller)) is None:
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


@dataclass(frozen=True)
class SelectorController:
    """Chooses between the planner and the policy after the planner's first look, once or before every move."""

    planner: PickAndPlaceController
    policy: VpvlaPolicyController | MimicPolicyController
    asm: TwoModelASM
    settings: EvalConfig

    def __post_init__(self) -> None:
        settings = self.settings
        if self.asm.calibration is not None and (settings.policy.handoff_first_look or settings.per_subtask_routing):
            raise ValueError("Calibrated full-request routing needs independent controllers and one initial decision")

    def start(self, episode: Episode) -> Session:
        return (PerMoveRouting if self.settings.per_subtask_routing else WholeEpisodeChoice)(self, episode)

    def route(self, episode: Episode, evidence: dict[str, Any], moves: tuple[Move, ...]) -> dict[str, Any]:
        route = self.asm.decide(evidence, task_from_episode_key(episode.key), episode.instruction)
        return {**route, "move": moves[0].index if moves else None}


class WholeEpisodeChoice:
    """One choice after the first look."""

    def __init__(self, selector: SelectorController, episode: Episode) -> None:
        self.planned = selector.planner.start(episode)
        moves = self.planned.moves
        self.route = selector.route(episode, first_look(self.planned.result()), moves)
        self.driver: Session = self.planned
        if self.route["choice"] == "vla":
            # The policy's own VLM plans again, unless VP-VLA may start from the only move that the planner's VLM found.
            settings = selector.settings
            shared = settings.policy.handoff_first_look and settings.planner.task_source == "vlm"
            if shared and settings.policy.kind == "vpvla" and len(moves) == 1:
                self.driver = selector.policy.start_move(episode.first, moves[0], episode.instruction, holding=False)
            else:
                self.driver = selector.policy.start(episode)

    def step(self, frame: Frame) -> StepAction:
        return self.driver.step(frame)

    def result(self) -> dict[str, Any]:
        record = self.planned.result()
        if self.driver is not self.planned:
            record["sessions"].append(self.driver.result())
        return {**record, "routes": [self.route]}


class PerMoveRouting:
    """A choice before every move, on what the planner sees then. The policy finishes a move that the planner fails."""

    def __init__(self, selector: SelectorController, episode: Episode) -> None:
        self.selector, self.episode = selector, episode
        self.planned = selector.planner.start(episode)
        self.moves = self.planned.moves
        self.sessions: list[PlannerMove | VpvlaSession] = list(self.planned.sessions)
        self.routes: list[dict[str, Any]] = []
        self.move_over = False
        self._choose(episode.first, first_look(self.planned.result()))

    def _choose(self, frame: Frame, evidence: dict[str, Any]) -> None:
        """Let the planner's session, which has just looked at this frame, or a new one of the policy drive."""
        route = self.selector.route(self.episode, evidence, self.moves)
        planned = bool(evidence.get("plans")) and evidence["plans"][0]["success"]
        if planned and route["choice"] == "vla" and "reason" not in route:
            if route["p_vla"] - route["p_planner"] <= OPTIMISTIC_MARGIN:
                route |= {"choice": "planner", "optimistic_try": True}
        self.routes.append(route)
        self.release: Release | None = None
        if route["choice"] == "vla":
            self._start_policy(frame, holding=False)

    def _start_policy(self, frame: Frame, *, holding: bool) -> None:
        policy = self.selector.policy
        if self.moves:
            atomic = self.selector.settings.subtask_prompt == "atomic"
            instruction = self.moves[0].instruction if atomic else self.episode.instruction
            self.sessions.append(policy.start_move(frame, self.moves[0], instruction, holding=holding))
        else:
            self.sessions.append(policy.start(self.episode))
        if self.moves[1:]:
            self.release = Release(frame, SUBTASK_POLICY_STEPS, holding=holding)

    def step(self, frame: Frame) -> StepAction:
        if self.move_over:  # and its last command has been carried out
            self.move_over, self.moves = False, self.moves[1:]
            look = self.selector.planner.start_move(self.episode, frame, self.moves, describe=True)
            self.sessions.append(look)
            self._choose(frame, {**self.planned.plan.outcome(), **look.result()})
        driver = self.sessions[-1]
        action = driver.step(frame)
        if action is None:  # the planner has let go and moved up. The next look is one step later.
            self.move_over = True
            return command(frame, GRIPPER_OPEN)
        if isinstance(driver, PlannerMove) and (failure := driver.stats["failure"]):
            driver.stats["steps"] -= 1  # the policy's first command replaces this one
            # On the planner's first frame the hand may still be closed around the object of the move before.
            holding = frame.holding and frame.step > driver.stats["first_step"]
            self.routes[-1]["handover"] = {"step": frame.step, "failure": failure, "holding": holding}
            self._start_policy(frame, holding=holding)
            action = self.sessions[-1].step(frame)
        if self.release is not None and (end := self.release.end(frame, action)):
            self.move_over, self.routes[-1]["end"] = True, end
        return action

    def result(self) -> dict[str, Any]:
        sessions = [session.result() for session in self.sessions]
        looks = [s["failure"] for s in sessions if s["driver"] == "planner"]
        return {
            **self.planned.result(),
            "failure": looks[-1] if looks else self.planned.plan.failure,
            "routes": self.routes,
            "sessions": sessions,
        }


class Release:
    """Ends a policy's move: the hand held something and was told to open three times in a row, or time is up."""

    def __init__(self, first: Frame, limit: int, *, holding: bool) -> None:
        self.first_step, self.limit = first.step, limit
        self.held, self.opens = holding, 0

    def end(self, frame: Frame, action: StepAction) -> str | None:
        if frame.step > self.first_step and frame.last.action.closed:
            self.held = frame.holding
        self.opens = self.opens + 1 if self.held and not action.closed else 0
        if self.opens == 3:
            return "release"
        return "step_limit" if frame.step - self.first_step + 1 >= self.limit else None
