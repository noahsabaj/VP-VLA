"""Guarded and calibrated selectors read neither the task name nor anything after the first look."""

from dataclasses import replace

import numpy as np
import pytest

from vpvla.analysis import Run, offline_asm_eval
from vpvla.config import EvalConfig, PolicyConfig
from vpvla.controllers.selector import SelectorController, SuccessModel, TwoModelASM
from vpvla.controllers.support import PolicyCalibration, TrainingSupport, geometric_choice
from vpvla.schema import EpisodeRecord

LOOK = {
    "task_source": "vlm",
    "vlm_plan_feasible": True,
    "vlm_plan": {"feasible": True, "steps": [{"object": "spoon", "target": "towel"}]},
    "plans": [{"success": True, "ee_path_length": 0.2, "ee_straight_length": 0.18}],
    "features": {"grasp_sam3_count": 1, "place_sam3_count": 1, "place_valid_depth_frac": 0.90},
}
SUPPORT = TrainingSupport(frozenset(["place spoon on towel"]), frozenset([("spoon", "towel")]))


def _guarded(calibration: PolicyCalibration | None = None) -> TwoModelASM:
    """The policy looks better than the planner in every trial."""

    def success(intercept: float) -> SuccessModel:
        model = SuccessModel(["plan_ok"], tasks=[])
        model.model.mean, model.model.std, model.model.w = np.zeros(1), np.ones(1), np.zeros(1)
        model.model.b = intercept
        return model

    return TwoModelASM(success(-1), success(1), support=SUPPORT, calibration=calibration)


def test_guard_trusts_the_models_only_for_known_requests_or_moves(tmp_path) -> None:
    model = _guarded()
    loaded = TwoModelASM.load(model.save(tmp_path / "model.json"))
    assert loaded.to_json() == model.to_json()
    exact = loaded.decide(LOOK, "unknown-id", "PLACE, spoon  on towel!")
    assert (exact["choice"], exact["support"]) == ("vla", "wording")
    paraphrase = loaded.decide(LOOK, "another-id", "leave the utensil on the fabric")
    assert (paraphrase["choice"], paraphrase["support"]) == ("vla", "move")
    ambiguous = {**LOOK, "features": {**LOOK["features"], "grasp_sam3_count": 2}}
    longer = {**LOOK, "vlm_plan": {**LOOK["vlm_plan"], "steps": LOOK["vlm_plan"]["steps"] * 2}}
    for other in (ambiguous, longer):
        decision = loaded.decide(other, "toy", "new")
        assert decision == {"support": "none", "choice": "planner", "reason": "geometry"}
        later = {"target_depth_missing": True, "success": True, "failure": "grasp missed"}
        changed = {**other, **later, "plans": [*other["plans"], {"success": False}]}
        assert loaded.decide(changed, "unseen", "new") == decision
    refused = loaded.decide({**LOOK, "vlm_plan_feasible": False}, "toy", "place spoon on towel")
    assert (refused["choice"], refused["support"]) == ("vla", "wording") and "not pick-and-place" in refused["reason"]
    with pytest.raises(ValueError, match="task-free"):
        TwoModelASM(SuccessModel(["plan_ok"]), loaded.vla, support=loaded.support)


def test_geometric_fallback_uses_measured_depth_and_first_plan() -> None:
    assert geometric_choice({**LOOK, "features": {"place_valid_depth_frac": 0.30}}) == "planner"
    assert geometric_choice({**LOOK, "features": {"place_valid_depth_frac": 0.29}}) == "vla"
    assert geometric_choice({**LOOK, "features": {}}) == "vla"
    assert geometric_choice({**LOOK, "vlm_plan_feasible": False}) == "vla"
    assert geometric_choice({**LOOK, "plans": [{"success": False}, {"success": True}]}) == "vla"


def test_offline_scoring_uses_the_instruction_of_each_trial(tmp_path) -> None:
    session = {"plans": LOOK["plans"], "features": {**LOOK["features"], "place_sam3_count": 2}}
    ambiguous = {**{key: LOOK[key] for key in LOOK if key not in session}, "sessions": [session]}
    a = EpisodeRecord("toy/e11/0", "toy", 0, 11, True, "place spoon on towel", False, 5, 0.1, controller=ambiguous)
    b = replace(a, episode_key="toy/e11/1", episode_id=1, instruction="new")
    policy = [replace(x, success=True) for x in (a, b)]
    summary = offline_asm_eval(Run(tmp_path, None, [a, b]), Run(tmp_path, None, policy), _guarded())
    assert summary["choices"] == {("toy", 0): "vla", ("toy", 1): "planner"}


@pytest.mark.parametrize(("mode", "choice"), [("scene", "vla"), ("request", "planner")])
def test_calibration_replaces_the_policy_model_for_recorded_requests(tmp_path, mode, choice) -> None:
    asm = _guarded(PolicyCalibration(mode, {"command 2": (0, 1) * 4}))
    router = TwoModelASM.load(asm.save(tmp_path / "asm.json"))
    assert router.to_json() == asm.to_json()
    decision = router.decide(LOOK, "not a task", "Command 2!")
    assert (decision["choice"], decision["p_vla"]) == (choice, 0.5)
    assert router.decide(LOOK, "other", "Command 2!") == decision
    # Requests without earlier outcomes keep the guard.
    unknown = {**LOOK, "features": {"place_valid_depth_frac": 0.7}}
    assert router.decide(unknown, "other", "new")["choice"] == "planner"
    assert router.decide(unknown, "other", "place spoon on towel")["choice"] == "vla"
    no_depth = {**LOOK, "features": {"place_valid_depth_frac": 0.1}}
    assert router.decide(no_depth, "other", "command 2")["choice"] == "vla"
    # It needs a policy of its own and one choice for each episode.
    alone = EvalConfig("x", policy=PolicyConfig(handoff_first_look=False))
    assert SelectorController(None, None, router, alone).asm is router  # type: ignore[arg-type]
    for settings in (EvalConfig("x"), replace(alone, per_subtask_routing=True)):
        with pytest.raises(ValueError, match="independent"):
            SelectorController(None, None, router, settings)  # type: ignore[arg-type]


@pytest.mark.parametrize("samples", [{"a": ()}, {"a": (0,), "b": (1, 1)}, {"a": (2,)}, {"A!": (0,)}])
def test_calibration_needs_one_budget_of_binary_outcomes(samples) -> None:
    with pytest.raises(ValueError):
        PolicyCalibration("scene", samples)
