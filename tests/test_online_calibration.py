"""Executable calibrated rules, set order, integrity checks and paired online comparisons."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.transfer.export import _csv, _json
from experiments.transfer.online_calibration import TASKS, extract, load, summarize
from experiments.transfer.online_setup import ARMS, SEED, models, schedule
from vpvla.controllers.selector import SelectorController, SuccessModel, TwoModelASM
from vpvla.controllers.support import PolicyCalibration, TrainingSupport
from vpvla.provenance import file_digest
from vpvla.schema import EpisodeRecord, RunManifest, write_manifest

HISTORY = {f"command {i}": [0, 1] * 4 + [1] * 40 for i in range(8)}
DATA = {
    "task_source": "vlm",
    "vlm_plan_feasible": True,
    "vlm_plan": {"feasible": True, "steps": [{"object": "ball", "target": "tray"}]},
    "plans": [{"success": True}],
    "features": {"place_valid_depth_frac": 0.7},
}


def guard():
    def model(b):
        result = SuccessModel(["plan_ok"], tasks=[])
        result.model.mean, result.model.std, result.model.w = np.zeros(1), np.ones(1), np.zeros(1)
        result.model.b = b
        return result

    return TwoModelASM(model(-1), model(1), support=TrainingSupport(frozenset(["familiar"]), frozenset([("a", "b")])))


def test_live_calibration_uses_only_fixed_prefix_and_ignores_task_id(tmp_path):
    selectors = models(guard(), HISTORY)
    assert tuple(selectors) == ARMS
    for arm, asm in selectors.items():
        router = TwoModelASM.load(asm.save(tmp_path / (arm + ".json")))
        assert router.to_json() == asm.to_json()
        choice = router.decide(DATA, "not a task", instruction="Command 2!")
        assert choice["choice"] == ("vla" if arm == "scene" else "planner")
        assert router.decide(DATA, "other", instruction="Command 2!") == choice
        assert router.decide(DATA, "other", instruction="new")["choice"] == "planner"
        assert router.decide(DATA, "other", instruction="familiar")["choice"] == "vla"
        no_depth = {**DATA, "features": {"place_valid_depth_frac": 0.1}}
        assert router.decide(no_depth, "other", instruction="command 2")["choice"] == "vla"
        if arm != "guard":
            assert choice["p_vla"] == 0.5
            with pytest.raises(ValueError, match="unweighted"):
                router.decide(DATA, "other", instruction="command 2", energy_lambda=1)
            with pytest.raises(ValueError, match="independent"):
                SelectorController(None, None, router, handoff_first_look=True)
    for samples in ({"a": ()}, {"a": (0,), "b": (1, 1)}, {"a": (2,)}, {"A!": (0,)}):
        with pytest.raises(ValueError):
            PolicyCalibration("scene", samples)
    with pytest.raises(ValueError, match="transfer guard"):
        models(selectors["scene"], HISTORY)


def test_full_matched_execution_audit_with_synthetic_outcomes(tmp_path):
    """Mimic the log format and controller choices for all nine small shards."""
    root, ref = tmp_path / "executed", tmp_path / "earlier"
    model = guard()
    model.save(ref / "guarded.json")
    _json(ref / "calibration.json", {"iid18_policy": HISTORY})
    frozen = {"checkpoint": "ckpt", "config.yaml": "opts", "dataset_statistics.json": "stats"}
    _json(ref / "provenance.json", {"sha256": {**frozen, "simulator": "sim"}})
    selectors = models(model, HISTORY)
    for arm, selector in selectors.items():
        selector.save(root / "models" / f"{arm}.json")
    order = []
    for block, arm, cfg in schedule(Path("policy"), root):
        assert not cfg.policy.handoff_first_look and not cfg.escalate_on_failure
        order.append(arm[0])
        out = root / cfg.name
        stamp = {
            "commit": "abc",
            "source_sha256": "runtime",
            "inputs": {k: {"sha256": v} for k, v in frozen.items()},
            "dirty": False,
            "simulator": {"source_sha256": "sim", "dirty": False},
        }
        stamp["inputs"]["selector"] = {"sha256": file_digest(Path(cfg.selector_path))}
        write_manifest(out, RunManifest(cfg.name, cfg.to_dict(), git_commit="abc", provenance=stamp))
        with (out / "episodes.jsonl").open("w") as stream:
            for i in range(*cfg.episode_range):
                for n, task in enumerate(TASKS):
                    word = f"Command {n}"
                    decision = selectors[arm].decide(DATA, task, instruction=word)
                    policy = decision["choice"] == "vla"
                    event = {
                        **DATA,
                        "escalated": False,
                        "subtask_decisions": [decision],
                        "policy_data": {},
                        "selector": decision,
                        "policy_segments": [{"instruction": word, "steps": 1}] if policy else [],
                    }
                    rec = EpisodeRecord(
                        f"{task}/e{SEED}/{i}",
                        task,
                        i,
                        SEED,
                        True,
                        word,
                        policy or i >= 2,
                        2,
                        0.3,
                        layout_truth={"source_xy": [i, block]},
                        controller=event,
                    )
                    stream.write(json.dumps(rec.to_dict()) + "\n")
    assert "".join(order) == "gsrsrgrgs"
    rows, audit = extract(root, ref)
    assert len(rows) == 768 and len(audit["runs"]) == 9
    _csv(tmp_path / "test.csv", rows)
    assert load(tmp_path / "test.csv") == rows
    report = summarize(rows, HISTORY)
    assert report["arms"]["scene"]["successes"] == 256
    for d in report["comparisons"].values():
        assert d["improved"] and d["up"] == 16 and d["different_choice"]["n"] == 256
        assert d["leave_one_task_out_pp"] == [6.25, 6.25]
        assert d["holm_p"] == 2 * d["p"]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:], HISTORY)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*rows, rows[0]], HISTORY)
    with pytest.raises(ValueError, match="history"):
        summarize([replace(rows[0], policy_estimate=1.0), *rows[1:]], HISTORY)
    (root / "models/scene.json").write_text("{}")
    with pytest.raises(ValueError, match="calibration inputs"):
        extract(root, ref)
