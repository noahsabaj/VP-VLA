"""Exercise acquisition, timing selection and held-out validation without a GPU."""

import csv
import json
from pathlib import Path

import pytest

from experiments.paper import speed_check, sweep_optimizations
from vpvla.config import EvalConfig
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, read_manifest, write_manifest


def emit(config: EvalConfig, path: Path, *, held_out: bool = False):
    stamp = {
        "dirty": False,
        "commit": "fixture",
        "source_sha256": "a" * 64,
        "inputs": {},
        "simulator": {"dirty": False, "source_sha256": "b" * 64},
    }
    write_manifest(path, RunManifest(config.name, config.to_dict(), "fixture", provenance=stamp))
    # Fastest planner loses one clean trial but gains it back in harsh depth.
    # The selected policy passes the timing screen and then fails on new layouts.
    name = config.name
    count = 39 if "_t200_screw_clean" in name else 41 if "_t200_screw_harsh" in name else 40
    seconds = 1 if "_t200_screw_" in name else 2 if "_t075_screw_" in name or "_s1_sam2" in name else 4
    if held_out and "_s1_sam2" in name:
        count = 38
    for j, (task, i) in enumerate(sorted(speed_check.TASKS)):
        rec = EpisodeRecord(
            f"{task}/{i}",
            task,
            i,
            config.layouts.seed,
            True,
            "place",
            j < count,
            3,
            seconds,
            layout_truth={"source_xy": [1, i]},
        )
        append_episode(path, rec)
    return path


def test_timing_and_paired_check(tmp_path, monkeypatch):
    tuning = tmp_path / "sweep"
    profile_file = tuning / "winning_profile.json"
    args = ["--runs-dir", str(tuning), "--out-profile", str(profile_file)]
    monkeypatch.setattr(
        sweep_optimizations, "run_eval", lambda config, machine: emit(config, machine.run_dir(config.name))
    )
    sweep_optimizations.main(args)
    expected = json.loads(profile_file.read_text())
    sweep_optimizations.main([*args, "--score-only"])
    assert json.loads(profile_file.read_text()) == expected
    assert expected["planner"]["winner"]["name"] == "sweep_plan_t075_screw"
    assert expected["vlapl"]["winner"]["name"] == "sweep_vlapl_s1_sam2"
    validation = tmp_path / "validation"
    speed_check.prepare(tuning, validation, expected)
    assert len(list((validation / "configs").glob("*.json"))) == 9
    for file in (validation / "configs").glob("*.json"):
        cfg = EvalConfig.load(file)
        assert cfg.layouts.seed == 28 and cfg.episode_range == (0, 16)
        emit(cfg, validation / cfg.name, held_out=True)
    out = tmp_path / "result"
    speed_check.export(tuning, validation, out, expected)
    result = json.loads((out / "validation.json").read_text())
    assert result["vlapl"]["losses"] == 2
    assert result["vlapl"]["speed_ratio"] == 2
    assert not result["vlapl"]["within_observed_budget"]
    assert "gain_pp" not in result["mimic"]
    assert result["handoff"]["candidate"] == "sweep_handoff_on"
    assert len(json.loads((out / "selection_sources.json").read_text())) == 22
    path = tuning / "sweep_vlapl_s1_sam2" / "run.json"
    original = path.read_text()
    changed = json.loads(original)
    changed["provenance"]["source_sha256"] = "changed-in-one-arm"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="source_sha256"):
        speed_check.selection(tuning, expected)
    path.write_text(original)
    with (out / "selection.csv").open() as f:
        selection = list(csv.DictReader(f))
    speed_check.verify_selection(selection, expected)
    expected["vlapl"]["winner"] = expected["vlapl"]["baseline"]
    with pytest.raises(ValueError, match="Incorrect choice"):
        speed_check.verify_selection(selection, expected)
    selection[0]["seconds"] = "nan"
    with pytest.raises(ValueError, match="positive time"):
        speed_check.verify_selection(selection, expected)
    with pytest.raises(ValueError, match="Duplicated"):
        speed_check.cells([*selection[1:], selection[1]])
    bad = tuning / "sweep_vlapl_s1_sam2"
    manifest = read_manifest(bad)
    manifest.provenance["source_sha256"] = "unexpected"
    write_manifest(bad, manifest)
    with pytest.raises(ValueError, match="Incompatible source"):
        sweep_optimizations.main([*args, "--score-only"])


def test_ineligible_templates_are_excluded(tmp_path):
    profile = {
        s: {"winner": {"params": params}}
        for s, params in zip(
            speed_check.SERIES,
            [
                dict(action_stride=1, sam_refresh_every=2),
                dict(planning_time=0.5, use_screw_precheck=True),
                dict(handoff_first_look=True),
                dict(mimic_execute=8, mimic_action_steps=5),
            ],
            strict=True,
        )
    }
    files = sweep_optimizations.generate_optimized_configs(
        Path("experiments/paper/configs"),
        tmp_path / "configs",
        profile,
        models_dir=tmp_path,
        vlapl_ckpt="/model/selected.pt",
    )
    assert all("mimic_p/" not in f.read_text() for f in files)
    assert any("mimic0" in f.name for f in files)
    assert (
        EvalConfig.load(tmp_path / "configs" / "g1_energy_vlapl_t1_clean.json").policy.ckpt_path == "/model/selected.pt"
    )
