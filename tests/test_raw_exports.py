"""The exporters that turn raw run folders into released tables accept only the exact, clean study."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from helpers import make_trial, write_run

from experiments import learning_audit
from experiments.ark_memory import rechecks
from experiments.ark_memory.placement import score_placement
from experiments.common import read_csv, write_json
from experiments.depth_audit import patterns, thresholds
from experiments.depth_audit import transfer as sensor
from experiments.dynamics import run as dynamics
from experiments.paper.score_paper import score_gap1
from experiments.transfer import (
    calibration,
    depth_check,
    export,
    first_look,
    partial,
    profile,
    repeat_words,
    score,
    views,
)
from experiments.transfer.partial_config import partial_runs
from experiments.transfer.prepare import SEED, configs
from experiments.transfer.view_config import view_runs
from vpvla.config import EvalConfig
from vpvla.controllers.selector import SuccessModel, TwoModelASM
from vpvla.controllers.support import TrainingSupport
from vpvla.provenance import file_digest
from vpvla.scenes import instruction_for, suite_tasks
from vpvla.schema import make_episode_key

POLICY = {"checkpoint": "ckpt", "config.yaml": "opts", "dataset_statistics.json": "stats"}
RICH_SELECTOR = "082758be7c847ae883ed0f9af84e855bdd672e57247cc8b69e0acaa34e23e3b5"
PLAN = {"feasible": True, "steps": [{"object": "spoon", "target": "towel"}]}
STUDY = {c.name: c for c in configs(Path("/lab/policy.pt"), Path("/lab/guarded.json"), Path("/lab/rich.json"))}


def test_released_summaries_are_rebuilt_byte_for_byte(tmp_path):
    """The study checks compare parsed values, which cannot tell an exact zero stored as 0 from 0.0."""

    def table(path):
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    released, learning = repeat_words.REFERENCE, rechecks.OUT.parent
    trials = read_csv(released / "paired.csv", score.Trial)
    probes = json.loads((released / "calibration.json").read_text())
    rebuilt = {
        released / "summary.json": score.score(trials, read_csv(released / "online.csv", score.OnlineTrial)),
        released / "calibration.json": {**probes, "results": calibration.evaluate(trials, probes["iid18_policy"])},
        sensor.OUT / "summary.json": sensor.summarize(read_csv(sensor.OUT / "trials.csv", sensor.SensorTrial)),
        partial.OUT / "summary.json": partial.summarize(read_csv(partial.OUT / "trials.csv", partial.PartialTrial)),
        views.OUT / "summary.json": views.summarize(table(views.OUT / "trials.csv")),
        repeat_words.OUT / "results.json": repeat_words.score(table(repeat_words.OUT / "trials.csv")),
        depth_check.OUT / "depth_historical.json": depth_check.evaluate(),
        depth_check.OUT / "depth_iid27.json": depth_check.evaluate(released),
        thresholds.PATH: thresholds.report(),
        learning / "comparisons.json": learning_audit.compact_analysis(learning),
        rechecks.OUT / "frozen.json": rechecks.summarize(table(rechecks.OUT / "frozen.csv")),
        rechecks.OUT / "placement.json": score_placement(table(rechecks.OUT / "placement.csv")),
        rechecks.OUT / "retarget.json": rechecks.score_retarget(table(rechecks.OUT / "retarget.csv")),
    }
    copy = tmp_path / "copy.json"
    for path, report in rebuilt.items():
        write_json(copy, report)
        assert copy.read_bytes() == path.read_bytes(), path


def _guard() -> TwoModelASM:
    """Prefers the policy when the move was trained, and the planner otherwise."""

    def model(intercept):
        result = SuccessModel(["plan_ok"], tasks=[])
        result.model.mean, result.model.std, result.model.w = np.zeros(1), np.ones(1), np.zeros(1)
        result.model.b = intercept
        return result

    support = TrainingSupport(frozenset(["known command"]), frozenset([("spoon", "towel")]))
    return TwoModelASM(model(-1), model(1), support=support)


def _planner_data(features: dict | None = None, **values) -> dict:
    return {
        "task_source": "vlm",
        "vlm_plan_feasible": True,
        "vlm_plan": PLAN,
        "plans": [{"success": True, "ee_path_length": 0.2, "ee_straight_length": 0.18}],
        "features": {
            "grasp_sam3_count": 1,
            "place_sam3_count": 1,
            "place_valid_depth_frac": 0.9,
            **(features or {}),
        },
        **values,
    }


@contextmanager
def _edited(path: Path, edit):
    """Change the manifest, or the first record of a log, for the duration of one check."""
    original = path.read_text()
    first, *rest = [original] if path.name == "run.json" else original.splitlines()
    data = json.loads(first)
    edit(data)
    path.write_text("\n".join([json.dumps(data), *rest]))
    yield
    path.write_text(original)


def _write_transfer_run(folder: Path, name: str, guard: Path, **values):
    cfg = STUDY[name]
    inputs = dict(POLICY) if cfg.needs_policy_server() else {}
    data = {}
    prompt = None
    if cfg.controller == "planner":
        data = _planner_data()
    elif cfg.per_subtask_routing:
        inputs["selector"] = RICH_SELECTOR
        prompt = "put the spoon on the towel" if cfg.subtask_prompt == "atomic" else None
    elif cfg.controller == "selector":
        inputs["selector"] = file_digest(guard)
        data = {"policy_data": {}, "escalated": False, "selector": {"choice": "vla"}}
    records = []
    for task in cfg.resolved_tasks():
        command = instruction_for(cfg.instruction_set, task) or f"move {task}"
        if cfg.per_subtask_routing:
            segment = {"step_idx": 0, "instruction": prompt or command, "steps": 3}
            data = {"policy_data": {"handoff_used": True}, "vlm_plan": PLAN, "policy_segments": [segment]}
        for i in range(cfg.layouts.episodes):
            success = cfg.controller != "planner" or i % 2 == 0
            trial = {"instruction": command, "success": success, "controller": data, **values}
            records.append(make_trial(task, i, SEED, **trial))
    write_run(folder / name, cfg, records, inputs)


def test_transfer_export_accepts_only_the_clean_fixed_study(tmp_path, monkeypatch):
    root, out = tmp_path / "runs", tmp_path / "released"
    guard = root / "models/guarded.json"
    _guard().save(guard)
    for name in STUDY:
        _write_transfer_run(root, name, guard)
    verified = []
    monkeypatch.setattr(first_look, "verify", lambda folder, rows: verified.append((folder, rows)))
    report = export.export(root, out)
    rows = read_csv(out / "paired.csv", score.Trial)
    assert verified == [(out, rows)] and len(rows) == 4 * 128 + 3 * 256
    assert report["cells"]["t1_clean"]["successes"] == dict(planner=64, policy=128, A=128, F=64, L=64, G=128, union=128)
    assert report["online"]["guard_successes"] == 128 and report["online"]["choice_disagreements"] == 0
    assert report["online"]["atomic_activations"] == 128
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["exports"] == {name: file_digest(out / name) for name in first_look.FILES}
    assert provenance["sha256"] == {
        **POLICY,
        "guarded": file_digest(guard),
        "rich": RICH_SELECTOR,
        "runtime": "runtime",
        "simulator": "sim",
    }

    def rejects(name, file, edit, match):
        with _edited(root / name / file, edit), pytest.raises(ValueError, match=match):
            export.verified_runs(root)

    for dirty in (None, True):
        rejects("t1_vla", "run.json", lambda d, x=dirty: d["provenance"].update(dirty=x), "source revision in t1_vla")
        rejects("t1_vla", "run.json", lambda d, x=dirty: d["provenance"]["simulator"].update(dirty=x), "source revision")
    rejects("t1_vla", "run.json", lambda d: d["provenance"].pop("simulator"), "source revision")
    rejects("t1_vla", "run.json", lambda d: d.update(provenance={}), "Missing provenance for t1_vla")
    rejects("t1_vla", "run.json", lambda d: d.update(run_name="t2_vla"), "Missing provenance for t1_vla")
    rejects("t1_vla", "run.json", lambda d: d["config"].update(workers=8), "configuration of t1_vla.*workers")
    rejects("t2_vla", "run.json", lambda d: d["provenance"]["inputs"].pop("config.yaml"), "Unknown policy inputs")
    rejects(
        "t2_vla", "run.json", lambda d: d["provenance"]["inputs"]["checkpoint"].update(sha256="x"), "checkpoint changed"
    )
    for name in ("t5_guarded", "t5_prompt_atomic"):
        rejects(name, "run.json", lambda d: d["provenance"]["inputs"]["selector"].update(sha256="x"), "Wrong .*selector")
    for change in ({"layout_seed": 28}, {"layout_truth": {}}, {"layout_truth": None}, {"instruction": ""}):
        rejects("t1_plan_harsh", "episodes.jsonl", lambda d, x=change: d.update(x), "measured iid27 layouts")
    rejects("t2_vla", "episodes.jsonl", lambda d: d.update(instruction="other"), "wording intervention")
    export.verified_runs(root)

    def other_prompt(data):
        data["controller"]["policy_segments"][0]["instruction"] = "other"

    with (
        _edited(root / "t5_prompt_atomic/episodes.jsonl", other_prompt),
        pytest.raises(ValueError, match="Unverified atomic prompt"),
    ):
        export.export(root, out)


def test_rescored_routing_cells_keep_the_word_sets_last(tmp_path):
    for variant in ("seen", "t5"):
        _guard().save(tmp_path / f"asm_unified_{variant}.json")
    missing = score_gap1(tmp_path, tmp_path)["missing"]
    assert missing.index("vlapl_novel_iid18") < missing.index("vlmplan_words_synonyms_paper_none")


def test_rewording_export_requires_matching_repeats(tmp_path):
    for folder in ("transfer", "repeat_words"):
        for name in ("t1_vla", "t2_vla"):
            _write_transfer_run(tmp_path / folder, name, tmp_path)
    rows, audit = repeat_words.extract(tmp_path)
    assert len(rows) == 128 and set(audit) == set(repeat_words.NAMES)
    assert repeat_words.score(rows)["overall"]["successes"]["synonym_repeat"] == 128
    path = tmp_path / "repeat_words/t2_vla"
    assert audit["synonym_repeat"]["episodes"] == file_digest(path / "episodes.jsonl")
    with _edited(path / "episodes.jsonl", lambda d: d.update(instruction="other")), pytest.raises(ValueError):
        repeat_words.extract(tmp_path)
    with (
        _edited(path / "run.json", lambda d: (d.update(git_commit="b"), d["provenance"].update(commit="b"))),
        pytest.raises(ValueError, match="Mixed code revisions"),
    ):
        repeat_words.extract(tmp_path)
    (path / "run.json").unlink()
    with pytest.raises(ValueError, match="Missing provenance for t2_vla"):
        repeat_words.extract(tmp_path)


def test_partial_depth_export_reads_every_arm_and_the_shared_policy(tmp_path):
    root, transfer = tmp_path / "partial", tmp_path / "transfer"
    guard = transfer / "models/guarded.json"
    _guard().save(guard)
    _write_transfer_run(transfer, "t5_vla", guard)
    for cfg in partial_runs():
        mode = cfg.noise.missing_depth
        _, pattern, loss = mode.split("_")
        plane = cfg.planner.depth_completion == "target_plane"
        records = []
        for key in sorted(partial.KEYS):
            eligible = key in partial.ELIGIBLE
            data = _planner_data(missing_depth=mode, target_depth_missing=eligible, initial_place_error_xy=0.004)
            if eligible:
                side = "left" if pattern == "side" else "scatter"
                data["first_target_dropout"] = {"visible": 100, "removed": int(loss), "pattern": side}
                if plane:
                    data["features"].update(place_plane_used=True, place_plane_shift_m=0.002)
            records.append(make_trial(*key, SEED, success=plane, controller=data))
        write_run(root / cfg.name, cfg, records, {})
    rows, meta = partial.extract(root, transfer)
    assert len(rows) == 2048 and len(meta["runs"]) == 9 and meta["guard"] == file_digest(guard)
    assert (rows[0].error_mm, rows[0].removed, rows[0].shift_mm) == (4.0, 80, None)
    report = partial.summarize(rows)
    assert report["50"]["correction_side"] == dict(diff_pp=100.0, ci_pp=[100.0, 100.0], positive=224, negative=0)

    arm = root / "target_side_50_plane"
    with (
        _edited(arm / "run.json", lambda d: d["provenance"]["simulator"].update(source_sha256="x")),
        pytest.raises(ValueError, match="Wrong source for target_side_50_plane"),
    ):
        partial.extract(root, transfer)
    with (
        _edited(arm / "episodes.jsonl", lambda d: d["controller"].update(target_depth_missing=None)),
        pytest.raises(ValueError, match="Wrong simulated intervention"),
    ):
        partial.extract(root, transfer)
    lines = (arm / "episodes.jsonl").read_text().splitlines()
    (arm / "episodes.jsonl").write_text("\n".join(lines[1:]))
    with pytest.raises(ValueError, match="unexpected trials in target_side_50_plane"):
        partial.extract(root, transfer)
    (transfer / "t5_vla/run.json").unlink()
    with pytest.raises(ValueError, match="Missing provenance for t5_vla"):
        partial.extract(root, transfer)


def test_second_view_export_checks_both_simulated_faults(tmp_path):
    _write_transfer_run(tmp_path / "transfer", "t5_vla", tmp_path)
    for cfg in view_runs():
        arm = cfg.name.removeprefix("look_")
        records = []
        for task, i in sorted(views.KEYS):
            eligible = (task, i) in views.ELIGIBLE
            data = _planner_data(
                {"place_points": 9, "place_plane_shift_m": 0.02},
                missing_depth="target_mixed_80",
                target_depth_missing=eligible,
            )
            fault = {"visible": 100, "removed": 80, "pattern": "left" if i % 2 else "scatter"}
            if eligible:
                data["first_target_dropout"] = fault
            if arm in ("second", "shared"):
                data["side_view"] = {"seconds": 0.02, "filled": 7, **(fault if arm == "shared" and eligible else {})}
            records.append(make_trial(task, i, SEED, success=arm == "second", controller=data))
        write_run(tmp_path / "views" / cfg.name, cfg, records, {})
    rows, meta = views.extract(tmp_path)
    assert len(rows) == 256 and len(meta["runs"]) == 5
    assert rows[0]["second_filled"] == 7 and rows[0]["policy"] == 1
    assert views.summarize(rows)["second"]["targeted"]["rescues"] == 224

    shared = tmp_path / "views/look_shared/episodes.jsonl"
    for edit, match in (
        (lambda d: d["controller"].update(missing_depth="target"), "Wrong intervention"),
        (lambda d: d["controller"]["side_view"].update(seconds=0), "auxiliary readout"),
        (lambda d: d["controller"]["side_view"].pop("removed"), "Wrong secondary fault"),
        (lambda d: d["controller"]["side_view"].update(removed=79), "Inconsistent simulated loss"),
    ):
        with _edited(shared, edit), pytest.raises(ValueError, match=match):
            views.extract(tmp_path)


def test_execution_export_reads_only_the_released_logs(tmp_path):
    calls = {"vla": {"calls": 2, "seconds": 0.1}}
    records = [
        make_trial("task", i, SEED, model_calls=calls, episode_stats={"is_src_obj_grasped": True}) for i in range(2)
    ]
    write_run(tmp_path / "t1_vla", STUDY["t1_vla"], records, POLICY)
    files = {"manifest": tmp_path / "t1_vla/run.json", "episodes": tmp_path / "t1_vla/episodes.jsonl"}
    source = {"t1_vla": {key: file_digest(path) for key, path in files.items()}}
    rows = list(profile.extract(tmp_path, source))
    assert [(r["index"], r["vla_calls"], r["sam_calls"], r["ever_grasped"]) for r in rows] == [
        (0, 2, 0, 1),
        (1, 2, 0, 1),
    ]
    for path in files.values():
        with _edited(path, lambda d: None), pytest.raises(ValueError, match="Unrecognized transfer input"):
            list(profile.extract(tmp_path, source))
    write_run(tmp_path / "t1_vla", STUDY["t1_vla"], [make_trial("task", 0, SEED)], POLICY)
    source = {"t1_vla": {key: file_digest(path) for key, path in files.items()}}
    with pytest.raises(ValueError, match="grasp record"):
        list(profile.extract(tmp_path, source))


def test_calibration_history_recovers_each_command_from_the_planner_log(tmp_path):
    tasks = suite_tasks("novel")

    def write(folder, **values):
        records = [make_trial(t, i, 18, **{"success": i % 3 == 0, **values}) for t in tasks for i in range(48)]
        write_run(tmp_path / folder, EvalConfig(name=folder), records, {})

    write("vlapl_novel_iid18", instruction="")
    write("vlmplan_novel_iid18_none", success=False)
    history = calibration.calibration_prefix(tmp_path)
    assert len(history) == 8 and all(v == [int(i % 3 == 0) for i in range(48)] for v in history.values())
    write("vlmplan_novel_iid18_none", instruction="the same command")
    with pytest.raises(ValueError, match="duplicate probe"):
        calibration.calibration_prefix(tmp_path)
    log = tmp_path / "vlapl_novel_iid18/episodes.jsonl"
    with _edited(log, lambda d: d.update(layout_seed=17)), pytest.raises(ValueError, match="Layout seed"):
        calibration.calibration_prefix(tmp_path)


def test_camera_stress_export_requires_the_assigned_frames(tmp_path, monkeypatch):
    prior, root = tmp_path / "prior", tmp_path / "sensor"
    _guard().save(prior / "guarded.json")
    reference = {**POLICY, "simulator": "sim", "guarded": file_digest(prior / "guarded.json")}
    write_json(prior / "provenance.json", {"sha256": reference})
    monkeypatch.setattr(sensor, "PRIOR", prior)
    frames = patterns.assignment()
    for cfg in patterns.jobs(Path("/lab/policy.pt")):
        arm = cfg.name.removeprefix("sensor_")
        mode, _, method = arm.partition("_")
        records = []
        for task, i in patterns.KEYS:
            data = {}
            if arm != "rgb":
                frame = frames.get(make_episode_key(task, patterns.SEED, True, i))
                data = _planner_data(missing_depth=f"paired_{mode}", target_depth_missing=bool(frame))
                if frame:
                    counts = {"visible": 10, "removed": 6, "unresolved": 1, "paired": 3, "censored": 0}
                    data["first_target_dropout"] = {"pattern": frame, "signed": mode == "signed", **counts}
                    data["features"]["place_plane_used"] = method == "plane"
            records.append(make_trial(task, i, patterns.SEED, success=method != "raw", controller=data))
        write_run(root / cfg.name, cfg, records, POLICY if arm == "rgb" else {"depth_bank": "bank"})
    rows, audit = sensor.extract(root)
    assert len(rows) == 4 * 128 and len(audit["runs"]) == 5 and audit["commit"] == "abc"
    effect = sensor.summarize(rows)["gaps"]["plane_minus_raw"]
    assert effect == {"diff_pp": 100.0, "ci_pp": [100.0, 100.0], "up": 112, "down": 0}

    def wrong_frame(data):
        data["controller"].update(target_depth_missing=not data["controller"]["target_depth_missing"])

    for name, file, edit, match in (
        ("rgb", "run.json", lambda d: d["provenance"].update(dirty=None), "source revision in sensor_rgb"),
        ("rgb", "run.json", lambda d: d["provenance"]["simulator"].update(source_sha256="x"), "Wrong simulator"),
        ("rgb", "run.json", lambda d: d["provenance"]["inputs"]["checkpoint"].update(sha256="x"), "action policy"),
        ("gaps_raw", "run.json", lambda d: d["provenance"]["inputs"].clear(), "Depth archive missing"),
        ("gaps_raw", "episodes.jsonl", lambda d: d.update(layout_truth={}), "measured iid34 layouts"),
        ("gaps_raw", "episodes.jsonl", wrong_frame, "Wrong frame"),
    ):
        with _edited(root / f"sensor_{name}" / file, edit), pytest.raises(ValueError, match=match):
            sensor.extract(root)


def test_learning_cohort_excludes_failed_plans_and_overlapping_layouts(tmp_path):
    root, fresh = tmp_path / "paper_runs", tmp_path / "transfer"
    tasks = suite_tasks("simpler")

    def write(folder, seed, count, *, layout=None, failed=0):
        """The first `failed` layouts of the first task have no feasible pregrasp."""
        records = []
        for task in tasks:
            for i in range(count):
                data = _planner_data({"grasp_reach_m": 0.1 + 0.001 * i})
                if task == tasks[0] and i < failed:
                    data["plans"] = [{"success": False}]
                truth = {"source_xy": [i, layout or seed]}
                records.append(make_trial(task, i, seed, success=i % 2 == 0, controller=data, layout_truth=truth))
        write_run(folder, EvalConfig(name=folder.name), records, {})

    write(root / "vlmplan_iid11_harsh", 11, 100, failed=51)
    write(root / "vlapl_iid11", 11, 100)
    for name in ("t1_plan_harsh", "t1_vla"):
        write(fresh / name, 27, 32, failed=2)
    cohort = tmp_path / "learning/trials.npz"
    dynamics.export(root, cohort, fresh)
    (x, y, z, w), context = dynamics.load_data(cohort)
    assert (len(x), len(z), context["test_seed"]) == (349, 126, 27)
    assert set(context["sha256"]) == {"vlmplan_iid11_harsh", "vlapl_iid11", "t1_plan_harsh", "t1_vla"}
    assert x.shape[1] == len(dynamics.FEATURES) + len(tasks) and y.shape == (349, 2) and w.shape == (126, 2)

    for name in ("t1_plan_harsh", "t1_vla"):
        write(fresh / name, 27, 32, layout=11)
    with pytest.raises(ValueError, match="Overlapping"):
        dynamics.export(root, cohort, fresh)
    for name in ("t1_plan_harsh", "t1_vla"):
        write(fresh / name, 27, 31)
    with pytest.raises(ValueError, match="Incomplete standard trial set"):
        dynamics.export(root, cohort, fresh)
