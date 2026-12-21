"""Regression tests for cross-host drift, replay alignment, and safe resumption."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from vpvla.__main__ import _eval_config, build_parser
from vpvla.analysis import Run, compare_runs
from vpvla.config import EvalConfig, LayoutConfig, MachineConfig, NoiseConfig
from vpvla.provenance import check_identity, eval_provenance, run_lock, source_digest
from vpvla.runner import orchestrator
from vpvla.schema import (
    EpisodeRecord,
    RunManifest,
    append_episode,
    current_git_commit,
    matched_keys,
    read_manifest,
    write_manifest,
)


def test_scoped_eval_does_not_escape_output_root(monkeypatch, tmp_path):
    root = tmp_path / "personal"
    root.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (root / "outside").symlink_to(other, target_is_directory=True)
    machine = MachineConfig(runs_dir=str(root))
    monkeypatch.setenv("VPVLA_OUTPUT_ROOT", str(root))
    for name in (".", "../other/test", str(other / "absolute"), "outside/through-link"):
        with pytest.raises(ValueError, match="below"):
            orchestrator.run_eval(EvalConfig(name=name), machine)
    assert not list(other.iterdir())
    assert orchestrator.run_eval(EvalConfig(name="study/run"), machine, dry_run=True) == root / "study/run"
    assert not (root / "study").exists()


def test_config_overrides_and_typo(tmp_path) -> None:
    cfg = EvalConfig(name="x", suite="novel", layouts=LayoutConfig.parse("iid18", episodes=48))
    cfg.planner.task_source = "vlm"
    cfg.planner.planning_time = 0.75
    cfg.noise.seed = 123
    path = tmp_path / "run.json"
    path.write_text(json.dumps(cfg.to_dict()))
    args = build_parser().parse_args(
        ["eval", "--config", str(path), "--episode-range", "0", "4", "--depth-noise", "harsh", "--no-videos"]
    )
    actual = _eval_config(args)
    assert actual == replace(cfg, episode_range=(0, 4), noise=NoiseConfig(seed=123, depth="harsh"), save_videos=False)
    assert len(orchestrator.plan_work_items(actual)) == 32
    assert _eval_config(build_parser().parse_args(["eval", "--name", "x"])) == EvalConfig(name="x")
    with pytest.raises(ValueError, match="depht_noise"):
        EvalConfig.from_dict({"name": "x", "depht_noise": "harsh"})
    with pytest.raises(ValueError, match="duplicates"):
        replace(cfg, tasks=[cfg.resolved_tasks()[0]] * 2).validate()


def test_all_paper_configs_are_valid() -> None:
    for path in (Path(__file__).resolve().parents[1] / "experiments/paper/configs").glob("*.json"):
        EvalConfig.load(path).validate()


def test_manifest_commit_belongs_to_package(monkeypatch, tmp_path) -> None:
    expected = current_git_commit()
    monkeypatch.chdir(tmp_path)
    assert current_git_commit() == expected


def test_runtime_and_model_identity(tmp_path) -> None:
    (tmp_path / "pkg").mkdir()
    source = tmp_path / "pkg/helper.py"
    source.write_text("x = 1")
    old = source_digest(tmp_path, ["pkg"])
    (tmp_path / "pkg/helper.pyc").write_bytes(b"cache")
    assert source_digest(tmp_path, ["pkg"]) == old
    source.write_text("x = 2")
    assert source_digest(tmp_path, ["pkg"]) != old

    model = tmp_path / "model.pt"
    model.write_bytes(b"weights-A")
    machine = MachineConfig(default_ckpt=str(model))
    cfg = EvalConfig(name="v", controller="vla")
    before = eval_provenance(cfg, machine)
    check_identity(before, {**before, "commit": "docs-only"})
    model.write_bytes(b"weights-B")
    with pytest.raises(ValueError, match="inputs"):
        check_identity(before, eval_provenance(cfg, machine))
    with pytest.raises(ValueError, match="source_sha256"):
        check_identity(before, {**before, "source_sha256": "other-source"})


def test_run_lock_is_exclusive_and_recovers(tmp_path) -> None:
    with run_lock(tmp_path), pytest.raises(RuntimeError, match="Another process"), run_lock(tmp_path):
        pytest.fail("second writer acquired lock")
    with run_lock(tmp_path):
        assert tmp_path.is_dir()


def test_machine_versions_are_role_specific_and_keep_private_settings_out(monkeypatch):
    import sys

    from vpvla.environment import difference, inventory

    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://private.example.invalid/index")
    machine = MachineConfig(simpler_python=sys.executable, starvla_python=sys.executable)
    found = inventory(machine, ("simpler", "starvla"))
    assert found["simpler"]["numpy"] == found["starvla"]["numpy"]
    assert found["simpler"]["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}.")
    assert "private" not in json.dumps(found) and sys.executable not in json.dumps(found)
    assert inventory(machine, ("sam31",)) == {"sam31": {"available": False}}
    with pytest.raises(ValueError, match="role"):
        inventory(machine, ("unknown",))
    changed = {"simpler": found["simpler"], "starvla": {**found["starvla"], "torch": "other"}}
    assert len(list(difference(found, changed))) == 1
    with pytest.raises(ValueError, match=r"starvla\.torch"):
        check_identity({"environment": found}, {"environment": changed})


def test_record_only_needed_services_for_evaluation():
    machine = MachineConfig()
    manifest = eval_provenance(EvalConfig(name="cost", controller="null"), machine)
    assert set(manifest["environment"]) == {"simpler"}
    cfg = EvalConfig(name="test_depth", controller="planner")
    cfg.planner.task_source = "vlm"
    assert set(eval_provenance(cfg, machine)["environment"]) == {"simpler", "sam31", "vlm"}


def test_real_launch_path_and_resume_checks(tmp_path, monkeypatch) -> None:
    from contextlib import nullcontext

    cfg = EvalConfig(name="demo", controller="null", layouts=LayoutConfig.parse("iid22", episodes=2))
    machine = MachineConfig(runs_dir=str(tmp_path), simpler_python=__file__, simplerenv_path=str(tmp_path))
    monkeypatch.setattr(orchestrator, "ServerManager", lambda *_: nullcontext(None))
    calls = []

    def launch(cfg, machine, endpoints, run_dir, shards, jobs, logs):
        for shard in shards:
            for task, ep in shard:
                calls.append((task, ep))
                append_episode(run_dir, EpisodeRecord(f"{task}/e22/{ep}", task, ep, 22, True, "move", True, 1, 0.5))

    monkeypatch.setattr(orchestrator, "_launch_workers", launch)
    result = orchestrator.run_eval(replace(cfg, episode_range=(0, 1)), machine)
    metadata = read_manifest(result)
    assert metadata.provenance["source_sha256"] and len(calls) == 4
    with pytest.raises(FileExistsError):
        orchestrator.run_eval(cfg, machine)
    resume = replace(cfg, resume=True, workers=1)
    with pytest.raises(ValueError, match="noise"):
        orchestrator.run_eval(replace(resume, noise=NoiseConfig(depth="harsh")), machine, dry_run=True)
    with pytest.raises(ValueError, match="layouts"):
        orchestrator.run_eval(replace(resume, layouts=LayoutConfig.parse("iid23")), machine)
    assert orchestrator.run_eval(resume, machine) == result
    assert orchestrator.run_eval(resume, machine) == result
    assert len(calls) == len(set(calls)) == 8
    assert metadata == read_manifest(result)
    with pytest.raises(ValueError, match="off limits"):
        orchestrator.run_eval(cfg, replace(machine, off_limits_gpus=[0]), dry_run=True)
    monkeypatch.setattr(orchestrator, "_launch_workers", lambda *_: None)
    with pytest.raises(RuntimeError, match="missing after workers"):
        orchestrator.run_eval(replace(cfg, name="incomplete"), machine)


def test_orphan_and_stale_episodes(tmp_path) -> None:
    machine = MachineConfig(runs_dir=str(tmp_path))
    cfg = EvalConfig(name="stale", resume=True)
    task = cfg.resolved_tasks()[0]
    run_dir = machine.run_dir(cfg.name)
    rec = EpisodeRecord(f"{task}/e16/0", task, 0, 16, True, "place", False, 1, 0.01)
    append_episode(run_dir, rec)
    with pytest.raises(ValueError, match="without a manifest"):
        orchestrator.run_eval(cfg, machine, dry_run=True)
    write_manifest(run_dir, RunManifest(cfg.name, cfg.to_dict()))
    with pytest.raises(ValueError, match="Unexpected episode"):
        orchestrator.run_eval(cfg, machine, dry_run=True)
    with pytest.raises(ValueError, match="boolean success"):
        EpisodeRecord.from_dict({**rec.to_dict(), "success": "false"})


def test_matching_trials_requires_same_scene(tmp_path) -> None:
    a = EpisodeRecord("a/iid16/0", "a", 0, 16, True, "lift", True, 1, 0.01, layout_truth={"source_xy": [1, 2]})
    base = Run(tmp_path, None, [a])
    for altered in (replace(a, layout_seed=17), replace(a, layout_truth={"source_xy": [0, 2]})):
        with pytest.raises(ValueError, match="Layout"):
            compare_runs(Run(tmp_path, None, [altered]), base)
    changed = Run(tmp_path, None, [replace(a, instruction="push")])
    with pytest.raises(ValueError, match="Instruction"):
        matched_keys(base.by_key, changed.by_key, same_instruction=True)
    assert compare_runs(changed, base).n_episodes == 1
    partial = Run(tmp_path, None, [a, replace(a, episode_id=1)])
    with pytest.raises(ValueError, match="Unpaired"):
        compare_runs(partial, base)
    assert compare_runs(partial, base, allow_partial=True).n_episodes == 1


def test_input_digests_cover_both_detectors_and_vlm_shards(tmp_path) -> None:
    from vpvla.config import PolicyConfig
    from vpvla.services.sam31 import SAM31_REVISION, SAM31_SHA256

    qwen = tmp_path / "qwen"
    qwen.mkdir()
    (qwen / "model.safetensors").write_bytes(b"frozen weights")
    (qwen / "vocab.json").write_bytes(b"{}")
    ckpt = tmp_path / "p.pt"
    ckpt.write_bytes(b"model")
    cfg = EvalConfig(
        name="trial",
        controller="selector",
        policy=PolicyConfig(kind="vpvla", ckpt_path=str(ckpt), vlm_extra_args=[f"--model-path={qwen}"]),
    )
    machine = MachineConfig()
    first = eval_provenance(cfg, machine)
    for name in ("vp_sam", "planner_sam"):
        assert first["inputs"][name] == {"revision": SAM31_REVISION, "sha256": SAM31_SHA256}
    assert {"vlm/vocab.json", "vlm/model.safetensors"} <= first["inputs"].keys()
    (qwen / "README.md").write_text("ignored notes")
    check_identity(first, eval_provenance(cfg, machine))
    (qwen / "vocab.json").write_bytes(b'{"added":1}')
    with pytest.raises(ValueError, match="inputs changed"):
        check_identity(first, eval_provenance(cfg, machine))
    cfg.policy.sam_extra_args = ["--checkpoint", str(ckpt)]
    shared = eval_provenance(cfg, machine)["inputs"]
    assert shared["vp_sam"] == shared["planner_sam"] == shared["checkpoint"]


def test_mimic_inputs_include_video_decoder_and_stats(tmp_path) -> None:
    from vpvla.config import PolicyConfig
    from vpvla.services.mimic_video import ACTION_ITERATION, EXPERIMENT, VIDEO_MODEL

    for rel in (
        f"video_backbone/{VIDEO_MODEL}.pt",
        f"action_decoder/{EXPERIMENT}_{ACTION_ITERATION}.pt",
        "dataset_statistics/bridge.json",
    ):
        p = tmp_path / rel
        p.parent.mkdir()
        p.write_text("default")
    cfg = EvalConfig(name="m", controller="vla", policy=PolicyConfig(kind="mimic"))
    machine = MachineConfig(mimic_checkpoints=str(tmp_path))
    first = eval_provenance(cfg, machine)
    assert set(first["inputs"]) == {"stats", "video_model", "action_model"}
    override = tmp_path / "replacement.pt"
    override.write_text("new")
    cfg.policy.policy_extra_args = [f"--video-model={override}"]
    second = eval_provenance(cfg, machine)
    assert second["inputs"]["video_model"]["path"] == str(override.resolve())
    with pytest.raises(ValueError, match="inputs changed"):
        check_identity(first, second)


def test_default_sam_checkpoint_is_revision_and_content_pinned(monkeypatch, tmp_path) -> None:
    import hashlib

    import huggingface_hub

    from vpvla.services import sam31

    p = tmp_path / "sam.pt"
    p.write_bytes(b"test data")

    def download(*, repo_id, revision, filename):
        assert (repo_id, revision, filename) == (sam31.SAM31_HF_REPO, sam31.SAM31_REVISION, sam31.SAM31_CKPT_NAME)
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(sam31, "SAM31_SHA256", hashlib.sha256(p.read_bytes()).hexdigest())
    assert sam31.default_checkpoint() == str(p)
    p.write_bytes(b"different")
    with pytest.raises(ValueError, match="checkpoint does not match"):
        sam31.default_checkpoint()
