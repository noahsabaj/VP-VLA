"""Regression tests for cross-host drift, replay alignment, and safe resumption."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from vpvla.__main__ import _eval_config, build_parser
from vpvla.analysis import Run, compare_runs
from vpvla.config import REPO_ROOT, EvalConfig, LayoutConfig, MachineConfig, NoiseConfig
from vpvla.provenance import (
    check_identity,
    checkout,
    eval_provenance,
    open_run,
    provenance,
    require_clean,
    run_lock,
    source_digest,
)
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
    for flags, expected in ((["iid19"], ("iid", 19, 48)), (["iid19", "--episodes", "5"], ("iid", 19, 5))):
        layouts = _eval_config(build_parser().parse_args(["eval", "--config", str(path), "--layouts", *flags])).layouts
        assert (layouts.mode, layouts.seed, layouts.episodes) == expected


def test_eval_command_line_paths_start_at_the_current_folder(tmp_path, monkeypatch) -> None:
    def paths(folder: Path, *flags: str) -> tuple[str | None, str | None]:
        monkeypatch.chdir(folder)
        cfg = _eval_config(build_parser().parse_args(["eval", *flags]))
        return cfg.policy.ckpt_path, cfg.selector_path

    flags = ("--name", "x", "--ckpt", "a.pt", "--selector", "models/asm.json")
    here = Path(os.path.realpath(tmp_path))
    assert paths(tmp_path, *flags) == (str(here / "a.pt"), str(here / "models/asm.json"))
    # Inside the checkout the manifest does not depend on where the checkout is.
    assert paths(REPO_ROOT, *flags) == ("a.pt", "models/asm.json")
    assert paths(REPO_ROOT / "docs", *flags) == ("docs/a.pt", "docs/models/asm.json")
    assert paths(tmp_path, "--name", "x", "--ckpt", str(REPO_ROOT / "a.pt")) == ("a.pt", None)

    saved = tmp_path / "run.json"
    saved.write_text(json.dumps(EvalConfig(name="x", selector_path="models/asm.json").to_dict()))
    assert paths(tmp_path, "--config", str(saved)) == (None, "models/asm.json")


@pytest.mark.parametrize(
    ("args", "forwarded"),
    [
        (["--check"], ["--check"]),
        (["--", "--check"], ["--check"]),
        (["ls", "-l", "--check"], ["ls", "-l", "--check"]),
        (["--", "ls", "--check"], ["ls", "--check"]),
    ],
)
def test_gpu_guard_command_line(monkeypatch, args, forwarded) -> None:
    from vpvla import __main__
    from vpvla.runner import gpu_guard

    calls = []
    monkeypatch.setattr(gpu_guard, "main", lambda argv: calls.append(argv[1:] if argv[0] == "--" else argv))
    __main__.main(["gpu-guard", *args])
    assert calls == [forwarded]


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


def test_only_identified_unmodified_checkouts_are_clean(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    unknown = checkout(tmp_path)
    assert unknown == {"commit": "unknown", "dirty": None}
    clean = {"commit": "abc", "dirty": False, "simulator": {"commit": "def", "dirty": False}}
    require_clean(clean)
    require_clean(clean, "abc", "run")
    for bad in (
        {**clean, "dirty": None},
        {**clean, "dirty": True},
        {**clean, "commit": "unknown"},
        {**clean, "simulator": unknown},
        {**clean, "simulator": {"commit": "def", "dirty": True}},
        {**clean, "simulator": {"commit": "unknown", "dirty": False}},
        {k: v for k, v in clean.items() if k != "simulator"},
        {**unknown, "simulator": unknown},
        {},
    ):
        with pytest.raises(ValueError, match="source revision in demo"):
            require_clean(bad, bad.get("commit"), "demo")
    with pytest.raises(ValueError, match="source revision"):
        require_clean(clean, "other")


@pytest.mark.parametrize("dirty", [None, True])
def test_legacy_resume_needs_a_checkout_known_to_be_clean(tmp_path, monkeypatch, dirty) -> None:
    from contextlib import nullcontext

    cfg = EvalConfig(name="legacy", controller="null", layouts=LayoutConfig.parse("iid22", episodes=1), resume=True)
    machine = MachineConfig(runs_dir=str(tmp_path), simpler_python=__file__, simplerenv_path=str(tmp_path))
    write_manifest(tmp_path / "legacy", RunManifest("legacy", cfg.to_dict(), git_commit="abc"))
    monkeypatch.setattr(orchestrator, "eval_provenance", lambda *_: {"commit": "abc", "dirty": dirty})
    monkeypatch.setattr(orchestrator, "model_servers", lambda *_: nullcontext(None))
    monkeypatch.setattr(orchestrator, "_launch_workers", lambda *_: None)
    with pytest.raises(ValueError, match="Legacy manifest"):
        orchestrator.run_eval(cfg, machine)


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


def test_depth_and_vlm_weights_are_inputs_even_without_local_files(tmp_path) -> None:
    from vpvla.config import DEFAULT_DEPTH_MODEL

    machine = MachineConfig()
    cfg = EvalConfig(name="depth", controller="planner")
    assert set(eval_provenance(cfg, machine)["inputs"]) == {"planner_sam"}
    cfg.planner.task_source = "vlm"
    cfg.planner.depth_completion = "monocular"
    inputs = eval_provenance(cfg, machine)["inputs"]
    assert inputs["depth"] == {"model_id": DEFAULT_DEPTH_MODEL, "sha256": None}
    (tmp_path / "model.safetensors").write_bytes(b"depth weights")
    cfg.planner.depth_model = str(tmp_path)
    local = eval_provenance(cfg, machine)["inputs"]
    assert local["depth/model.safetensors"]["sha256"] and "depth" not in local
    cfg = EvalConfig(name="hub", controller="vla")
    cfg.policy.ckpt_path = str(tmp_path / "model.safetensors")
    cfg.policy.vlm_extra_args = ["--model-path", "Qwen/other"]
    assert eval_provenance(cfg, machine)["inputs"]["vlm"] == {"model_id": "Qwen/other", "sha256": None}


def test_relative_inputs_start_at_the_repository(tmp_path, monkeypatch) -> None:
    from vpvla.runner import validate_machine_for_config

    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    (repo / "sim").mkdir(parents=True)
    elsewhere.mkdir()
    (repo / "sim/python").write_text("")
    (elsewhere / "asm.json").write_text("caller")
    (elsewhere / "p.pt").write_text("caller")
    for module in ("vpvla.config", "vpvla.provenance", "vpvla.runner.orchestrator"):
        monkeypatch.setattr(f"{module}.REPO_ROOT", repo)
    monkeypatch.setattr("vpvla.provenance.source_digest", lambda *_: "source")
    monkeypatch.chdir(elsewhere)
    python = "sim/python"
    machine = MachineConfig(
        simpler_python=python, starvla_python=python, sam31_python=python, vlm_python=python, simplerenv_path="sim"
    )
    monkeypatch.setattr("vpvla.environment.inventory", lambda *_: {})
    cfg = EvalConfig(name="s", controller="selector", selector_path="asm.json")
    cfg.policy.ckpt_path = "p.pt"
    with pytest.raises(FileNotFoundError, match=f"checkpoint not found: {repo / 'p.pt'}"):
        validate_machine_for_config(cfg, machine)
    (repo / "p.pt").write_text("repo")
    with pytest.raises(FileNotFoundError, match="vlm model directory not found"):
        validate_machine_for_config(cfg, machine)
    cfg.policy.vlm_extra_args = ["--model-path=Qwen/hub-id"]
    with pytest.raises(FileNotFoundError, match="Selector"):
        validate_machine_for_config(cfg, machine)
    (repo / "asm.json").write_text("repo")
    validate_machine_for_config(cfg, machine)
    recorded = eval_provenance(cfg, machine)
    inputs = recorded["inputs"]
    assert "simulator" in recorded
    assert inputs["selector"]["path"] == str((repo / "asm.json").resolve())
    assert inputs["checkpoint"]["path"] == str((repo / "p.pt").resolve())


def test_an_edit_of_either_package_is_another_source(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("vpvla.provenance.REPO_ROOT", tmp_path)
    monkeypatch.setattr("vpvla.environment.inventory", lambda *_: {})
    found = []
    for edited in ("vpvla/a.py", "starVLA/b.py", "vpvla/a.py"):
        (tmp_path / edited).parent.mkdir(exist_ok=True)
        with (tmp_path / edited).open("a") as code:
            code.write("x = 1\n")
        found.append(provenance(MachineConfig()))
    assert len({info["source_sha256"] for info in found}) == 3
    assert {(info["commit"], info["dirty"]) for info in found} == {("unknown", None)}  # not a git checkout


def test_open_run_refuses_a_different_run(tmp_path) -> None:
    config, meta = {"seed": 1, "gpu": 0}, {"source_sha256": "a", "inputs": {}}
    root = tmp_path / "study"
    root.mkdir()
    open_run(root, "study", config, meta)
    manifest = (root / "run.json").read_bytes()
    open_run(root, "study", {**config, "gpu": 1}, meta, ignore={"gpu"})
    with pytest.raises(ValueError, match="fields gpu"):
        open_run(root, "study", {**config, "gpu": 1}, meta)
    with pytest.raises(ValueError, match="holds run 'study'"):
        open_run(root, "renamed", config, meta)
    with pytest.raises(ValueError, match="source_sha256 changed"):
        open_run(root, "study", config, {**meta, "source_sha256": "b"})
    assert (root / "run.json").read_bytes() == manifest
    with pytest.raises(FileExistsError, match="Unversioned"):
        open_run(tmp_path, "study", config, meta)


def test_real_launch_path_and_resume_checks(tmp_path, monkeypatch) -> None:
    from contextlib import nullcontext

    cfg = EvalConfig(name="demo", controller="null", layouts=LayoutConfig.parse("iid22", episodes=2))
    machine = MachineConfig(runs_dir=str(tmp_path), simpler_python=__file__, simplerenv_path=str(tmp_path))
    monkeypatch.setattr(orchestrator, "model_servers", lambda *_: nullcontext(None))
    calls = []

    def launch(cfg, machine, endpoints, run_dir, shards, logs):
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
    with monkeypatch.context() as patch:
        patch.setattr("vpvla.provenance.source_digest", lambda *_: "edited")
        with pytest.raises(ValueError, match="Cannot resume: source_sha256 changed"):
            orchestrator.run_eval(resume, machine)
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
    assert compare_runs(changed, base, exploratory=True).n_episodes == 1
    partial = Run(tmp_path, None, [a, replace(a, episode_id=1)])
    with pytest.raises(ValueError, match="Unpaired"):
        compare_runs(partial, base)
    assert compare_runs(partial, base, allow_partial=True, exploratory=True).n_episodes == 1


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
