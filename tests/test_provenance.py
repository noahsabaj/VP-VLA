"""Tests for cross-host drift, the identity of a run, and safe resumption."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from helpers import (
    SPOON_TASK,
    make_host,
    make_manifest,
    make_spec,
    make_trial,
    policy_config,
    write_checkpoint,
    write_run,
)

from vpvla import resolve
from vpvla.analysis.compare import Run, compare_runs
from vpvla.codec import SpecError, differences, dump, load
from vpvla.environment import difference, inventory
from vpvla.machine import Machine
from vpvla.policy_io import CONFIG_FILE, STATISTICS_FILE
from vpvla.provenance import changed_files, file_digest, read_source, run_lock
from vpvla.resolve import find_inputs, read_inputs
from vpvla.runner import orchestrator
from vpvla.schema import EpisodeRecord, append_episode, matched_keys, read_manifest
from vpvla.services.mimic_video import ACTION_ITERATION, EXPERIMENT, VIDEO_MODEL
from vpvla.spec import (
    EpisodeSelector,
    Idle,
    IidLayouts,
    Manifest,
    MeasureEnergy,
    MimicVideo,
    MimicWeights,
    MoveSelector,
    Parallel,
    Planner,
    Source,
    VpVla,
)

RULE, VLM = Planner(plan="rule"), Planner(plan="vlm")


@pytest.fixture
def host(tmp_path, monkeypatch) -> Machine:
    return make_host(tmp_path, monkeypatch)


def test_every_run_stays_below_the_output_root(tmp_path) -> None:
    root, other = tmp_path / "personal", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (root / "outside").symlink_to(other, target_is_directory=True)
    machine = Machine(runs_dir=root, output_root=root)
    for name in (".", "../other/test", str(other / "absolute"), "outside/through-link"):
        with pytest.raises(ValueError, match="below"):
            orchestrator.run_eval(make_spec(name=name), machine)
    assert not list(other.iterdir())
    assert orchestrator.run_eval(make_spec(name="study/run"), machine, dry_run=True) == root / "study/run"
    assert not (root / "study").exists()


# ---- Source -----------------------------------------------------------------


def test_a_source_is_the_bytes_of_its_packages(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    found = []
    for edited in ("vpvla/a.py", "starVLA/b.py", "vpvla/a.py"):
        (tmp_path / edited).parent.mkdir(exist_ok=True)
        with (tmp_path / edited).open("a") as code:
            code.write("x = 1\n")
        (tmp_path / "vpvla" / "a.pyc").write_text(edited)
        (tmp_path / "vpvla" / "notes.md").write_text(edited)
        found.append(read_source(tmp_path, ["vpvla", "starVLA"]))
        assert read_source(tmp_path, ["vpvla", "starVLA"]) == found[-1]
    assert len({source.sha256 for source in found}) == 3
    assert {(source.commit, source.dirty) for source in found} == {("unknown", None)}  # not a git checkout


def git(folder: Path, *command: str) -> str:
    settings = ("user.name=Tester", "user.email=test@example.invalid", "commit.gpgSign=false")
    options = [word for setting in (*settings, "protocol.file.allow=always") for word in ("-c", setting)]
    return subprocess.check_output(["git", *options, *command], cwd=folder, text=True)


def commit(folder: Path, *files: str) -> Path:
    """A new checkout with these files."""
    for name in files:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).touch()
    git(folder, "init", "--quiet")
    git(folder, "add", ".")
    git(folder, "commit", "--quiet", "-m", "v1")
    return folder


def test_a_checkout_is_modified_by_a_tracked_file_or_a_new_one_in_its_packages(tmp_path) -> None:
    """The second package is in a submodule, as in SimplerEnv."""
    inner = commit(tmp_path / "inner", "sim/b.py", "notes.md")
    root = commit(tmp_path / "root", "pkg/a.py", "README.md", "configs/a.json")
    (root / ".gitignore").write_text("*.log\n__pycache__/\n")
    git(root, "submodule", "--quiet", "add", str(inner), "sub")
    git(root, "add", ".")
    git(root, "commit", "--quiet", "-m", "v2")

    def read() -> Source:
        return read_source(root, ["pkg", "sub/sim"])

    clean = read()
    assert clean.clean and clean.commit == git(root, "rev-parse", "HEAD").strip()
    for name in ("configs/my_run.json", "models/asm.json", "machine.json", "sub/new.txt", "pkg/a.log"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("{}")
        assert read() == clean, name
    for name, shown in (("pkg/new.txt", "pkg/new.txt"), ("pkg/deep/new.py", "pkg/deep/new.py"), ("sub/sim/n", "sim/n")):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).touch()
        assert changed_files(root, ["pkg", "sub/sim"]) == [shown] and read().dirty is True
        (root / name).unlink()
    for name in ("README.md", "configs/a.json", "pkg/a.py", "sub/notes.md", "sub/sim/b.py"):
        (root / name).write_text("edited")
        assert read().dirty is True and not read().clean, name
        (root / name).write_text("")
    assert read() == clean
    assert not replace(clean, dirty=None).clean and not replace(clean, commit="unknown").clean


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_new_run_from_a_modified_checkout_starts_with_a_warning(dry_run, host, tmp_path, monkeypatch, capsys) -> None:
    code = commit(tmp_path / "code", "vpvla/a.py", "starVLA/b.py", "README.md")
    simulator = commit(tmp_path / "simpler", *(f"{package}/c.py" for package in resolve.SIMULATOR))
    host = replace(host, simplerenv_path=simulator)
    monkeypatch.setattr(orchestrator, "REPO_ROOT", code)
    monkeypatch.setattr(resolve, "REPO_ROOT", code)
    monkeypatch.setattr(orchestrator, "_run_attempt", lambda run, *_: started.append(run))
    started: list[Manifest] = []
    spec = make_spec(Idle(), name="demo")

    def warning(**options: Any) -> str:
        if dry_run:
            orchestrator.run_eval(spec, host, dry_run=True, **options)
        else:
            with pytest.raises(RuntimeError, match="requested episodes missing"):  # no worker ran
                orchestrator.run_eval(spec, host, **options)
        return capsys.readouterr().err

    (code / "my_run.json").touch()
    assert warning() == ""
    start = "Warning: `vpvla compare` will need --exploratory for this run, because "
    (code / "README.md").write_text("edited")
    assert warning() == f"{start}{code} has uncommitted changes in README.md\n"
    for name in ("vpvla/n1.py", "vpvla/n2.py", "vpvla/n3.py"):
        (code / name).touch()
    (simulator / "simpler_env/c.py").write_text("edited")
    both = f"{code} has uncommitted changes in README.md, vpvla/n1.py, vpvla/n2.py and 1 more; "
    both += f"{simulator} has uncommitted changes in simpler_env/c.py\n"
    assert warning() == start + both
    # A comparison reads the run.json of the first launch.
    write_run(host.runs_dir / "demo", make_manifest(spec), [])
    if dry_run:
        assert warning(resume=True) == ""
    else:
        monkeypatch.setattr(orchestrator, "_check_same_run", lambda *_: None)
        assert warning(resume=True) == ""
        assert [run.code.dirty for run in started] == [False, True, True, True]
        assert [run.simulator_code.dirty for run in started] == [False, False, True, True]
    (simulator / ".git").rename(simulator / "git")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    spec = replace(spec, name="unknown")
    assert warning().endswith(f"; git cannot tell the state of {simulator}\n")


def test_run_lock_is_exclusive_and_recovers(tmp_path) -> None:
    with run_lock(tmp_path), pytest.raises(RuntimeError, match="Another process"), run_lock(tmp_path):
        pytest.fail("second writer acquired lock")
    with run_lock(tmp_path):
        assert tmp_path.is_dir()


def test_machine_versions_are_role_specific_and_keep_private_settings_out(monkeypatch) -> None:
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://private.example.invalid/index")
    python = Path(sys.executable)
    machine = Machine(simpler_python=python, starvla_python=python, conda_envs_root=Path("/none"))
    found = inventory(machine, ("simpler", "starvla"))
    assert found["simpler"]["numpy"] == found["starvla"]["numpy"]
    assert found["simpler"]["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}.")
    assert "private" not in json.dumps(found) and sys.executable not in json.dumps(found)
    assert inventory(machine, ("sam31",)) == {"sam31": {}}
    with pytest.raises(ValueError, match="role"):
        inventory(machine, ("unknown",))
    changed = {"simpler": found["simpler"], "starvla": {**found["starvla"], "torch": "other"}}
    assert len(list(difference(found, changed))) == 1


# ---- Model files ------------------------------------------------------------


def test_a_manifest_names_every_model_file_with_its_revision_and_bytes(host, tmp_path) -> None:
    ckpt = write_checkpoint(tmp_path / "run")
    (tmp_path / "vlm/model.safetensors").write_bytes(b"frozen weights")
    (tmp_path / "vlm/README.md").write_text("ignored notes")
    (tmp_path / "run/Qwen3-VL-base/model.safetensors").write_bytes(b"replaced by the checkpoint")
    (tmp_path / "asm.json").write_text("{}")
    planner = Planner(plan="vlm", completion="monocular", missing_depth="paired_gaps")
    selector = EpisodeSelector(planner=planner, policy=VpVla(ckpt=ckpt), model=tmp_path / "asm.json")
    run = resolve.make_manifest(make_spec(selector), host, gpu=3)
    hub, revision = tmp_path / "hf/hub", resolve.SAM_REVISION
    places = {
        "policy": (ckpt, None),
        "policy_config": (tmp_path / "run" / CONFIG_FILE, None),
        "policy_stats": (tmp_path / "run" / STATISTICS_FILE, None),
        "policy_base": (tmp_path / "run/Qwen3-VL-base", None),
        "sam": (hub / f"models--facebook--sam3.1/snapshots/{revision}/sam3.1_multiplex.pt", revision),
        "vlm": (tmp_path / "vlm", None),
        # What refs/main names, and not the older snapshot
        "depth": (hub / "models--depth-anything--Depth-Anything-V2-Small-hf/snapshots/2222", "2222"),
        "depth_bank": (tmp_path / "bank.npz", None),
        "selector": (tmp_path / "asm.json", None),
    }
    assert {role: (entry.path, entry.revision) for role, entry in run.inputs.items()} == places
    files = {role: sorted(entry.sha256) for role, entry in run.inputs.items()}
    assert files["vlm"] == ["config.json", "model.safetensors"] and files["policy_base"] == ["config.json"]
    for role, (path, _) in places.items():
        for name, digest in run.inputs[role].sha256.items():
            assert digest == file_digest(path / name if path.is_dir() else path)
    assert (run.gpu, run.simulator, run.store) == (3, tmp_path / "simulator", tmp_path / "store")
    assert set(run.environment) == {"simpler", "starvla", "sam31", "vlm"}
    (tmp_path / "run.json").write_text(dump(Manifest, run))
    assert load(Manifest, tmp_path / "run.json") == run


def test_a_run_records_only_what_it_uses(host) -> None:
    found = {
        name: set(read_inputs(make_spec(controller), host))
        for name, controller in {"idle": Idle(), "rule": RULE, "vlm": VLM, "mimic": MimicVideo()}.items()
    }
    mimic = {"policy", "policy_stats", "policy_video"}
    assert found == {"idle": set(), "rule": {"sam"}, "vlm": {"sam", "vlm"}, "mimic": mimic}
    assert set(resolve.make_manifest(make_spec(Idle()), host, 0).environment) == {"simpler"}


def test_mimic_video_loads_the_released_or_its_own_decoder(host, tmp_path) -> None:
    released = tmp_path / "mimic"
    video = released / f"video_backbone/{VIDEO_MODEL}.pt"
    decoder, stats = f"action_decoder/{EXPERIMENT}_{ACTION_ITERATION}.pt", "dataset_statistics/bridge.json"
    own = MimicWeights(experiment="e", action_model=tmp_path / "bank.npz", stats=tmp_path / "vlm/config.json")
    for controller, *files in (
        (MimicVideo(), released / decoder, released / stats),
        (MimicVideo(weights=own), own.action_model, own.stats),
    ):
        found = {role: path for role, (path, _) in find_inputs(make_spec(controller), host).items()}
        assert found == dict(zip(("policy", "policy_stats", "policy_video"), (*files, video), strict=True))
    video.unlink()
    with pytest.raises(SpecError, match=rf"do not exist: policy_video \({re.escape(str(video))}\)$"):
        find_inputs(make_spec(MimicVideo()), host)
    with pytest.raises(SpecError, match="needs mimic_checkpoints in the machine file, or MIMIC_CHECKPOINTS"):
        find_inputs(make_spec(MimicVideo()), replace(host, mimic_checkpoints=None))


def test_a_missing_model_is_named_with_the_command_that_fetches_it(host, tmp_path, monkeypatch) -> None:
    hub, monocular = tmp_path / "hf/hub", make_spec(Planner(plan="rule", completion="monocular"))
    depth = hub / "models--depth-anything--Depth-Anything-V2-Small-hf"

    def refused(spec: Any, message: str) -> None:
        with pytest.raises(SpecError, match=re.escape(message)):
            find_inputs(spec, host)

    fetch = "Fetch it with: hf download depth-anything/Depth-Anything-V2-Small-hf --revision"
    (depth / "snapshots/2222/config.json").unlink()
    (depth / "snapshots/2222").rmdir()
    refused(monocular, f"at revision 2222 is not in {hub}. {fetch} 2222 --cache-dir {hub}")
    (depth / "refs/main").unlink()
    refused(monocular, f"at revision main is not in {hub}. {fetch} main --cache-dir {hub}")
    pinned = resolve.SAM_REVISION
    (hub / f"models--facebook--sam3.1/snapshots/{pinned}/{resolve.SAM_FILE}").unlink()
    fetch = f"Fetch it with: hf download facebook/sam3.1 --revision {pinned} --cache-dir {hub}"
    refused(make_spec(RULE), f"facebook/sam3.1 at revision {pinned} is not in {hub}. {fetch}")
    monkeypatch.undo()
    if not (folder := resolve.REPO_ROOT / resolve.VLM_MODEL).exists():
        host = replace(host, sam31_checkpoint=tmp_path / "bank.npz")
        fetch = f"hf download Qwen/Qwen3-VL-4B-Instruct --local-dir {folder}"
        refused(make_spec(VLM), f"{folder} does not exist. Fetch it with: {fetch}")


def test_the_pinned_detector_has_the_pinned_bytes(host, tmp_path) -> None:
    sam = tmp_path / f"hf/hub/models--facebook--sam3.1/snapshots/{resolve.SAM_REVISION}/{resolve.SAM_FILE}"
    assert read_inputs(make_spec(RULE), host)["sam"].revision == resolve.SAM_REVISION
    sam.write_bytes(b"different")
    with pytest.raises(SpecError, match=f"is not the file of revision {resolve.SAM_REVISION}"):
        read_inputs(make_spec(RULE), host)
    own = read_inputs(make_spec(RULE), replace(host, sam31_checkpoint=sam))["sam"]  # a detector that the machine names
    assert (own.path, own.revision) == (sam, None)


@pytest.mark.parametrize("wrong", ["feed_both_images", CONFIG_FILE, STATISTICS_FILE, "checkpoint", "base", "stride"])
def test_a_checkpoint_that_cannot_be_served_never_starts(wrong, host, tmp_path, monkeypatch) -> None:
    ckpt, run = write_checkpoint(tmp_path / "run"), tmp_path / "run"
    policy, message = VpVla(ckpt=ckpt, action_stride=17 if wrong == "stride" else 1), str(run / wrong)
    if wrong == "feed_both_images":
        (run / CONFIG_FILE).write_text(json.dumps(policy_config({"datasets.vla_data.feed_both_images": False})))
        message = f"{run / CONFIG_FILE}: config.yaml must set datasets.vla_data.feed_both_images to True, not False"
    elif wrong == "checkpoint":
        ckpt.unlink()
        message = f"VP-VLA needs files that do not exist: {ckpt}"
    elif wrong == "base":
        (run / "Qwen3-VL-base/config.json").unlink()
        (run / "Qwen3-VL-base").rmdir()
        message = f"{run / CONFIG_FILE}: The model folder {run / 'Qwen3-VL-base'} does not exist"
    elif wrong == "stride":
        message = "action_stride is 17, but the policy predicts 16 actions"
    else:
        (run / wrong).unlink()
    monkeypatch.setattr(orchestrator, "start_servers", lambda *_: pytest.fail("started a server"))
    with pytest.raises(SpecError, match=re.escape(message)):
        orchestrator.run_eval(make_spec(policy, name="other"), host)
    assert not (tmp_path / "runs/other/run.json").exists()


def test_a_missing_interpreter_simulator_or_depth_bank_is_named(host, tmp_path) -> None:
    for change, message in (
        ({"sam31_python": tmp_path / "none"}, f"Interpreters that do not exist: sam31_python ({tmp_path / 'none'})"),
        ({"simplerenv_path": tmp_path / "none"}, f"simplerenv_path does not exist: {tmp_path / 'none'}"),
        ({"depth_bank": None}, "missing_depth='paired_gaps' needs depth_bank in the machine file, or VPVLA_DEPTH_BANK"),
        ({"depth_bank": tmp_path / "none"}, f"depth_bank ({tmp_path / 'none'})"),
    ):
        with pytest.raises(SpecError, match=re.escape(message)):
            resolve.make_manifest(make_spec(replace(RULE, missing_depth="paired_gaps")), replace(host, **change), 0)


def test_a_calibrated_selector_needs_independent_controllers(host, tmp_path) -> None:
    model = tmp_path / "asm.json"
    model.write_text(json.dumps({"rule": "calibrated-two-model", "calibration": {}}))
    parts = {"planner": VLM, "policy": VpVla(ckpt=write_checkpoint(tmp_path / "run")), "model": model}
    assert "selector" in read_inputs(make_spec(EpisodeSelector(**parts)), host)
    for controller in (EpisodeSelector(**parts, share_first_look=True), MoveSelector(**parts)):
        with pytest.raises(SpecError, match="calibrated selector needs independent controllers"):
            read_inputs(make_spec(controller), host)


# ---- The same run -----------------------------------------------------------


OTHER = {bool: lambda value: not value, int: lambda value: value + 1, float: lambda value: value + 1}
OTHER |= {str: lambda value: value + "_x", tuple: lambda value: value[::-1], type(None): lambda _: 7}


def _changes(part: Any) -> Iterator[tuple[str, Any]]:
    """Every setting of a spec except the paths, and the spec with only that one changed."""
    for f in fields(part):
        value = getattr(part, f.name)
        if is_dataclass(value):
            yield from ((f"{f.name}.{path}", replace(part, **{f.name: new})) for path, new in _changes(value))
        elif type(value) in OTHER:
            yield f.name, replace(part, **{f.name: OTHER[type(value)](value)})


def test_a_resume_refuses_every_changed_setting_and_names_it(tmp_path) -> None:
    policy = VpVla(ckpt=Path("/a.pt"), aggregation="direct")
    weights = MimicWeights(experiment="e", action_model=Path("/a.pt"), stats=Path("/s.json"))
    checked = set()
    for controller in (
        EpisodeSelector(planner=VLM, policy=policy, model=Path("/asm.json")),
        MoveSelector(planner=VLM, policy=policy, model=Path("/asm.json")),
        MimicVideo(weights=weights),
    ):
        spec = make_spec(controller, tasks=(SPOON_TASK, "PutCarrotOnPlateInScene-v0"))
        folder = write_run(tmp_path / type(controller).__name__, make_manifest(spec), [])
        assert orchestrator.recorded_run(spec, folder, resume=True)
        for path, other in _changes(spec):
            if path == "execution.workers":  # they do not change the trials
                assert orchestrator.recorded_run(other, folder, resume=True)
                continue
            with pytest.raises(SpecError, match=rf"^Cannot resume with changes: {re.escape(path)} \S.* -> "):
                orchestrator.recorded_run(other, folder, resume=True)
            checked.add(path)
    assert {"layouts.seed", "tasks", "controller.planner.completion", "controller.weights.experiment"} <= checked
    measured = write_run(tmp_path / "e", make_manifest(make_spec(execution=MeasureEnergy())), [])
    with pytest.raises(SpecError, match=r"execution\.kind MeasureEnergy -> Parallel"):
        orchestrator.recorded_run(make_spec(), measured, resume=True)
    planned = write_run(tmp_path / "p", make_manifest(make_spec()), [])
    with pytest.raises(SpecError, match=r"controller\.kind Planner -> VpVla"):
        orchestrator.recorded_run(make_spec(policy), planned, resume=True)


def test_the_identity_of_a_run_is_its_settings_code_inputs_and_packages() -> None:
    policy = VpVla(ckpt=Path("/a.pt"))
    old = make_manifest(make_spec(policy), {"policy": "1", "vlm": "2"}, environment={"vlm": {"torch": "2.6"}})

    def changed(new: Manifest) -> list[str]:
        return differences(old.identity(), new.identity())

    moved = replace(old, inputs={role: replace(entry, path=Path("/moved", role)) for role, entry in old.inputs.items()})
    for same in (
        moved,
        replace(moved, spec=replace(old.spec, controller=VpVla(ckpt=Path("/moved/policy")))),
        replace(old, created="later", gpu=3, store=Path("/s"), simulator=Path("/t")),
        replace(old, code=replace(old.code, commit="docs only", dirty=True)),
        replace(old, spec=replace(old.spec, execution=Parallel(workers=1))),
    ):
        assert changed(same) == []
    assert changed(replace(old, code=Source(commit="c" * 40, dirty=False, sha256="n"))) == ["code.sha256 c -> n"]
    # The digest of the simulator leaves its assets out, so its commit and its state count too.
    for name, value in (("sha256", "n"), ("commit", "n" * 40), ("dirty", True)):
        simulator = replace(old.simulator_code, **{name: value})
        was = getattr(old.simulator_code, name)
        assert changed(replace(old, simulator_code=simulator)) == [f"simulator_code.{name} {was} -> {value}"]
    assert changed(replace(old, environment={"vlm": {"torch": "2.7"}})) == ["environment.vlm.torch 2.6 -> 2.7"]
    for role, digest in (("policy", "1"), ("vlm", "2")):
        inputs = {**old.inputs, role: replace(old.inputs[role], sha256={role: "n"})}
        assert changed(replace(old, inputs=inputs)) == [f"inputs.{role}.sha256.{role} {digest} -> n"]
    measured = replace(old, spec=replace(old.spec, execution=MeasureEnergy()))
    assert differences(measured.identity(), replace(measured, gpu=3).identity()) == ["gpu 0 -> 3"]


def test_real_launch_path_and_resume_checks(host, tmp_path, monkeypatch) -> None:
    tasks = resolve.suite_tasks("simpler")
    spec = make_spec(Idle(), name="demo", tasks=tasks, layouts=IidLayouts(seed=22, episodes=2))
    monkeypatch.setattr(orchestrator, "start_servers", lambda *_: (tmp_path, []))
    monkeypatch.setattr(orchestrator, "WORKER_STAGGER_SECONDS", 0)
    calls = []

    def work(self, name, command, log, env, pass_fds):
        for task, i in json.loads(Path(command[command.index("--items") + 1]).read_text()):
            calls.append((task, i))
            append_episode(command[command.index("--out") + 1], make_trial(task, i, 22))

    monkeypatch.setattr(orchestrator.Processes, "start", work)
    monkeypatch.setattr(orchestrator.Processes, "wait", lambda self, names, needs: None)
    result = orchestrator.run_eval(spec, host, episode_range=(0, 1))
    recorded = read_manifest(result)
    assert recorded.spec == spec and len(calls) == 4
    with pytest.raises(SpecError, match=r"already exists\. Pass --resume to continue it, or choose a new name"):
        orchestrator.run_eval(spec, host)
    other = replace(spec, layouts=IidLayouts(seed=23, episodes=2))
    for dry_run in (True, False):
        with monkeypatch.context() as patch, pytest.raises(SpecError, match=r"layouts\.seed 22 -> 23\. Undo them"):
            patch.setattr(orchestrator, "make_manifest", lambda *_: pytest.fail("read the model files first"))
            orchestrator.run_eval(other, host, resume=True, dry_run=dry_run)
    fewer = replace(spec, execution=Parallel(workers=1))
    with monkeypatch.context() as patch, pytest.raises(SpecError, match=r"Cannot resume with changes: code\.sha256"):
        patch.setattr(resolve, "read_source", lambda *_: Source(commit="c", dirty=False, sha256="edited"))
        orchestrator.run_eval(fewer, host, resume=True)
    assert orchestrator.run_eval(fewer, host, resume=True) == result
    assert orchestrator.run_eval(fewer, host, resume=True) == result
    assert len(calls) == len(set(calls)) == 8
    assert recorded == read_manifest(result)
    with pytest.raises(SpecError, match="off limits"):
        orchestrator.run_eval(spec, replace(host, off_limits_gpus=(0,)), dry_run=True)
    monkeypatch.setattr(orchestrator.Processes, "start", lambda *_, **_kw: None)
    with pytest.raises(RuntimeError, match="missing after workers"):
        orchestrator.run_eval(replace(spec, name="incomplete"), host)


def test_a_resume_reads_the_model_files_again(host, tmp_path, monkeypatch) -> None:
    spec = make_spec(VpVla(ckpt=write_checkpoint(tmp_path / "run")), name="demo")
    monkeypatch.setattr(orchestrator, "_run_attempt", lambda *_: pytest.fail("resumed"))
    write_run(tmp_path / "runs/demo", resolve.make_manifest(spec, host, 0), [])
    for path, name in (
        ("run/checkpoints/steps_1_pytorch_model.pt", "policy.sha256.steps_1_pytorch_model.pt"),
        ("run/dataset_statistics.json", "policy_stats.sha256.dataset_statistics.json"),
        ("run/Qwen3-VL-base/config.json", "policy_base.sha256.config.json"),
        ("vlm/config.json", "vlm.sha256.config.json"),
    ):
        old = (tmp_path / path).read_bytes()
        (tmp_path / path).write_bytes(b"{ }")
        with pytest.raises(SpecError, match=rf"^Cannot resume with changes: inputs\.{re.escape(name)} \S+ -> "):
            orchestrator.run_eval(spec, host, resume=True)
        (tmp_path / path).write_bytes(old)


def test_orphan_stale_and_older_episodes_are_not_resumed(tmp_path) -> None:
    machine, spec = Machine(runs_dir=tmp_path), make_spec(name="stale")
    folder = write_run(tmp_path / "stale", None, [make_trial(SPOON_TASK, 0, 17)])
    for text in ("", json.dumps({"run_name": "stale", "config": {}, "schema_version": 3})):
        if text:
            (folder / "run.json").write_text(text)
        with pytest.raises(SpecError, match=r"has no run\.json that this version reads"):
            orchestrator.run_eval(spec, machine, resume=True, dry_run=True)
    (folder / "run.json").write_text(dump(Manifest, make_manifest(spec)))
    with pytest.raises(SpecError, match="Unexpected episode or layout"):
        orchestrator.run_eval(spec, machine, resume=True, dry_run=True)
    with pytest.raises(ValueError, match="boolean success"):
        EpisodeRecord.from_dict({**make_trial(SPOON_TASK, 0, 17).to_dict(), "success": "false"})


def test_matching_trials_requires_same_scene(tmp_path) -> None:
    truth = {"source_xy": [1, 2], "target_xy": [3, 4], "source_yaw": 0.5, "objects_xy": [[1, 2], [3, 4], [5, 6]]}
    a = EpisodeRecord("a/iid16/0", "a", 0, 16, True, "lift", True, 1, 0.01, layout_truth=truth)
    base = Run(tmp_path, None, [a])
    moved = {"source_xy": [0, 2], "target_xy": [3, 5], "source_yaw": 0.6, "objects_xy": [[1, 2], [3, 4], [5, 7]]}
    assert moved.keys() == truth.keys()
    for name, value in moved.items():
        with pytest.raises(ValueError, match=f"Layout geometry mismatch for .* at {name}$"):
            compare_runs(Run(tmp_path, None, [replace(a, layout_truth={**truth, name: value})]), base)
    for altered in (replace(a, layout_seed=17), replace(a, layout_per_episode=False)):
        with pytest.raises(ValueError, match="Layout seed or mode mismatch"):
            compare_runs(Run(tmp_path, None, [altered]), base)
    changed = Run(tmp_path, None, [replace(a, instruction="push")])
    with pytest.raises(ValueError, match="Instruction"):
        matched_keys(base.by_key, changed.by_key, same_instruction=True)
    assert compare_runs(changed, base, exploratory=True).n_episodes == 1
    partial = Run(tmp_path, None, [a, replace(a, episode_id=1)])
    with pytest.raises(ValueError, match="Unpaired"):
        compare_runs(partial, base)
    assert compare_runs(partial, base, allow_partial=True, exploratory=True).n_episodes == 1
