"""Tests for vpvla.runner: the servers of each run, what its workers build, and how the episodes are shared out."""

from __future__ import annotations

import csv
import importlib
import inspect
import json
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import (
    PolicyServers,
    Robot,
    make_frame,
    make_host,
    make_manifest,
    make_planner,
    make_selector,
    make_spec,
    make_trial,
    play,
    write_checkpoint,
    write_run,
)

from starVLA.model.framework.base_framework import baseframework
from vpvla.__main__ import main
from vpvla.codec import dump, load
from vpvla.controllers.base import Episode, Move, Ref
from vpvla.controllers.geometry import CameraView
from vpvla.controllers.motion import MPlibPlanner
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import SelectorController
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.provenance import file_digest
from vpvla.resolve import find_inputs
from vpvla.resolve import servers as needed_servers
from vpvla.runner import servers, worker
from vpvla.runner.orchestrator import finished_items, pending_items, shard_items
from vpvla.scenes import get_task, suite_tasks
from vpvla.services import depth, mimic_video, policy, rpc, sam31, vlm
from vpvla.sim import adapter as sim_adapter
from vpvla.sim import evaluator
from vpvla.sim.energy import NullController
from vpvla.spec import (
    EpisodeSelector,
    EvalSpec,
    Idle,
    IidLayouts,
    Input,
    Manifest,
    MeasureEnergy,
    MimicVideo,
    MimicWeights,
    MoveSelector,
    PaperLayouts,
    Parallel,
    Planner,
    VpVla,
)
from vpvla.store import REPO_ROOT

WEIGHTS, ASM = Path("/run/checkpoints/a.pt"), Path("/asm.json")
RULE, VLM = Planner(plan="rule"), Planner(plan="vlm")
POLICY = ("starvla", "vpvla.services.policy")
MIMIC = ("mimic", "vpvla.services.mimic_video")
SAM = ("sam31", "vpvla.services.sam31")
QWEN = ("vlm", "vpvla.services.vlm")
DEPTH = ("vlm", "vpvla.services.depth")


@pytest.mark.parametrize(
    ("controller", "expected"),
    [
        (Idle(), {}),
        (RULE, {"sam": SAM}),
        (Planner(plan="vlm", completion="monocular"), {"sam": SAM, "vlm": QWEN, "depth": DEPTH}),
        (VpVla(ckpt=WEIGHTS), {"policy": POLICY, "sam": SAM, "vlm": QWEN}),
        (MimicVideo(), {"policy": MIMIC}),
        (EpisodeSelector(planner=RULE, policy=MimicVideo(), model=ASM), {"policy": MIMIC, "sam": SAM}),
        (EpisodeSelector(planner=VLM, policy=MimicVideo(), model=ASM), {"policy": MIMIC, "sam": SAM, "vlm": QWEN}),
        # The planner and VP-VLA share one detector and one language model.
        (MoveSelector(planner=VLM, policy=VpVla(ckpt=WEIGHTS), model=ASM), {"policy": POLICY, "sam": SAM, "vlm": QWEN}),
    ],
)
def test_each_run_starts_the_servers_it_needs(controller, expected) -> None:
    assert needed_servers(make_spec(controller)) == expected


@pytest.mark.parametrize(
    "controller",
    [
        VLM,
        VpVla(ckpt=WEIGHTS),
        MimicVideo(),
        EpisodeSelector(planner=VLM, policy=VpVla(ckpt=WEIGHTS), model=ASM),
        MoveSelector(planner=VLM, policy=VpVla(ckpt=WEIGHTS), model=ASM),
        Idle(),
    ],
    ids=lambda controller: type(controller).__name__,
)
def test_worker_builds_each_controller(monkeypatch, tmp_path, controller) -> None:
    def fake(kind):
        return lambda *args: SimpleNamespace(kind=kind, args=args, planner="mplib")

    for name in ("PolicyClient", "MimicClient", "SAMClient", "VLMClient", "DepthClient", "MPlibPlanner", "RobotSpheres"):
        monkeypatch.setattr(worker, name, fake(name))
    monkeypatch.setattr(worker.TwoModelASM, "load", lambda path: f"model {path}")
    monkeypatch.setattr(worker.ActionRange, "load", str)
    run = make_manifest(make_spec(controller), {"policy_stats": "1", "selector": "2"})
    built = worker.build_controller(run, tmp_path)

    if isinstance(controller, (EpisodeSelector, MoveSelector)):
        assert type(built) is SelectorController
        assert (built.settings, built.asm) == (controller, "model /models/selector")
        planner, policy = built.planner, built.policy
    else:
        planner = built if isinstance(controller, Planner) else None
        policy = built if isinstance(controller, (VpVla, MimicVideo)) else None
    if planner:
        assert type(planner) is PickAndPlaceController and planner.settings is run.spec.planner
        assert planner.mplib.args == (run.spec.planner, Path("/sim"))
        assert planner.spheres.args == ("mplib",)  # the arm model of the motion planner
        assert planner.localizer == ObjectLocalizer(planner.localizer.sam, None, run.spec.planner)
        assert planner.localizer.sam.args == (tmp_path / "sam.sock",)
        assert planner.task_planner.vlm.args == (tmp_path / "vlm.sock",)
    if isinstance(run.spec.policy, VpVla):
        assert type(policy) is VpvlaPolicyController and policy.settings is run.spec.policy
        assert policy.actions == "/models/policy_stats"
        found = [(client.kind, *client.args) for client in (policy.client, policy.sam, policy.vlm)]
        kinds = {"PolicyClient": "policy.sock", "SAMClient": "sam.sock", "VLMClient": "vlm.sock"}
        assert found == [(kind, tmp_path / socket) for kind, socket in kinds.items()]
    elif isinstance(run.spec.policy, MimicVideo):
        assert policy.settings is run.spec.policy and policy.client.args == (tmp_path / "policy.sock",)
    if isinstance(controller, Idle):
        assert type(built) is NullController


def _read_from(module: Any, settings: Any) -> dict[str, Any]:
    """The settings that the source of `module` names, with their values in `settings`."""
    paths = re.findall(r"\b(?:settings|planner|spec)\.([\w.]+)", inspect.getsource(module))
    named = {name for path in paths for name in path.split(".")}
    return {f.name: getattr(settings, f.name) for f in fields(settings) if f.name in named}


class _Loaded:
    """Any model, whose attributes and calls are models too."""

    def __getattr__(self, name: str) -> Any:
        return self

    def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        return self


@pytest.fixture
def serve(monkeypatch) -> Callable[[Sequence[Any]], list[Any]]:
    """Run the entry point of a model server with its command line, and return what it loads and how it serves."""
    seen: list[Any] = []

    def record(what: str) -> Callable[..., Any]:
        return lambda *args, **kwargs: seen.append([what, *args, kwargs]) or _Loaded()

    vendor = ModuleType("simpler_env.policies.vam.video_action_model")
    vendor.VAMInference = record("mimic-video")
    for name in ("simpler_env", "simpler_env.policies", "simpler_env.policies.vam"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    monkeypatch.setattr(baseframework, "from_pretrained", record("VP-VLA"))
    monkeypatch.setattr(sam31, "SAM31Model", record("SAM"))
    monkeypatch.setattr(vlm, "VLMModel", record("VLM"))
    monkeypatch.setattr(depth, "DepthModel", record("depth"))
    monkeypatch.setattr(policy, "_compile_vla", lambda _vla, batch: seen.append(["compiled", batch]))
    monkeypatch.setattr(mimic_video, "configure_action_steps", lambda _loaded, steps: seen.append(["steps", steps]))
    monkeypatch.setattr(mimic_video, "use_checkpoints", lambda folder: seen.append(["released", folder]))
    monkeypatch.setattr(rpc.logging, "basicConfig", lambda **_: None)
    for module in (policy, mimic_video, sam31, vlm, depth):
        monkeypatch.setattr(module, "enable_tf32", lambda: None)
        monkeypatch.setattr(
            module, "serve", lambda socket, *how: seen.append(["serve", socket, *(x for x in how if not callable(x))])
        )

    def run(command: Sequence[Any]) -> list[Any]:
        seen.clear()
        assert command[1] == "-m" and [*command[3::2]] == ["--run", "--socket"]
        monkeypatch.setattr(sys, "argv", [str(part) for part in command[2:]])
        importlib.import_module(command[2]).main()
        return seen.copy()

    return run


def test_each_server_loads_its_models_with_the_options_of_the_run(serve, tmp_path) -> None:
    run_file, socket = tmp_path / "run.json", tmp_path / "x.sock"

    def start(module: str, controller: Any, workers: int = 3) -> list[Any]:
        roles = ("policy", "policy_config", "policy_base", "policy_stats", "sam", "vlm", "depth")
        run = make_manifest(make_spec(controller, execution=Parallel(workers=workers)), dict.fromkeys(roles, "1"))
        video = Input(path=Path("/released/video_backbone/v.pt"), sha256={"v.pt": "1"})
        run_file.write_text(dump(Manifest, replace(run, inputs={**run.inputs, "policy_video": video})))
        return serve(["python", "-m", f"vpvla.services.{module}", "--run", run_file, "--socket", socket])

    files = [Path("/models", role) for role in ("policy", "policy_config", "policy_base")]
    assert start("policy", VpVla(ckpt=WEIGHTS)) == [["VP-VLA", *files, {}], ["compiled", 3], ["serve", socket, 3]]
    assert start("vlm", VLM) == [["VLM", "/models/vlm", {}], ["serve", socket, 3]]
    assert start("sam31", RULE) == [["SAM", Path("/models/sam"), {}], ["serve", socket]]
    assert start("depth", RULE) == [["depth", "/models/depth", {}], ["serve", socket]]
    released = ["released", Path("/released")]
    weights = MimicWeights(experiment="planner", action_model=Path("/a.pt"), stats=Path("/s.json"))

    def loads(experiment: str, execute: int) -> list[Any]:
        models = ["/released/video_backbone/v.pt", "/models/policy", Path("/models/policy_stats")]
        return ["mimic-video", experiment, *models, 5, 1, 0, execute, {"is_hil": False}]

    assert start("mimic_video", MimicVideo()) == [released, loads(mimic_video.EXPERIMENT, 5), ["serve", socket]]
    tuned = MimicVideo(weights=weights, execute=4, denoising_steps=10)
    assert start("mimic_video", tuned) == [released, loads("planner", 4), ["steps", 10], ["serve", socket]]


@pytest.fixture
def launch(monkeypatch, tmp_path, serve) -> Callable[[EvalSpec], str]:
    """Run the real launcher, server entry points and worker, and return all that reaches a model or the simulator."""
    seen: list[Any] = []

    def record(kind: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            seen.append(made := SimpleNamespace(kind=kind, args=args, kwargs=kwargs))
            return made

        return call

    def describe(value: Any) -> Any:
        """An object by its fields. A controller gets all settings, so only those that its source names count."""
        if not hasattr(value, "__dict__") or callable(value):
            return str(value)
        parts = dict(vars(value))
        if is_dataclass(value) and "settings" in parts:
            parts["settings"] = _read_from(sys.modules[type(value).__module__], value.settings)
        return [type(value).__name__, parts]

    def mplib(settings: Planner, simulator: Path) -> Any:
        seen.append(["MPlibPlanner", _read_from(sys.modules[MPlibPlanner.__module__], settings), simulator])
        return SimpleNamespace(planner=None)

    def episode(adapter: Any, controller: Any, spec: EvalSpec, *args: Any, **kwargs: Any) -> Any:
        cameras = [_read_from(sim_adapter, part) for part in (spec, spec.planner) if part]
        seen.append([controller, _read_from(evaluator, spec), cameras, args, kwargs])
        return SimpleNamespace(success=True, steps=1, wall_seconds=0.0)

    class Children:
        def start(self, name: str, command: Sequence[Any], log: Path, env: Mapping[str, str]) -> None:
            seen.append([name, env["CUDA_VISIBLE_DEVICES"], "CUDA_MPS_PIPE_DIRECTORY" in env, command[0]])
            if name != "keeper":
                seen.append(serve(command))

        def wait_ready(self, files: Mapping[str, Path], seconds: float) -> None:
            pass

    names = "PolicyClient MimicClient SAMClient VLMClient DepthClient RobotSpheres GPUEnergy DemoRecorder"
    for name in names.split():
        monkeypatch.setattr(worker, name, record(name))
    monkeypatch.setattr(worker, "MPlibPlanner", mplib)
    monkeypatch.setattr(worker.TwoModelASM, "load", record("asm"))
    monkeypatch.setattr(worker.ActionRange, "load", record("range"))
    monkeypatch.setattr(worker, "SimplerAdapter", lambda *a: seen.append(a) or SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker, "evaluate_episode", episode)
    monkeypatch.setattr(servers.uuid, "uuid4", lambda: SimpleNamespace(hex="same"))
    monkeypatch.setattr(servers.subprocess, "check_output", lambda command, text: f"GPU-{command[-1]}")
    machine = make_host(tmp_path, monkeypatch)

    def run(spec: EvalSpec) -> str:
        seen.clear()
        shards = shard_items(pending_items(spec, None, set()), spec.execution)
        inputs = {role: Input(path=path, sha256={}) for role, (path, _) in find_inputs(spec, machine).items()}
        attempt = Path(tempfile.mkdtemp(dir=tmp_path))
        (attempt / "run.json").write_text(dump(Manifest, replace(make_manifest(spec), inputs=inputs)))
        resolved = load(Manifest, attempt / "run.json")
        sockets, _ = servers.start_servers(Children(), resolved, machine, attempt)
        worker.run_episodes(resolved, sockets, shards[0][:1], Path("/run"))
        return json.dumps([shards, str(machine.run_dir(spec.name)), seen], default=describe).replace(str(attempt), "")

    return run


def test_every_setting_of_a_run_reaches_a_process_or_the_simulator(launch, tmp_path) -> None:
    """The gate for settings that nobody reads. Each one is changed alone, in a run of each kind."""
    a, b = (write_checkpoint(tmp_path / name) for name in "ab")
    for name in ("a.json", "b.json", "stats.json"):
        (tmp_path / name).write_text("{}")
    own = MimicWeights(experiment="e", action_model=a, stats=tmp_path / "a.json")
    mimic = MimicVideo(weights=own, denoising_steps=4)
    changes: dict[str, Any] = {
        "name": "y",
        "tasks": ("PutCarrotOnPlateInScene-v0",),
        "layouts": PaperLayouts(),
        "seed": 5,
        "episodes": 3,
        "instructions": "synonyms",
        "rgb_noise": "harsh",
        "episode_steps": 7,
        "execution": MeasureEnergy(),
        "workers": 1,
        "spread_tasks": True,
        "save_videos": False,
        "record_demos": True,
        "plan": "vlm",
        "planning_time": 0.5,
        "screw_precheck": False,
        "depth_noise": "harsh",
        "missing_depth": "paired_gaps",
        "completion": "target_plane",
        "ckpt": b,
        "action_stride": 2,
        "aggregation": "direct",
        "sam_refresh_every": 2,
        "weights": None,
        "experiment": "f",
        "action_model": b,
        "stats": tmp_path / "b.json",
        "execute": 3,
        "denoising_steps": 3,
        "planner": replace(RULE, planning_time=0.5),
        "policy": mimic,
        "model": tmp_path / "b.json",
        "share_first_look": True,
        "prompt": "episode",
    }
    seen = set()
    for controller in (
        RULE,
        VpVla(ckpt=a),
        mimic,
        EpisodeSelector(planner=VLM, policy=VpVla(ckpt=a), model=tmp_path / "a.json"),
        MoveSelector(planner=VLM, policy=VpVla(ckpt=a), model=tmp_path / "a.json"),
        Idle(),
    ):
        tasks = (
            "PutSpoonOnTableClothInScene-v0",
            "PutCarrotOnPlateInScene-v0",
            "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
        )
        spec = make_spec(controller, tasks=tasks, layouts=IidLayouts(seed=1, episodes=2), execution=Parallel(workers=2))
        usual = launch(spec)
        assert launch(spec) == usual

        def changed(part: Any) -> Any:
            """Every way to change one setting of `part`, with its name."""
            for f in fields(part):
                value = getattr(part, f.name)
                if is_dataclass(value):
                    yield from ((name, replace(part, **{f.name: new})) for name, new in changed(value))
                if f.name == "controller" or (f.name == "policy" and isinstance(part, MoveSelector)):
                    continue
                new = changes[f.name] if changes[f.name] != value else {"plan": "rule"}[f.name]
                yield f"{type(part).__name__}.{f.name}", replace(part, **{f.name: new})

        for name, other in changed(spec):
            assert launch(other) != usual, name
            seen.add(name)
    classes = (EvalSpec, IidLayouts, Parallel, Planner, VpVla, MimicVideo, MimicWeights, EpisodeSelector, MoveSelector)
    every = {f"{cls.__name__}.{f.name}" for cls in classes for f in fields(cls)}
    assert every - seen == {"EvalSpec.controller", "MoveSelector.policy"}


def _play_selector(*moves: Move, per_move: bool, **settings: Any) -> Any:
    """What the policy is asked, and the record, when the selector prefers the policy for every move."""
    servers = PolicyServers(1.0)
    selector = make_selector(make_planner(*moves), servers.policy(), "vla", per_move=per_move, **settings)
    _, record = play(selector, Robot(), "tidy the table", steps=3)
    return [e["lang"] for e in servers.examples], servers.prompts, servers.decomposed, record["sessions"][1:]


@pytest.mark.parametrize(
    ("setting", "value", "per_move"), [("prompt", "episode", True), ("share_first_look", False, False)]
)
def test_the_own_settings_of_a_selector_matter(setting, value, per_move) -> None:
    move = Move(0, Ref("spoon"), Ref("towel"))
    usual, changed = (_play_selector(move, per_move=per_move, **options) for options in ({}, {setting: value}))
    assert usual != changed


def test_a_policy_never_looks_at_the_depth() -> None:
    def look(*_: Any) -> Any:
        pytest.fail("took a depth picture")

    frame = replace(make_frame(), look=look, look_aside=look)
    session = PolicyServers(1.0).policy().start(Episode("k", "put the spoon on the towel", frame))
    assert session.step(frame).gripper == 1.0


def test_monocular_and_plane_completion_change_the_place_target() -> None:
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:20, 8:20] = True
    frame = make_frame()
    found = {"masks": np.stack([mask]), "scores": np.array([0.9]), "boxes": np.array([[8.0, 8.0, 20.0, 20.0]])}
    sam = SimpleNamespace(segment=lambda *args, **kwargs: found)
    depth = SimpleNamespace(predict=lambda image: np.full(image.shape[:2], 2.0, dtype=np.float32))

    def locate(completion: str | None) -> str:
        features: dict[str, Any] = {}
        picture = frame.look()
        picture.depth[8:17, 8:20] = 0.0  # a quarter of the target keeps its depth
        settings = Planner(plan="rule", completion=completion)
        localizer = ObjectLocalizer(sam, depth if completion == "monocular" else None, settings)  # type: ignore[arg-type]
        options: dict[str, Any] = {"truth": None, "features": features, "sam_log": []}
        return repr((localizer.locate(frame, CameraView(picture), Ref("towel"), "place", **options), features))

    assert len({locate(completion) for completion in (None, "target_plane", "monocular")}) == 3


def test_work_planning_sharding_and_resume(tmp_path) -> None:
    tasks = suite_tasks("simpler")
    spec = make_spec(
        name="resumable", tasks=tasks, layouts=IidLayouts(seed=16, episodes=4), execution=Parallel(workers=3)
    )
    write_run(tmp_path / "resumable", make_manifest(spec), [make_trial(tasks[0], i, 16) for i in (0, 2)])
    done = finished_items(spec, tmp_path / "resumable")
    items = pending_items(spec, None, done)
    assert done == {(tasks[0], 0), (tasks[0], 2)} and len(items) == 4 * 4 - 2
    assert items[:5] == [(tasks[0], 1), *((task, 0) for task in tasks[1:]), (tasks[0], 3)]  # the tasks take turns
    shards = shard_items(items, spec.execution)
    assert len(shards) == 3 and sorted(item for shard in shards for item in shard) == sorted(items)
    # Fixed layouts have a number for each task, and a range takes a part of them.
    fixed = make_spec(tasks=(tasks[0], "CarrotOnNearPlate-v0"), layouts=PaperLayouts())
    counts = [get_task(task).fixed_episodes for task in fixed.tasks]
    assert len(pending_items(fixed, None, set())) == sum(counts) and counts[0] != counts[1]
    assert pending_items(fixed, (1, 3), set()) == [(task, i) for i in (1, 2) for task in fixed.tasks]
    for bad in ((2, 2), (-1, 2), (max(counts), max(counts) + 1)):
        with pytest.raises(ValueError, match="--episode-range needs 0 <= START < END"):
            pending_items(fixed, bad, set())


def _budgets(shards: list[list[tuple[str, int]]]) -> list[int]:
    return [sum(get_task(task).default_steps for task, _ in shard) for shard in shards]


def test_spread_tasks_balances_each_pending_task_and_shows_load(capsys, monkeypatch, tmp_path) -> None:
    items = pending_items(make_spec(tasks=suite_tasks("novel"), layouts=IidLayouts(seed=34, episodes=16)), None, set())
    original = items.copy()
    assert _budgets(shard_items(items, Parallel())) == [3840, 3840, 5760, 7680]
    assert _budgets(shard_items(items, Parallel(spread_tasks=True))) == [5280] * 4
    assert items == original
    for pending in (items, items[3:55] + items[73:], items[:1]):
        for workers in (1, 3, 4, 7):
            groups = shard_items(pending, Parallel(workers=workers, spread_tasks=True))
            assert sorted(row for group in groups for row in group) == sorted(pending)
            assert 0 < min(map(len, groups)) and max(map(len, groups)) - min(map(len, groups)) <= 1
            for name in suite_tasks("novel"):
                counts = [sum(t == name for t, _ in group) for group in groups]
                assert max(counts) - min(counts) <= 1
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    preview = ["eval", str(REPO_ROOT / "configs/worker_spread.json"), "--set", "layouts.episodes=16", "--dry-run"]
    main(preview)
    assert "[5280, 5280, 5280, 5280]" in capsys.readouterr().out
    main([*preview, "--set", "episode_steps=5"])
    assert "[160, 160, 160, 160]" in capsys.readouterr().out


def test_logged_cost_redistribution_is_a_replay_of_the_same_jobs() -> None:
    with (REPO_ROOT / "experiments/transfer/diagnostics/execution/calls.csv").open() as stream:
        elapsed = {
            (r["task"], int(r["index"])): float(r["seconds"]) for r in csv.DictReader(stream) if r["run"] == "t5_vla"
        }
    spec = make_spec(tasks=suite_tasks("novel"), layouts=IidLayouts(seed=27, episodes=32))
    items = pending_items(spec, None, set())
    assert set(items) == set(elapsed)
    for spread, expected, setups in ((False, 9794, 8), (True, 7867, 32)):
        groups = shard_items(items, Parallel(spread_tasks=spread))
        totals = [sum(elapsed[k] for k in group) for group in groups]
        assert sum(totals) == pytest.approx(sum(elapsed.values()))
        assert round(max(totals)) == expected
        assert sum(len({t for t, _ in g}) for g in groups) == setups


def test_mixed_scheduler_pilot_reconstructs_both_assignments() -> None:
    folder = REPO_ROOT / "docs/runtime"
    result = json.loads((folder / "scheduling.json").read_text())
    assert result["table"] == file_digest(folder / "scheduling.csv")
    with (folder / "scheduling.csv").open() as file:
        rows = list(csv.DictReader(file))
    by_key = {(r["task"], int(r["index"])): r for r in rows}
    jobs = pending_items(make_spec(tasks=suite_tasks("novel"), layouts=IidLayouts(seed=36, episodes=8)), None, set())
    assert set(jobs) == set(by_key) and len(rows) == 64
    assert sum(r["spread_success"] != r["default_success"] for r in rows) == 1
    for label in ("default", "spread"):
        shards = shard_items(jobs, Parallel(spread_tasks=label == "spread"))
        assert result[label]["successes"] == sum(int(r[label + "_success"]) for r in rows)
        for i, group in enumerate(shards):
            assert set(group) == {k for k, r in by_key.items() if int(r[label + "_worker"]) == i}
            assert result[label]["logged_seconds"][i] == round(
                sum(float(by_key[k][label + "_seconds"]) for k in group), 3
            )
        assert result[label]["steps"] == _budgets(shards)
