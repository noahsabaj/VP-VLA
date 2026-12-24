"""Tests for vpvla.runner: the servers of each run, what its workers build, and how the episodes are shared out."""

from __future__ import annotations

import copy
import inspect
import json
import re
import shlex
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import PolicyServers, Robot, make_frame, make_planner, make_selector, play

from vpvla.__main__ import _eval_config, build_parser
from vpvla.config import (
    _READERS,
    EvalConfig,
    LayoutConfig,
    MachineConfig,
    PlannerConfig,
    PolicyConfig,
    _setting,
)
from vpvla.controllers.base import Episode, Move, Ref
from vpvla.controllers.geometry import CameraView
from vpvla.controllers.motion import MPlibPlanner
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import SelectorController
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.runner import servers, worker
from vpvla.runner.orchestrator import plan_work_items, run_eval, shard_work_items
from vpvla.runner.servers import server_commands
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest
from vpvla.sim import evaluator
from vpvla.sim.energy import NullController
from vpvla.store import REPO_ROOT

MACHINE = MachineConfig(
    starvla_python="/envs/starvla",
    sam31_python="/envs/sam31",
    vlm_python="/envs/vlm",
    mimic_python="/envs/mimic",
    mimic_checkpoints="/mimic",
    default_ckpt="/ckpt.pt",
)
POLICY = ["/envs/starvla", "-m", "vpvla.services.policy", "--ckpt_path", "/ckpt.pt", "--max-batch-size", "4"]
MIMIC = ["/envs/mimic", "-m", "vpvla.services.mimic_video", "--checkpoints", "/mimic", "--execute"]
SAM = ["/envs/sam31", "-m", "vpvla.services.sam31"]
VLM = ["/envs/vlm", "-m", "vpvla.services.vlm", "--max-batch-size", "4"]
DEPTH = ["/envs/vlm", "-m", "vpvla.services.depth"]
OTHER_SAM = ["--checkpoint", "b.pt"]


@pytest.mark.parametrize(
    ("settings", "commands"),
    [
        ({"controller": "null"}, {}),
        ({}, {"sam": SAM}),
        ({"planner": {"sam_extra_args": OTHER_SAM}}, {"sam": [*SAM, *OTHER_SAM]}),
        (
            {"planner": {"task_source": "vlm", "depth_completion": "monocular"}},
            {"sam": SAM, "vlm": VLM, "depth": DEPTH},
        ),
        ({"controller": "vla"}, {"policy": POLICY, "sam": SAM, "vlm": VLM}),
        ({"controller": "vla", "policy": {"kind": "mimic"}}, {"policy": [*MIMIC, "5"]}),
        (
            {
                "controller": "selector",
                "planner": {"task_source": "vlm"},
                "policy": {"kind": "mimic", "mimic_execute": 4, "mimic_action_steps": 10},
            },
            {"policy": [*MIMIC, "4", "--action-steps", "10"], "sam": SAM, "vlm": VLM},
        ),
        # The planner and the policy share one detector and one language model.
        (
            {"controller": "selector", "planner": {"task_source": "vlm"}, "policy": {"sam_extra_args": OTHER_SAM}},
            {"policy": POLICY, "sam": [*SAM, *OTHER_SAM], "vlm": VLM},
        ),
    ],
)
def test_each_run_starts_the_servers_it_needs(settings, commands) -> None:
    if settings.get("controller") == "selector":
        settings = {**settings, "selector_path": "asm.json"}
    cfg = EvalConfig.from_dict({"name": "x", **settings})
    cfg.validate()
    assert server_commands(cfg, MACHINE) == commands


def test_a_second_detector_is_refused() -> None:
    planner = PlannerConfig(sam_extra_args=OTHER_SAM)
    with pytest.raises(ValueError, match=r"ignore planner\.sam_extra_args=.*policy\.sam_extra_args count for both"):
        EvalConfig("x", controller="selector", selector_path="asm.json", planner=planner).validate()


@pytest.mark.parametrize("controller", ["planner", "vla", "selector", "null"])
def test_worker_builds_each_controller(monkeypatch, tmp_path, controller) -> None:
    def fake(kind):
        return lambda *args: SimpleNamespace(kind=kind, args=args, planner="mplib", calibration=None)

    clients = ("PolicyClient", "SAMClient", "VLMClient", "DepthClient")
    for name in (*clients, "MPlibPlanner", "RobotSpheres"):
        monkeypatch.setattr(worker, name, fake(name))
    monkeypatch.setattr(worker.TwoModelASM, "load", fake("asm"))
    cfg = EvalConfig(name="x", controller=controller)
    if controller in ("planner", "selector"):
        cfg.planner.task_source = "vlm"
    if controller == "selector":
        cfg.selector_path = "asm.json"
    cfg.validate()
    machine = MachineConfig(default_ckpt="weights/run/checkpoints/a.pt")
    monkeypatch.setattr(worker.ActionRange, "load", str)
    built = worker.build_controller(cfg, tmp_path, machine)

    kinds = {
        "planner": PickAndPlaceController,
        "vla": VpvlaPolicyController,
        "selector": SelectorController,
        "null": NullController,
    }
    assert type(built) is kinds[controller]
    if cfg.needs_policy_server():
        policy = built if controller == "vla" else built.policy
        assert policy.settings is cfg.policy
        assert policy.actions == str(REPO_ROOT / "weights/run/dataset_statistics.json")
        assert [(c.kind, c.args) for c in (policy.client, policy.sam, policy.vlm)] == [
            (kind, (tmp_path / socket,))
            for kind, socket in zip(clients, ("policy.sock", "sam.sock", "vlm.sock"), strict=False)
        ]
    if cfg.needs_planner():
        planner = built if controller == "planner" else built.planner
        assert planner.settings is cfg.planner and planner.mplib.args == (cfg.planner,)
        assert planner.spheres.args == ("mplib",)  # the arm model of the motion planner
        assert planner.localizer == ObjectLocalizer(planner.localizer.sam, None, cfg)
        assert planner.localizer.sam.args == (tmp_path / "sam.sock",)
        assert planner.task_planner.vlm.args == (tmp_path / "vlm.sock",)


# Changed values for settings that take only certain ones. Other settings get a value of the same type.
CHANGED = {
    "suite": "novel",
    "tasks": ["PutCarrotOnPlateInScene-v0"],
    "instruction_set": "synonyms",
    "noise.depth": "harsh",
    "noise.rgb": "harsh",
    "noise.missing_depth": "target",
    "planner.task_source": "vlm",
    "planner.depth_completion": "target_plane",
    "policy.kind": "mimic",
    "policy.ckpt_path": "b.pt",
    "policy.action_aggregation": "direct",
    "policy.mimic_execute": 3,
    "policy.mimic_action_steps": 3,
    "selector_path": "b.json",
    "subtask_prompt": "episode",
    "episode_steps": 7,
    "episode_range": (1, 2),
}
# Code reads these in every run that has it, but they matter only under the condition in the table of readers. Tests
# called *_settings_matter_only_* and *_never_looks_* check that by running a controller.
READ_BUT_UNUSED = ("subtask_prompt", "policy.handoff_first_look", "noise.depth", "noise.missing_depth")


def _settings() -> Iterator[str]:
    cfg = EvalConfig("x")
    for f in fields(cfg):
        if f.name in ("noise", "planner", "policy"):
            yield from (f"{f.name}.{sub.name}" for sub in fields(getattr(cfg, f.name)))
        elif f.name not in ("name", "controller", "layouts", "resume"):  # read by every run
            yield f.name


def _change(cfg: EvalConfig, name: str) -> EvalConfig:
    old, out = _setting(cfg, name), copy.deepcopy(cfg)
    if name in CHANGED:
        new: Any = CHANGED[name] if CHANGED[name] != old else _setting(EvalConfig("x"), name)
    elif isinstance(old, bool):
        new = not old
    else:
        new = old + {int: 1, float: 0.01, str: "-b", list: ["--b"]}[type(old)]
    part, _, field = name.rpartition(".")
    setattr(getattr(out, part) if part else out, field, new)
    return out


def _variants() -> Iterator[EvalConfig]:
    """Runs for every way in which the controller, policy and planner decide what is read."""
    policies = [PolicyConfig(), PolicyConfig(kind="mimic")]
    planners = [
        PlannerConfig(task_source=source, depth_completion=depth, sam_extra_args=args)
        for source, depth, args in product(("rule", "vlm"), ("none", "monocular"), ([], ["--checkpoint=b.pt"]))
    ]
    base = EvalConfig("x", layouts=LayoutConfig.parse("iid16", 3))
    yield replace(base, tasks=["PutSpoonOnTableClothInScene-v0", "PutCarrotOnPlateInScene-v0"])
    for controller in ("null", "vla", "planner", "selector"):
        cfg = replace(base, controller=controller)
        cfg.selector_path = "asm.json" if controller == "selector" else None
        for policy in policies if cfg.needs_policy_server() else [PolicyConfig()]:
            for planner in planners if cfg.needs_planner() else [PlannerConfig()]:
                for per_move in (False, True) if controller == "selector" else (False,):
                    variant = copy.deepcopy(replace(cfg, policy=policy, planner=planner))
                    variant.per_subtask_routing = per_move
                    try:
                        variant.validate()
                    except ValueError:
                        continue
                    yield variant


def _read_from(module: Any, settings: Any) -> dict[str, Any]:
    """The settings that the source of `module` names, with their values in `settings`."""
    found = {}
    for path in re.findall(r"\b(?:settings|spec)\.([\w.]+)", inspect.getsource(module)):
        value, names = settings, []
        for name in path.split("."):
            if is_dataclass(value) and name in {f.name for f in fields(value)}:
                value = getattr(value, name)
                names.append(name)
        if names:
            found[".".join(names)] = asdict(value) if is_dataclass(value) else value
    return found


@pytest.fixture
def launch(monkeypatch, tmp_path) -> Callable[[EvalConfig], str]:
    """Run the real job planning, server plan and worker, and return all that reaches a process or the simulator."""
    seen: list[Any] = []

    def record(kind: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            made = SimpleNamespace(kind=kind, args=args, kwargs=kwargs, calibration=None)
            seen.append(made)
            return made

        return call

    def describe(value: Any) -> Any:
        """An object by its fields. A controller gets all settings, so only those that its source names count."""
        if not hasattr(value, "__dict__"):
            return str(value)
        parts = dict(vars(value))
        if is_dataclass(value) and "settings" in parts:
            parts["settings"] = _read_from(sys.modules[type(value).__module__], value.settings)
        return [type(value).__name__, parts]

    def mplib(settings: PlannerConfig) -> Any:
        seen.append(["MPlibPlanner", _read_from(sys.modules[MPlibPlanner.__module__], settings)])
        return SimpleNamespace(planner=None)

    def episode(adapter: Any, controller: Any, spec: EvalConfig, *args: Any, **kwargs: Any) -> Any:
        seen.append([controller, _read_from(evaluator, spec), args, kwargs])
        return SimpleNamespace(success=True, steps=1, wall_seconds=0.0)

    def adapter(*args: Any, **kwargs: Any) -> Any:
        seen.append([args, kwargs])
        return SimpleNamespace(close=lambda: None)

    class Children:
        def start(self, name: str, command: Sequence[Any], log: Path, env: Mapping[str, str]) -> None:
            mps = "CUDA_MPS_PIPE_DIRECTORY" in env
            seen.append([name, [str(part) for part in command], env["CUDA_VISIBLE_DEVICES"], mps])

        def wait_ready(self, files: Mapping[str, Path], seconds: float) -> None:
            pass

    names = "PolicyClient MimicClient SAMClient VLMClient DepthClient RobotSpheres GPUEnergy DemoRecorder"
    for name in names.split():
        monkeypatch.setattr(worker, name, record(name))
    monkeypatch.setattr(worker, "MPlibPlanner", mplib)
    monkeypatch.setattr(worker.TwoModelASM, "load", record("asm"))
    monkeypatch.setattr(worker.ActionRange, "load", record("range"))
    monkeypatch.setattr(worker, "SimplerAdapter", adapter)
    monkeypatch.setattr(worker, "evaluate_episode", episode)
    monkeypatch.setattr(worker, "ensure_headless_env", lambda: None)
    monkeypatch.setattr(servers.uuid, "uuid4", lambda: SimpleNamespace(hex="same"))
    monkeypatch.setattr(servers.subprocess, "check_output", lambda command, text: f"GPU-{command[-1]}")
    machine = MachineConfig(default_ckpt="/a.pt", mimic_checkpoints="/mimic")

    def run(cfg: EvalConfig) -> str:
        seen.clear()
        shards = shard_work_items(plan_work_items(cfg), cfg.workers, spread_tasks=cfg.spread_tasks)
        seen.append([shards, servers.child_env(machine, cfg.gpu, worker=True)["CUDA_VISIBLE_DEVICES"]])
        sockets, _ = servers.start_servers(Children(), cfg, machine, Path(tempfile.mkdtemp(dir=tmp_path)))
        job = {
            "config": cfg.to_dict(),
            "machine": asdict(machine),
            "run_dir": "/nonexistent",
            "sockets": str(sockets),
            "items": shards[0][:1],
        }
        try:
            worker.run_worker_job(json.loads(json.dumps(job)))
        except (AssertionError, ValueError) as exc:  # the worker refuses the change, so it has read the setting
            return repr(exc)
        return json.dumps(seen, default=describe)

    return run


def _reads(cfg: EvalConfig, name: str) -> bool:
    return all(is_read(cfg) for _, is_read, names in _READERS if name in names.split())


def test_every_changed_setting_is_used_or_rejected(launch) -> None:
    for cfg in _variants():
        usual = launch(cfg)
        assert usual.startswith("[")
        for name in _settings():
            changed = _change(cfg, name)
            used = launch(changed) != usual
            assert used == _reads(cfg, name) or (used and name in READ_BUT_UNUSED), (name, cfg)
            try:
                changed.reject_ignored_settings()
                error = ""
            except ValueError as exc:
                error = str(exc)
            assert (f"{name}={_setting(changed, name)!r} (" in error) == (not _reads(cfg, name)), (name, cfg)


def _play_selector(*moves: Move, per_move: bool, **settings: Any) -> Any:
    """What the policy is asked, and the record, when the selector prefers the policy for every move."""
    servers = PolicyServers(1.0)
    prompt = {"subtask_prompt": settings.pop("subtask_prompt")} if "subtask_prompt" in settings else {}
    selector = make_selector(make_planner(*moves), servers.policy(**settings), "vla", per_move=per_move, **prompt)
    _, record = play(selector, Robot(), "tidy the table", steps=3)
    return [e["lang"] for e in servers.examples], servers.prompts, servers.decomposed, record["sessions"][1:]


@pytest.mark.parametrize(
    ("setting", "value", "used_per_move"),
    [("subtask_prompt", "episode", True), ("handoff_first_look", False, False)],
)
def test_selector_settings_matter_only_with_their_option(setting, value, used_per_move) -> None:
    move = Move(0, Ref("spoon"), Ref("towel"))
    for per_move in (True, False):
        usual, changed = (_play_selector(move, per_move=per_move, **options) for options in ({}, {setting: value}))
        assert (usual != changed) == (per_move == used_per_move)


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

    def locate(completion: str) -> str:
        features: dict[str, Any] = {}
        picture = frame.look()
        picture.depth[8:17, 8:20] = 0.0  # a quarter of the target keeps its depth
        settings = EvalConfig("x", planner=PlannerConfig(depth_completion=completion))
        localizer = ObjectLocalizer(sam, depth if completion == "monocular" else None, settings)  # type: ignore[arg-type]
        options: dict[str, Any] = {"truth": None, "features": features, "sam_log": []}
        return repr((localizer.locate(frame, CameraView(picture), Ref("towel"), "place", **options), features))

    assert len({locate(completion) for completion in ("none", "target_plane", "monocular")}) == 3


def test_documented_eval_commands_are_accepted() -> None:
    commands = []
    for path in (REPO_ROOT / "README.md", *(REPO_ROOT / "docs").glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\\\n", " ")
        commands += re.findall(r"(?:vpvla|yilab\.sh|gpu0\.sh) eval ([^\n`\"#]*--name[^\n`\"#]*)", text)
    assert len(commands) >= 9
    for command in commands:
        args = [arg for arg in shlex.split(command) if arg != "--core"]
        cfg = _eval_config(build_parser().parse_args(["eval", *args]))
        cfg.validate()
        cfg.reject_ignored_settings()


def test_work_planning_sharding_and_resume(tmp_path) -> None:
    cfg = EvalConfig(
        name="resumable",
        controller="planner",
        suite="simpler",
        layouts=LayoutConfig.parse("iid16", episodes=4),
        workers=3,
        resume=True,
    )
    run_dir = tmp_path / "resumable"
    write_manifest(run_dir, RunManifest(run_name="resumable", config=cfg.to_dict()))
    # Mark 2 episodes done
    for ep_id in (0, 2):
        append_episode(
            run_dir,
            EpisodeRecord(
                episode_key=f"PutSpoonOnTableClothInScene-v0/e16/{ep_id}",
                task="PutSpoonOnTableClothInScene-v0",
                episode_id=ep_id,
                layout_seed=16,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=True,
                steps=10,
                wall_seconds=1.0,
            ),
        )

    items = plan_work_items(cfg, run_dir)
    assert len(items) == 4 * 4 - 2
    assert ("PutSpoonOnTableClothInScene-v0", 0) not in items
    assert ("PutSpoonOnTableClothInScene-v0", 1) in items

    shards = shard_work_items(items, workers=3)
    assert len(shards) == 3
    assert sum(len(s) for s in shards) == len(items)

    # Dry run succeeds without touching disk or requiring real conda envs
    machine = MachineConfig(runs_dir=str(tmp_path))
    out = run_eval(cfg, machine, dry_run=True)
    assert out == run_dir


def test_spread_tasks_balances_each_pending_task_and_shows_load(capsys, tmp_path):
    from vpvla.__main__ import _eval_config, build_parser
    from vpvla.scenes import get_task

    cfg = _eval_config(
        build_parser().parse_args(
            [
                "eval",
                "--dry-run",
                "--name",
                "test",
                "--suite",
                "novel",
                "--layouts",
                "iid34",
                "--episodes",
                "16",
                "--workers",
                "4",
                "--spread-tasks",
            ]
        )
    )
    assert cfg.spread_tasks and EvalConfig.from_dict(cfg.to_dict()) == cfg
    items = plan_work_items(cfg)
    original = items.copy()

    def budgets(shards):
        return [sum(get_task(t).default_steps for t, _ in part) for part in shards]

    assert budgets(shard_work_items(items, 4)) == [3840, 3840, 5760, 7680]
    assert budgets(shard_work_items(items, 4, spread_tasks=True)) == [5280] * 4
    assert items == original
    for pending in (items, items[3:55] + items[73:], items[:1]):
        for workers in (1, 3, 4, 7):
            groups = shard_work_items(pending, workers, spread_tasks=True)
            assert sorted(row for group in groups for row in group) == sorted(pending)
            assert 0 < min(map(len, groups)) and max(map(len, groups)) - min(map(len, groups)) <= 1
            for name in cfg.resolved_tasks():
                counts = [sum(t == name for t, _ in group) for group in groups]
                assert max(counts) - min(counts) <= 1
    run_eval(cfg, MachineConfig(runs_dir=str(tmp_path)), dry_run=True)
    assert "[5280, 5280, 5280, 5280]" in capsys.readouterr().out
    cfg.episode_steps = 5
    run_eval(cfg, MachineConfig(runs_dir=str(tmp_path)), dry_run=True)
    assert "[160, 160, 160, 160]" in capsys.readouterr().out


def test_logged_cost_redistribution_is_a_replay_of_the_same_jobs():
    import csv
    from pathlib import Path

    from vpvla.config import LayoutConfig

    table = Path(__file__).resolve().parents[1] / "experiments/transfer/diagnostics/execution/calls.csv"
    with table.open() as stream:
        elapsed = {
            (r["task"], int(r["index"])): float(r["seconds"]) for r in csv.DictReader(stream) if r["run"] == "t5_vla"
        }
    cfg = EvalConfig(name="trace", controller="vla", suite="novel", layouts=LayoutConfig.parse("iid27", episodes=32))
    items = plan_work_items(cfg)
    assert set(items) == set(elapsed)
    for spread, expected, setups in ((False, 9794, 8), (True, 7867, 32)):
        groups = shard_work_items(items, 4, spread_tasks=spread)
        totals = [sum(elapsed[k] for k in group) for group in groups]
        assert sum(totals) == pytest.approx(sum(elapsed.values()))
        assert round(max(totals)) == expected
        assert sum(len({t for t, _ in g}) for g in groups) == setups


def test_mixed_scheduler_pilot_reconstructs_both_assignments():
    import csv
    import json
    from pathlib import Path

    from vpvla.config import LayoutConfig
    from vpvla.provenance import file_digest
    from vpvla.scenes import get_task

    folder = Path(__file__).resolve().parents[1] / "docs/runtime"
    result = json.loads((folder / "scheduling.json").read_text())
    assert result["table"] == file_digest(folder / "scheduling.csv")
    with (folder / "scheduling.csv").open() as file:
        rows = list(csv.DictReader(file))
    by_key = {(r["task"], int(r["index"])): r for r in rows}
    jobs = plan_work_items(EvalConfig(name="pilot", suite="novel", layouts=LayoutConfig.parse("iid36", episodes=8)))
    assert set(jobs) == set(by_key) and len(rows) == 64
    assert sum(r["spread_success"] != r["default_success"] for r in rows) == 1
    for label in ("default", "spread"):
        shards = shard_work_items(jobs, 4, spread_tasks=label == "spread")
        assert result[label]["successes"] == sum(int(r[label + "_success"]) for r in rows)
        for i, group in enumerate(shards):
            assert set(group) == {k for k, r in by_key.items() if int(r[label + "_worker"]) == i}
            assert result[label]["logged_seconds"][i] == round(
                sum(float(by_key[k][label + "_seconds"]) for k in group), 3
            )
            assert result[label]["steps"][i] == sum(get_task(t).default_steps for t, _ in group)
