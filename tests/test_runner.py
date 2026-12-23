"""Tests for vpvla.runner: Landlock GPU guard, server planning, port allocation, and orchestrator."""

from __future__ import annotations

import copy
import json
import re
import shlex
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, fields, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import make_obs

from vpvla.__main__ import _eval_config, build_parser
from vpvla.config import (
    REPO_ROOT,
    EvalConfig,
    LayoutConfig,
    MachineConfig,
    NoiseConfig,
    PlannerConfig,
    PolicyConfig,
    _setting,
)
from vpvla.controllers import (
    MimicPolicyController,
    MoveStep,
    ObjectLocalizer,
    SelectorController,
    SimTruth,
    StepAction,
    mimic_policy,
    vpvla_policy,
)
from vpvla.controllers.geometry import CameraView
from vpvla.runner import (
    allocate_ports,
    build_server_plan,
    orchestrator,
    plan_work_items,
    run_eval,
    servers,
    shard_work_items,
    worker,
)
from vpvla.runner.gpu_guard import allowed, gpu_nodes, off_limits, wrap_command
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest


def test_gpu_guard_parsing_and_allowed_paths() -> None:
    assert off_limits("1, 3") == ("1", "3")
    with pytest.raises(SystemExit):
        off_limits("1,1")
    with pytest.raises(SystemExit):
        off_limits("a")

    smi = "0, 00000000:01:00.0\n1, 00000000:02:00.0\n"
    info = {"0000:01:00.0": "Device Minor: \t 1\n", "0000:02:00.0": "Device Minor: \t 0\n"}
    hidden, others = gpu_nodes(smi, info.__getitem__, ("1",))
    assert hidden == ("/dev/nvidia0",)
    assert others == ("/dev/nvidia1",)

    tree = {"/": ["dev", "usr", "tmp"], "/dev": ["nvidia0", "nvidia1", "null"]}
    paths = allowed(["/dev/nvidia0"], listdir=lambda d: tree[d], islink=lambda p: False)
    assert "/dev/nvidia0" not in paths
    assert "/dev/nvidia1" in paths and "/usr" in paths

    assert wrap_command(["echo", "hi"], "/py", []) == ["echo", "hi"]
    assert wrap_command(["echo", "hi"], "/py", [1]) == ["/py", "-m", "vpvla.runner.gpu_guard", "echo", "hi"]


def test_allocate_ports_and_server_plans(tmp_path) -> None:
    ports = allocate_ports(4)
    assert len(ports) == 4 and len(set(ports)) == 4

    machine = MachineConfig(
        starvla_python="/envs/starvla/bin/python",
        sam31_python="/envs/sam31/bin/python",
        vlm_python="/envs/sam3/bin/python",
        simpler_python="/envs/simpler/bin/python",
        mimic_python="/envs/mimic/bin/python",
        mimic_checkpoints="/ckpts/mimic",
        simplerenv_path="/simpler",
        runs_dir=str(tmp_path),
        default_ckpt="/ckpts/vpvla.pt",
    )

    # Planner (rule) -> 1 server (planner_sam)
    ep, specs = build_server_plan(EvalConfig(name="p", controller="planner"), machine, tmp_path, ports=[20001])
    assert [s.name for s in specs] == ["planner_sam"]
    assert ep.planner_sam_port == 20001 and ep.planner_vlm_port is None

    # Planner (vlm) -> 2 servers (planner_sam + planner_vlm)
    ep, specs = build_server_plan(
        EvalConfig(name="pv", controller="planner", planner=PlannerConfig(task_source="vlm")),
        machine,
        tmp_path,
        ports=[20001, 20002],
    )
    assert [s.name for s in specs] == ["planner_sam", "planner_vlm"]
    assert specs[0].cmd[0] == "/envs/sam31/bin/python"
    assert specs[1].cmd[0] == "/envs/sam3/bin/python"

    # VLA (mimic) -> 1 server (policy only)
    ep, specs = build_server_plan(
        EvalConfig(name="m", controller="vla", policy=PolicyConfig(kind="mimic")),
        machine,
        tmp_path,
        ports=[20001],
    )
    assert [s.name for s in specs] == ["policy"]
    assert "vpvla.services.mimic_video" in specs[0].cmd

    # Selector (vpvla + task_source=vp) -> 3 servers (policy, vp_sam, vp_vlm; planner reuses BOTH vp_sam and vp_vlm!)
    ep, specs = build_server_plan(
        EvalConfig(
            name="s",
            controller="selector",
            selector_path="asm.json",
            planner=PlannerConfig(task_source="vp"),
        ),
        machine,
        tmp_path,
        ports=[20001, 20002, 20003],
    )
    assert [s.name for s in specs] == ["policy", "vp_sam", "vp_vlm"]
    assert "vpvla.services.policy" in specs[0].cmd
    assert "--max-batch-size" in specs[0].cmd
    assert ep.planner_sam_port == ep.vp_sam_port
    assert ep.planner_vlm_port == ep.vp_vlm_port

    # Selector with conflicting planner SAM args still spawns a dedicated planner_sam server
    ep2, specs2 = build_server_plan(
        EvalConfig(
            name="s2",
            controller="selector",
            selector_path="asm.json",
            planner=PlannerConfig(task_source="vp", sam_extra_args=["--cache-size", "4"]),
        ),
        machine,
        tmp_path,
        ports=[20001, 20002, 20003, 20004],
    )
    assert [s.name for s in specs2] == ["policy", "vp_sam", "vp_vlm", "planner_sam"]
    assert ep2.planner_sam_port != ep2.vp_sam_port

    # Null controller -> 0 servers
    _, null_specs = build_server_plan(EvalConfig(name="n", controller="null"), machine, tmp_path, ports=[])
    assert null_specs == []


@pytest.mark.parametrize(
    "flags",
    [
        ["--controller", "vla"],
        ["--controller", "vla", "--policy", "mimic"],
        ["--controller", "planner", "--task-source", "vlm"],
        ["--controller", "planner", "--task-source", "vlm", "--monocular"],
        ["--controller", "planner", "--task-source", "vp"],
        ["--controller", "selector", "--selector", "asm.json"],
    ],
)
def test_no_fast_reaches_every_server_but_keeps_seeding(tmp_path, flags) -> None:
    machine = MachineConfig(default_ckpt="/ckpt.pt", mimic_checkpoints="/mimic")
    seed = [] if "mimic" in flags else ["--vlm-seed-offset", "3"]

    def commands(*extra):
        args = [f for f in flags if f != "--monocular"]
        cfg = _eval_config(build_parser().parse_args(["eval", "--name", "x", *args, *seed, *extra]))
        if "--monocular" in flags:
            cfg.planner.depth_completion = "monocular"
        cfg.validate()
        return {s.name: s.cmd for s in build_server_plan(cfg, machine, tmp_path)[1]}

    fast, plain = commands(), commands("--no-fast")
    assert fast.keys() == plain.keys()
    for name, cmd in fast.items():
        assert "--tf32" in cmd and not {"--tf32", "--compile"} & set(plain[name])
        if "vlm" in name:
            i = cmd.index("--seed-per-query")
            assert cmd[i - 2 : i + 3] == ["--attn", "sdpa", "--seed-per-query", "--compile", "--tf32"]
            assert plain[name][-3:] == ["--seed-per-query", "--seed-offset", "3"]
        # SAM answers one frame at a time, so it takes no batching options.
        assert ("--max-batch-size" in cmd) == ("sam" not in name and name != "depth")


def test_planner_speed_setting_does_not_reach_the_vp_servers(tmp_path) -> None:
    cfg = EvalConfig(name="x", controller="vla", policy=PolicyConfig(fast=False, ckpt_path="/ckpt.pt"))
    assert cfg.planner.fast
    assert not [s.name for s in build_server_plan(cfg, MachineConfig(), tmp_path)[1] if "--tf32" in s.cmd]


@pytest.mark.parametrize("controller", ["planner", "vla", "selector", "takeover", "null"])
def test_worker_builds_each_controller(monkeypatch, tmp_path, controller) -> None:
    from vpvla.controllers import PickAndPlaceController, TakeoverController
    from vpvla.sim.energy import NullController

    def fake(kind):
        return lambda *args, **kwargs: SimpleNamespace(kind=kind, args=args, kwargs=kwargs)

    for name in ("SAMClient", "VLMClient", "DepthClient", "MPlibPlanner", "VpvlaPolicyController"):
        monkeypatch.setattr(worker, name, fake(name))
    monkeypatch.setattr("vpvla.controllers.motion.RobotSpheres", fake("spheres"))
    monkeypatch.setattr(worker.TwoModelASM, "load", fake("asm"))
    cfg = EvalConfig(name="x", controller=controller)
    if controller in ("planner", "selector"):
        cfg.planner.task_source = "vlm"
    if controller == "selector":
        cfg.selector_path = "asm.json"
    if controller == "takeover":
        cfg.takeover_steps = (3, 9)
    cfg.validate()
    machine = MachineConfig(default_ckpt="weights/a.pt")
    endpoints, _ = build_server_plan(cfg, machine, tmp_path, socket_dir=tmp_path)
    built = worker.build_controller(cfg, endpoints, machine)

    kinds = {
        "planner": PickAndPlaceController,
        "selector": SelectorController,
        "takeover": TakeoverController,
        "null": NullController,
    }
    if controller != "vla":
        assert type(built) is kinds[controller]
    if cfg.needs_policy_server():
        policy = built if controller == "vla" else built.policy
        assert policy.kwargs["policy_ckpt_path"] == str(REPO_ROOT / "weights/a.pt")
        assert policy.kwargs["unix_socket"] == str(tmp_path / "policy.sock")


# Changed values for settings that take only certain ones. Other settings get a value of the same type.
CHANGED = {
    "suite": "novel",
    "tasks": ["PutCarrotOnPlateInScene-v0"],
    "instruction_set": "synonyms",
    "noise.depth": "harsh",
    "noise.rgb": "harsh",
    "noise.missing_depth": "target",
    "planner.task_source": "vlm",
    "planner.target_source": "sim",
    "planner.depth_completion": "target_plane",
    "policy.kind": "mimic",
    "policy.ckpt_path": "b.pt",
    "policy.action_instruction": "subtask",
    "policy.action_aggregation": "direct",
    "policy.mimic_execute": 3,
    "policy.mimic_action_steps": 3,
    "selector_path": "b.json",
    "subtask_prompt": "episode",
    "takeover_steps": (4, 5),
    "use_unix_sockets": False,
    "use_shm": False,
    "episode_steps": 7,
    "episode_range": (1, 2),
}
# The controllers receive these in every run but use them only under the condition in the table of readers, which
# the two tests called *_settings_matter_only_* check by running them.
USED_BY_CONTROLLER = (
    "escalate_margin",
    "subtask_prompt",
    "subtask_vla_max_steps",
    "vla_confidence_probe",
    "policy.handoff_first_look",
    "policy.sam_refresh_every",
    "planner.depth_completion",
    "planner.depth_completion_threshold",
)


def _settings() -> Iterator[str]:
    cfg = EvalConfig("x")
    for f in fields(cfg):
        if f.name in ("noise", "planner", "policy"):
            yield from (f"{f.name}.{sub.name}" for sub in fields(getattr(cfg, f.name)))
        elif f.name not in ("name", "controller", "layouts", "resume"):  # read by every run
            yield f.name


def _change(cfg: EvalConfig, name: str) -> EvalConfig:
    old, out = _setting(cfg, name), copy.deepcopy(cfg)
    if name == "mps":
        new: Any = not cfg.resolved_mps()
    elif name in CHANGED:
        new = CHANGED[name] if CHANGED[name] != old else _setting(EvalConfig("x"), name)
    elif isinstance(old, bool):
        new = not old
    else:
        new = old + {int: 1, float: 0.01, str: "-b", list: ["--b"]}[type(old)]
    part, _, field = name.rpartition(".")
    setattr(getattr(out, part) if part else out, field, new)
    return out


def _variants() -> Iterator[EvalConfig]:
    """Runs for every way in which the controller, policy and planner decide what is read."""
    policies = [
        PolicyConfig(fast=fast, **kind)
        for kind in ({}, {"kind": "mimic"}, {"kind": "mimic", "mimic_visual_prompts": True})
        for fast in (True, False)
    ]
    planners = [
        PlannerConfig(task_source=source, target_source=target, depth_completion=depth, sam_extra_args=args)
        for source, target, depth, args in product(
            ("rule", "vlm", "vp"), ("camera", "sim"), ("none", "monocular"), ([], ["--cache-size=4"])
        )
    ]
    base = EvalConfig("x", layouts=LayoutConfig.parse("iid16", 3))
    yield replace(base, noise=NoiseConfig(depth="realistic", rgb="same"), controller="vla")
    yield replace(base, tasks=["PutSpoonOnTableClothInScene-v0", "PutCarrotOnPlateInScene-v0"])
    for controller in ("null", "vla", "planner", "takeover", "selector"):
        cfg = replace(base, controller=controller)
        cfg.selector_path = "asm.json" if controller == "selector" else None
        cfg.takeover_steps = (3, 3) if controller == "takeover" else None
        for policy in policies if cfg.needs_policy_server() else [PolicyConfig()]:
            for planner in planners if cfg.needs_planner() else [PlannerConfig()]:
                options = [(False, False)]
                if controller == "selector" and policy.fast and not planner.sam_extra_args:
                    options += [(True, False), (False, True)]
                for escalate, per_move in options:
                    variant = copy.deepcopy(replace(cfg, policy=policy, planner=planner))
                    variant.escalate_on_failure, variant.per_subtask_routing = escalate, per_move
                    try:
                        variant.validate()
                    except ValueError:
                        continue
                    yield variant


@pytest.fixture
def launch(monkeypatch) -> Callable[[EvalConfig], str]:
    """Run the real job planning, server plan and worker, and return all that reaches a process or the simulator."""
    seen: list[Any] = []

    def record(kind: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            made = SimpleNamespace(kind=kind, args=args, kwargs=kwargs, calibration=None)
            seen.append(made)
            return made

        return call

    def describe(value: Any) -> Any:
        if isinstance(value, (worker.DepthNoise, worker.RGBNoise)) and not value.active:
            return "off"
        if isinstance(value, worker.MissingDepth) and value.mode == "none":
            return "off"
        return [type(value).__name__, vars(value)] if hasattr(value, "__dict__") else str(type(value))

    def episode(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return SimpleNamespace(success=True, steps=1, wall_seconds=0.0)

    def adapter(*args: Any, **kwargs: Any) -> Any:
        seen.append([args, kwargs])
        return SimpleNamespace(close=lambda: None)

    def running(specs: Any, machine: Any, env: dict[str, str]) -> Any:
        seen.append([[spec.cmd for spec in specs], env["CUDA_VISIBLE_DEVICES"], env.get("MPS")])
        return nullcontext()

    for module, names in (
        (worker, "SAMClient VLMClient DepthClient MPlibPlanner GPUEnergy"),
        (vpvla_policy, "RpcClient SAMClient VLMClient load_action_norm_stats"),
        (mimic_policy, "MimicRpcClient"),
    ):
        for name in names.split():
            monkeypatch.setattr(module, name, record(name))
    monkeypatch.setattr("vpvla.controllers.motion.RobotSpheres", record("spheres"))
    monkeypatch.setattr("vpvla.training.demos.DemoRecorder", record("demos"))
    monkeypatch.setattr(worker.TwoModelASM, "load", record("asm"))
    monkeypatch.setattr(worker, "SimplerAdapter", adapter)
    monkeypatch.setattr(worker, "evaluate_episode", episode)
    monkeypatch.setattr(worker, "ensure_headless_env", lambda: None)
    monkeypatch.setattr(servers, "running_servers", running)
    monkeypatch.setattr(servers, "mps_daemon", lambda machine, gpu, logs, env: nullcontext({**env, "MPS": "on"}))
    monkeypatch.setattr(servers, "make_socket_dir", lambda prefix: Path("/nonexistent"))
    monkeypatch.setattr(servers, "allocate_ports", lambda count: list(range(9000, 9000 + count)))
    machine = MachineConfig(default_ckpt="/a.pt", mimic_checkpoints="/mimic")

    def run(cfg: EvalConfig) -> str:
        seen.clear()
        shards = shard_work_items(plan_work_items(cfg), cfg.workers, spread_tasks=cfg.spread_tasks)
        seen.append([shards, orchestrator.child_env(machine, cfg.gpu, worker=True)["CUDA_VISIBLE_DEVICES"]])
        with servers.model_servers(cfg, machine, Path("/nonexistent")) as endpoints:
            job = {
                "config": cfg.to_dict(),
                "endpoints": endpoints.to_dict(),
                "machine": asdict(machine),
                "run_dir": "/nonexistent",
                "items": shards[0][:1],
            }
            try:
                worker.run_worker_job(json.loads(json.dumps(job)))
            except (AssertionError, ValueError) as exc:  # the worker refuses the change, so it has read the setting
                return repr(exc)
        return json.dumps(seen, default=describe)

    return run


def test_every_changed_setting_is_used_or_rejected(launch) -> None:
    for cfg in _variants():
        usual = launch(cfg)
        assert usual.startswith("[")
        for name in _settings():
            changed = _change(cfg, name)
            used = launch(changed) != usual
            assert used == cfg.reads(name) or (used and name in USED_BY_CONTROLLER), (name, cfg)
            try:
                changed.reject_ignored_settings()
                error = ""
            except ValueError as exc:
                error = str(exc)
            assert (f"{name}={_setting(changed, name)!r} (" in error) == (not cfg.reads(name)), (name, cfg)


def _play_selector(*, moves: int = 2, probe: bool = False, **options: Any) -> list[Any]:
    """Every call that a selector makes in six steps when it slightly prefers the policy and its planner fails."""
    calls: list[Any] = []

    def log(name: str, result: Any = None) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, [a for a in args if isinstance(a, (str, int, dict))], kwargs))
            return copy.deepcopy(result)

        return call

    steps = [MoveStep("spoon", "towel"), MoveStep("carrot", "plate")][:moves]
    look = {"plans": [{"success": True}], "features": {}}
    planner = SimpleNamespace(
        steps=steps,
        step_index=0,
        phase="",
        stats=look,
        runtime_failure="grasp missed",
        reset=log("planner.reset"),
        first_look=log("first_look", look),
        inspect_step=log("inspect_step", look),
        step=log("planner.step", StepAction.hold()),
        current_targets=lambda: (None, None),
        is_holding=lambda obs: False,
        finish_episode=log("planner.finish", {}),
    )
    policy = SimpleNamespace(
        reset=log("reset"),
        reset_for_subtask=log("reset_for_subtask"),
        reset_with_first_look=log("reset_with_first_look"),
        step=lambda obs: calls.append(obs.instruction) or StepAction.hold(),
        stats=dict,
        finish_episode=log("policy.finish", {}),
    )
    if probe:
        policy.probe_frame0_confidence = log("probe", {"vla_target_align": 1.0})
    asm = SimpleNamespace(decide=log("decide", {"choice": "vla", "p_planner": 0.5, "p_vla": 0.6}))
    selector = SelectorController(planner, policy, asm, **options)  # type: ignore[arg-type]
    selector.reset("PutSpoonOnTableClothInScene-v0/iid1/0", "tidy the table")
    for _ in range(6):
        selector.step(make_obs("tidy the table"))
    return [*calls, selector.finish_episode(False, {})]


@pytest.mark.parametrize(
    ("setting", "value", "ignored_with", "used_with"),
    [
        ("escalate_margin", 0.0, {}, {"escalate_on_failure": True}),
        ("subtask_prompt", "episode", {}, {"per_subtask_routing": True}),
        ("subtask_vla_max_steps", 1, {}, {"per_subtask_routing": True}),
        # A rule plan has one move, so there is no next one to route.
        ("subtask_vla_max_steps", 1, {"per_subtask_routing": True, "moves": 1}, {"per_subtask_routing": True}),
        ("handoff_first_look", False, {"per_subtask_routing": True}, {"moves": 1}),
        ("vla_confidence_probe", True, {"probe": False}, {"probe": True}),
    ],
)
def test_selector_settings_matter_only_with_their_option(setting, value, ignored_with, used_with) -> None:
    assert _play_selector(**ignored_with) == _play_selector(**ignored_with, **{setting: value})
    assert _play_selector(**used_with) != _play_selector(**used_with, **{setting: value})


def test_localizer_and_mimic_settings_matter_only_with_their_service() -> None:
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:20, 8:20] = True
    box = {"center": np.zeros(2), "center3": np.zeros(3), "top": 0.1, "bottom": 0.0}
    obs = make_obs(sim_truth=SimTruth(place_target=box))
    obs.camera.depth[8:14, 8:20] = 0.0
    seen: list[str] = []

    def segment(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append("sam")
        return {"masks": np.stack([mask]), "scores": np.array([0.9]), "boxes": np.array([[8.0, 8.0, 20.0, 20.0]])}

    sam = SimpleNamespace(segment=segment, segment_many=lambda *a, **k: [segment(), segment()])
    depth = SimpleNamespace(predict=lambda image: np.full(image.shape[:2], 2.0, dtype=np.float32))

    def locate(**options: Any) -> str:
        features: dict[str, Any] = {}
        localizer = ObjectLocalizer(sam, **options)
        return repr((localizer.locate(obs, CameraView(obs.camera), "towel", "place", features_out=features), features))

    assert locate(depth_completion_threshold=0.01) == locate(depth_completion_threshold=0.9)
    assert locate(depth_client=depth, depth_completion_threshold=0.01) != locate(
        depth_client=depth, depth_completion_threshold=0.9
    )
    assert locate(target_source="sim") == locate(target_source="sim", target_plane=True, depth_client=depth)
    assert len({locate(), locate(target_plane=True), locate(depth_client=depth, depth_completion_threshold=0.9)}) == 3

    def detections(every: int, detector: Any) -> int:
        answer = {"world_vector": np.zeros(3), "rot_axangle": np.zeros(3), "gripper": [1.0], "terminate_episode": [0.0]}
        client = SimpleNamespace(reset_session=print, end_session=print, step_session=lambda *args: answer)
        policy = MimicPolicyController(client, sam_client=detector, sam_refresh_every=every)  # type: ignore[arg-type]
        seen.clear()
        for _ in range(4):
            policy.step(make_obs())
        return len(seen)

    assert detections(1, None) == detections(4, None) == 0 and detections(1, sam) > detections(4, sam)
    assert not hasattr(MimicPolicyController, "probe_frame0_confidence")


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
    assert "spread_tasks" not in EvalConfig(name="legacy").to_dict()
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
