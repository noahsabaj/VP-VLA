"""Tests for vpvla.runner: Landlock GPU guard, server planning, port allocation, and orchestrator."""

from __future__ import annotations

import pytest

from vpvla.config import EvalConfig, LayoutConfig, MachineConfig, PlannerConfig, PolicyConfig
from vpvla.runner import allocate_ports, build_server_plan, plan_work_items, run_eval, shard_work_items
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
