"""Tests for vpvla.training (demos, rewordings, LeRobot & mimic exporters, finetune) and vpvla CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vpvla.__main__ import main as cli_main
from vpvla.config import MachineConfig
from vpvla.controllers.base import GRIPPER_CLOSED, GRIPPER_OPEN, StepAction
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest
from vpvla.training import (
    DemoRecorder,
    FinetuneConfig,
    action_from_label,
    build_finetune_command,
    discover_demos,
    export_lerobot,
    export_mimic,
    filter_demos,
    label_from_action,
    launch_finetune,
    summarize_demos,
)
from vpvla.training.export_mimic import HEIGHT, WIDTH, episode_tensors, gripper_state_series, load_embeddings
from vpvla.training.rewordings import FAMILIES, REWORDINGS, TEST_INSTRUCTIONS, exclusions


def _record_sample_demo(
    root: Path, key: str, *, success: bool = True, steps: int = 5, with_fingers: bool = True
) -> Path:
    rec = DemoRecorder(root, write_video=lambda path, frames, fps: Path(path).write_bytes(b"mp4"))
    rec.start(
        key,
        env_name="PutSpoonOnTableClothInScene-v0",
        objects=["bridge_spoon_generated_modified", "table_cloth_generated_shorter"],
        goals=[[0, 1]],
    )
    ee_pose = np.array([0.2, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for t in range(steps):
        grip = GRIPPER_CLOSED if 1 <= t <= 3 else GRIPPER_OPEN
        act = StepAction(world_vector=np.array([0.01, 0.0, 0.0]), rot_axangle=np.zeros(3), gripper=grip)
        img = np.full((16, 16, 3), t * 20, dtype=np.uint8)
        omap = np.zeros((16, 16), dtype=np.uint8)
        omap[2:6, 2:6] = 1
        omap[8:12, 8:12] = 2
        oxyz = np.array([[0.2 + 0.01 * t, 0.0, 0.02], [0.2, 0.1, 0.0]], dtype=np.float32)
        fingers = np.array([0.025, 0.025], dtype=np.float32) if with_fingers else None
        rec.add(img, ee_pose, act, "put the spoon on the towel", fingers=fingers, object_map=omap, object_xyz=oxyz)
    return rec.finish(success)


def test_action_label_roundtrip_and_demo_discovery(tmp_path) -> None:
    act = StepAction(
        world_vector=np.array([0.02, -0.01, 0.03]), rot_axangle=np.array([0.05, -0.04, 0.1]), gripper=GRIPPER_CLOSED
    )
    lbl = label_from_action(act)
    rt = action_from_label(lbl)
    np.testing.assert_allclose(rt.world_vector, act.world_vector, atol=1e-12)
    np.testing.assert_allclose(rt.rot_axangle, act.rot_axangle, atol=1e-6)
    assert rt.gripper == act.gripper

    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/1", success=False)
    entries = discover_demos([tmp_path / "demos"])
    assert len(entries) == 2
    kept, skipped = filter_demos(entries, success_only=True, whole_only=True)
    assert len(kept) == 1 and skipped == {"not successful": 1}
    assert "PutSpoonOnTableClothInScene-v0" in "\n".join(summarize_demos(entries))


def test_rewordings_pass_exclusion_check() -> None:
    for task, by_family in REWORDINGS.items():
        assert set(by_family) == set(FAMILIES)
        for family, phrases in by_family.items():
            assert len(phrases) == 8
            for phrase in phrases:
                assert exclusions(phrase) == [], f"{task}/{family}: {phrase!r} violated exclusions"
    for test_inst in TEST_INSTRUCTIONS:
        assert exclusions(test_inst), f"test instruction {test_inst!r} should be excluded"


def test_export_lerobot_with_visual_prompts_and_rewording(tmp_path) -> None:
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    entries = discover_demos([tmp_path / "demos"])
    written_pq: list[Path] = []

    def fake_pq(path: Path, states, actions, episode, first_index, task_index) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"parquet")
        written_pq.append(path)

    out_dir = tmp_path / "lerobot_ds"
    vp_dir = tmp_path / "vp_root"
    summary = export_lerobot(
        entries, out_dir, stats="data", visual_prompts_dir=vp_dir, reword=True, parquet_writer=fake_pq
    )
    assert summary["episodes"] == 1 + len(FAMILIES)
    assert len(written_pq) == 1 + len(FAMILIES)
    assert (out_dir / "meta" / "info.json").is_file()
    assert (out_dir / "meta" / "stats_gr00t.json").is_file()
    assert (vp_dir / "lerobot_ds" / "chunk-000" / "episode_000000.npz").is_file()


def test_export_mimic_measured_fingers_and_embedding_cache(tmp_path) -> None:
    _record_sample_demo(
        tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True, steps=4, with_fingers=True
    )
    _record_sample_demo(
        tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/1", success=True, steps=4, with_fingers=False
    )
    entries = discover_demos([tmp_path / "demos"])

    with np.load(entries[0].folder / "episode.npz") as f:
        arr0 = {k: f[k] for k in f.files}
    opening, source = gripper_state_series(arr0)
    assert source == "measured" and np.all((opening >= 0.0) & (opening <= 1.0))

    frames = np.zeros((4, HEIGHT, WIDTH, 3), dtype=np.uint8)
    emb = np.ones((1, 512, 1024), dtype=np.float32)
    tensors, _ = episode_tensors(frames, arr0, "put the spoon on the towel", emb)
    assert tensors["eef_pose_lowdim"].shape == (4, 4, 4)
    assert tensors["language_embedding"].shape == (1, 512, 1024)

    out_dir = tmp_path / "mimic_out"
    emb_file = tmp_path / "t5_cache.npz"
    saved_files: list[str] = []
    encode_calls = 0

    def fake_encode(text: str) -> np.ndarray:
        nonlocal encode_calls
        encode_calls += 1
        return np.zeros((1, 512, 1024), dtype=np.float32)

    report = export_mimic(
        entries,
        out_dir,
        emb_file,
        make_encoder=lambda: fake_encode,
        frames_reader=lambda _: frames,
        saver=lambda data, path: saved_files.append(path),
    )
    assert report["written"] == 2
    assert encode_calls == 1  # same instruction encoded once & cached
    assert report["gripper_state"] == {"measured": 1, "command": 1}
    assert "put the spoon on the towel" in load_embeddings(emb_file)

    with pytest.raises(ValueError, match="must lie outside"):
        export_mimic(entries, out_dir, out_dir / "inside.npz", saver=lambda d, p: None)


def test_finetune_command_and_cli_subcommands(tmp_path, capsys) -> None:
    machine = MachineConfig(starvla_python="/envs/starVLA/bin/python", runs_dir=str(tmp_path))
    ft_cfg = FinetuneConfig(
        run_id="ft_test",
        data_mix="vla_p",
        data_root=str(tmp_path / "data"),
        vp_dir=str(tmp_path / "vp"),
        ckpt=str(tmp_path / "run" / "checkpoints" / "step.pt"),
        run_root=str(tmp_path / "out_runs"),
    )
    cmd, run_dir, datasets = build_finetune_command(ft_cfg, machine)
    assert datasets == ["planner_demos"]
    assert "--datasets.vla_data.data_mix" in cmd
    assert launch_finetune(ft_cfg, machine, dry_run=True) == run_dir

    with pytest.raises(ValueError, match="multiple of save_interval"):
        build_finetune_command(FinetuneConfig("x", "vla_p", "/d", "/v", max_steps=100, save_interval=30), machine)

    # CLI smoke tests: eval --dry-run, summarize, compare
    cli_main(
        ["eval", "--name", "smoke", "--controller", "planner", "--layouts", "iid16", "--episodes", "2", "--dry-run"]
    )
    assert "DRY RUN: smoke" in capsys.readouterr().out

    r1, r2 = tmp_path / "r1", tmp_path / "r2"
    for rdir, ok in ((r1, True), (r2, False)):
        write_manifest(rdir, RunManifest(run_name=rdir.name, config={"controller": "planner"}))
        for i in range(4):
            append_episode(
                rdir,
                EpisodeRecord(
                    episode_key=f"PutSpoonOnTableClothInScene-v0/e16/{i}",
                    task="PutSpoonOnTableClothInScene-v0",
                    episode_id=i,
                    layout_seed=16,
                    layout_per_episode=True,
                    instruction="put spoon on towel",
                    success=ok,
                    steps=10,
                    wall_seconds=1.0,
                ),
            )
    cli_main(["summarize", str(r1)])
    assert "4/4 (100.0%)" in capsys.readouterr().out
    cli_main(["compare", str(r1), str(r2)])
    assert "+100.0 pp" in capsys.readouterr().out

    _record_sample_demo(tmp_path / "cli_demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    cli_main(["demos", "inspect", str(tmp_path / "cli_demos")])
    assert "1 recorded demonstrations" in capsys.readouterr().out
    assert json.dumps({"ok": True})
