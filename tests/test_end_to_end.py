"""Run `python -m vpvla eval` for real: orchestrator, model servers, worker, adapter, controllers, RPC and records.

Only third-party packages are replaced, by the stand-ins in tests/stubs: the simulator, MPlib, SAM 3, transformers and
mimic-video. Each configured interpreter sees only the stand-ins of its own environment, as on the lab host. The code
under test is a copy, so an edit during the test changes nothing.

Each run is compared with tests/golden/<run>.json and .npz. Executed actions may differ by ACTION_TOLERANCE and other
floating-point values by TOLERANCE. Everything else must be equal. After an intended change of behavior, write the
golden files again from the repository's root and review their diff:

    python -m tests.test_end_to_end [RUN ...]
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vpvla.services.mimic_video import ACTION_ITERATION, EXPERIMENT, VIDEO_MODEL

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
# Absolute, in meters and radians, where a control step moves the hand by up to 3e-2. Runs repeat exactly on one
# machine. Another OpenBLAS kernel changes actions and records by less than 3e-7. Between CPU families OpenCV may round
# a blended pixel of the policy's picture the other way, which was simulated and moved the hand by up to 5e-5.
ACTION_TOLERANCE = 2e-4
# For the other floating-point values, relative above 1.
TOLERANCE = 5e-5
TIMEOUT = 240
PARALLEL_RUNS = 3
# The stand-ins that each configured interpreter can import.
ENVIRONMENTS = {"simpler": "simulator", "starvla": "qwen", "vlm": "qwen", "sam31": "sam31", "mimic": "mimic"}
TIMING_FIELDS = {"time", "seconds", "cpu_seconds", "wall_seconds", "controller_seconds", "controller_cpu_seconds"}

PLANNER_EXPERIMENT = "w2a_bridge_planner"
TWO_MOVES, CARROT, REASONING = "TwoStepSpoonAndCarrot-v0", "PutCarrotOnPlateInScene-v0", "NovelNotOrangeOnTowel-v0"
SAM = {"sam_extra_args": ["--checkpoint", "models/sam/detector.pt"]}
SELECTOR = {"controller": "selector", "selector_path": "models/selector.json", "episode_steps": 115}


def layouts(seed: int, episodes: int = 2) -> dict[str, Any]:
    return {"mode": "iid", "seed": seed, "episodes": episodes}


# Settings away from their defaults are ones that recorded studies used.
RUNS: dict[str, dict[str, Any]] = {
    "planner_rule": {
        "controller": "planner",
        "tasks": ["NovelEggplantOnPlate-v0", TWO_MOVES],
        "layouts": layouts(5),
        "planner": {"planning_time": 0.75, "use_screw_precheck": False, **SAM},
        "workers": 2,
        "gpu": 1,
    },
    "planner_vlm": {
        "controller": "planner",
        "tasks": ["CarrotOnNearPlate-v0", TWO_MOVES, REASONING],
        "layouts": layouts(5, 1),
        "planner": {"task_source": "vlm", **SAM},
        "workers": 1,
    },
    # The detector is unsure about cubes, the second move puts a cube on the one that was moved, and the farther of the
    # two plates scores lower.
    "planner_stack": {
        "controller": "planner",
        "tasks": ["NovelStackOnPlate-v0", "CarrotOnFarPlate-v0"],
        "layouts": layouts(16, 3),
        "episode_range": [1, 3],
        "planner": {"task_source": "vlm", **SAM},
        "workers": 1,
    },
    # Grasps that need another try in several moves, some of them where the missed cube went, and moves without a
    # straight path or without any path.
    "planner_three_moves": {
        "controller": "planner",
        "tasks": ["NovelThreeStep-v0", "NovelStackOnPlate-v0"],
        "layouts": layouts(17, 9),
        "episode_range": [6, 9],
        "noise": {"depth": "harsh"},
        "planner": {"task_source": "vlm", **SAM},
        "workers": 1,
    },
    "vpvla": {
        "controller": "vla",
        "tasks": [CARROT, TWO_MOVES],
        "layouts": {"mode": "paper", "episodes": 2},
        "policy": {**SAM},
        "episode_steps": 80,
        "workers": 1,
        "gpu": 2,
    },
    "mimic": {
        "controller": "vla",
        "tasks": [CARROT, TWO_MOVES],
        "layouts": {"mode": "paper", "episodes": 2},
        "policy": {"kind": "mimic", "mimic_action_steps": 10, "mimic_execute": 4},
        "episode_steps": 80,
        "workers": 1,
    },
    "selector_episode": {
        **SELECTOR,
        "tasks": [CARROT, TWO_MOVES, REASONING],
        "layouts": layouts(28),
        "planner": {"task_source": "vlm"},
        "policy": {"ckpt_path": "models/tuned/checkpoints/steps_1_pytorch_model.pt", "action_stride": 2, **SAM},
        "workers": 1,
    },
    "selector_moves": {
        **SELECTOR,
        "selector_path": "models/per_move.json",
        "tasks": ["ClutteredSpoonOnTowel-v0", TWO_MOVES],
        "layouts": layouts(22),
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 3, "sam_refresh_every": 2, "action_aggregation": "aligned", **SAM},
        "per_subtask_routing": True,
        "workers": 1,
    },
    # The policy makes both moves. In one episode it misses the first object until its steps run out, and the planner
    # finds no path for the second.
    "selector_moves_noise": {
        **SELECTOR,
        "selector_path": "models/trusting.json",
        "tasks": [TWO_MOVES],
        "layouts": layouts(22, 72),
        "episode_range": [70, 72],
        "noise": {"depth": "harsh"},
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 3, "sam_refresh_every": 2, "action_aggregation": "aligned", **SAM},
        "per_subtask_routing": True,
        "workers": 1,
    },
    # The planner fails after a missed grasp or without a path, and the policy finishes the move with an empty gripper.
    "selector_handover": {
        **SELECTOR,
        "tasks": ["ClutteredSpoonOnTowel-v0", TWO_MOVES],
        "layouts": layouts(22, 4),
        "noise": {"depth": "harsh"},
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 3, "sam_refresh_every": 2, "action_aggregation": "aligned", **SAM},
        "per_subtask_routing": True,
        "workers": 1,
    },
    # The planner cannot find the target with the object in its gripper, and the policy places it.
    "selector_handover_holding": {
        **SELECTOR,
        "tasks": ["ClutteredSpoonOnTowel-v0", TWO_MOVES],
        "layouts": layouts(22, 4),
        "noise": {"missing_depth": "target"},
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 3, "sam_refresh_every": 2, "action_aggregation": "aligned", **SAM},
        "per_subtask_routing": True,
        "workers": 1,
    },
    "depth_noise": {
        "controller": "planner",
        "tasks": ["NovelEggplantOnPlate-v0", TWO_MOVES],
        "layouts": layouts(7, 10),
        "episode_range": [7, 9],
        "noise": {"depth": "harsh", "missing_depth": "target"},
        "planner": {"depth_completion": "monocular", **SAM},
        "workers": 1,
    },
    "depth_partial": {
        "controller": "planner",
        "tasks": ["NovelEggplantOnPlate-v0"],
        "layouts": layouts(5),
        "noise": {"missing_depth": "target_mixed_80"},
        "planner": {"depth_completion": "monocular", **SAM},
        "workers": 1,
    },
    "second_view": {
        "controller": "planner",
        "tasks": ["NovelEggplantOnPlate-v0", TWO_MOVES],
        "layouts": layouts(5),
        "noise": {"missing_depth": "target_mixed_80"},
        "planner": {"task_source": "vlm", "depth_completion": "second_shared", **SAM},
        "workers": 1,
    },
    "second_view_clear": {
        "controller": "planner",
        "tasks": ["NovelEggplantOnPlate-v0"],
        "layouts": layouts(5),
        "noise": {"missing_depth": "target_mixed_80"},
        "planner": {"depth_completion": "second_view", **SAM},
        "workers": 1,
    },
    # The stand-in simulator lets both workers of these two runs step together, so their requests overlap.
    "policy_workers": {
        "controller": "vla",
        "tasks": [CARROT],
        "layouts": layouts(28, 4),
        "instruction_set": "synonyms",
        "policy": {
            "ckpt_path": "models/narrow/checkpoints/steps_1_pytorch_model.pt",
            "action_stride": 2,
            "action_aggregation": "gripper",
            **SAM,
        },
        "episode_steps": 60,
        "save_videos": False,
        "workers": 2,
    },
    "mimic_workers": {
        "controller": "vla",
        "tasks": [CARROT, TWO_MOVES],
        "layouts": {"mode": "paper", "episodes": 2},
        "policy": {"kind": "mimic", "policy_extra_args": ["--experiment", PLANNER_EXPERIMENT]},
        "episode_steps": 80,
        "workers": 2,
    },
    # The policy starts without the plan, and earlier outcomes of a request replace the model of the policy.
    "selector_calibrated": {
        **SELECTOR,
        "selector_path": "models/calibrated.json",
        "tasks": [CARROT, "ClutteredSpoonOnTowel-v0", TWO_MOVES],
        "layouts": layouts(28),
        "noise": {"missing_depth": "target"},
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 4, "action_aggregation": "direct", "handoff_first_look": False, **SAM},
        "workers": 1,
    },
    "selector_whole_prompt": {
        **SELECTOR,
        "selector_path": "models/per_task.json",
        "tasks": ["ClutteredSpoonOnTowel-v0", TWO_MOVES],
        "layouts": layouts(22),
        "planner": {"task_source": "vlm"},
        "policy": {"action_stride": 2, **SAM},
        "per_subtask_routing": True,
        "subtask_prompt": "episode",
        "workers": 1,
    },
    # The test stops this run in its second episode and finishes it with --resume. Its golden files are written
    # without the interruption, and hold only what both ways have in common.
    "interrupted": {
        "controller": "planner",
        "tasks": ["ClutteredCarrotOnPlate-v0", TWO_MOVES],
        "layouts": layouts(5),
        "noise": {"missing_depth": "target_mixed_80"},
        "planner": {"depth_completion": "target_plane", **SAM},
        "workers": 1,
    },
}
INTERRUPTED_SECTIONS = ("inputs", "processes", "episodes", "gripper")


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def write_script(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o755)
    return str(path)


def label(text: str) -> Any:
    import torch

    return torch.tensor([*text.encode().ljust(32, b"\0")], dtype=torch.uint8)


def write_policy(folder: Path, name: str, low: float, high: float, base_vlm: Path, *, turn: float = 0.05) -> Path:
    """A QwenOFT checkpoint whose real action head passes on the actions that the stand-in backbone encodes.

    `low` and `high` are the meters that a normalized motion of -1 and 1 stands for, and `turn` the radians for 1.
    """
    import torch

    sines = 1.25 * torch.eye(7, 28)  # HEAD_RANGE of the stand-in
    backbone = "qwen_vl_interface.model."
    state = {
        backbone + "scale": torch.tensor([2 / (high - low)]),
        backbone + "shift": torch.tensor([(low + high) / (low - high)]),
        backbone + "label": label(name),
    }
    head = "action_model.model."
    for layer, size in (("layer_norm1", 28), ("layer_norm2", 56)):
        state |= {f"{head}{layer}.weight": torch.ones(size), f"{head}{layer}.bias": torch.zeros(size)}
    # The first layer keeps every value positive for its ReLU, and the second norm removes that shift again.
    state[head + "fc1.weight"] = torch.cat([torch.eye(28), -torch.eye(28)]) / 4
    state[head + "fc1.bias"] = torch.ones(56)
    state[head + "fc2.weight"] = torch.cat([sines, torch.zeros(7, 28)], dim=1) / 2**0.5
    state[head + "fc2.bias"] = torch.zeros(7)
    for block in range(2):
        prefix = f"{head}mlp_resnet_blocks.{block}.ffn."
        state |= {prefix + "0.weight": torch.ones(56), prefix + "0.bias": torch.zeros(56)}
        state |= {prefix + "1.weight": torch.zeros(56, 56), prefix + "1.bias": torch.zeros(56)}
    checkpoint = folder / "checkpoints" / "steps_1_pytorch_model.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(state, checkpoint)
    head_config = {"action_dim": 7, "future_action_window_size": 7, "past_action_window_size": 0}
    pictures = {
        "image_size": [224, 224],
        "feed_both_images": True,
        "target_object_prompt_type": "crosshair",
        "target_location_prompt_type": "box",
    }
    config = {
        "framework": {"name": "QwenOFT", "qwenvl": {"base_vlm": str(base_vlm)}, "action_model": head_config},
        "datasets": {"vla_data": pictures},
        "trainer": {},
    }
    write_json(folder / "config.yaml", config)  # JSON is YAML

    def statistics(low: float, high: float) -> dict[str, Any]:
        q01, q99 = [low] * 3 + [-turn] * 3 + [0.0], [high] * 3 + [turn] * 3 + [1.0]
        return {"action": {"q01": q01, "q99": q99, "mask": [True] * 6 + [False]}}

    # Another dataset comes first, as in a checkpoint that was trained on a mixture.
    datasets = {"oxe_rt1": statistics(-0.1, 0.1), "oxe_bridge": statistics(low, high)}
    write_json(folder / "dataset_statistics.json", datasets)
    return checkpoint


class Lab:
    """A host with one interpreter per environment, model files, a simulator folder and a copy of the code."""

    def __init__(self, root: Path, temporary: Path, *, follow_golden: bool = True) -> None:
        import torch

        self.root, self.repo = root.resolve(), root.resolve() / "repo"
        self.follow_golden = follow_golden
        self.temporary = temporary  # short, because the paths of Unix sockets are limited to about 100 characters
        for package in ("vpvla", "starVLA"):
            shutil.copytree(ROOT / package, self.repo / package, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "tests" / "stubs", self.root / "stubs", ignore=shutil.ignore_patterns("__pycache__"))
        pythons = {
            f"{name}_python": write_script(
                self.root / "envs" / name / "python",
                f"E2E_ENVIRONMENT={name} PYTHONPATH=$PYTHONPATH:{self.root}/stubs/{stub}:{self.root}/stubs/shared "
                f'exec {sys.executable} "$@"',
            )
            for name, stub in ENVIRONMENTS.items()
        }
        write_script(self.root / "bin" / "nvidia-smi", 'for gpu; do :; done; echo "GPU-$gpu"')
        write_script(
            self.root / "bin" / "nvidia-cuda-mps-control",
            'if [ "$1" = -d ]; then what="start $CUDA_VISIBLE_DEVICES"; else read -r what; fi\n'
            'echo "$CUDA_MPS_PIPE_DIRECTORY $what" >> "$E2E_TRACE/mps.log"',
        )

        simulator = self.root / "SimplerEnv" / "ManiSkill2_real2sim"
        for name in (
            "data/real_inpainting/bridge_real_eval_1.png",
            "mani_skill2_real2sim/assets/descriptions/widowx_description/wx250s.urdf",
        ):
            (simulator / name).parent.mkdir(parents=True)
            (simulator / name).touch()

        vlm = self.repo / "playground" / "Pretrained_models" / "Qwen3-VL-4B-Instruct"
        write_json(vlm / "config.json", {"_name_or_path": "Qwen3-VL-4B-Instruct"})
        models = self.repo / "models"
        base = models / "Qwen3-VL-policy-base"
        write_json(base / "config.json", {"_name_or_path": base.name})
        checkpoint = write_policy(models / "policy", "VP-VLA", -0.03, 0.036, base)
        write_policy(models / "tuned", "VP-VLA tuned", -0.06, 0.05, base)
        # The client must clip these motions, and the turns are large enough to tell Euler angles from an axis angle.
        write_policy(models / "narrow", "VP-VLA narrow", -0.028, 0.026, base, turn=0.5)
        # The colors of the spoon, towel, carrot, plate, eggplant, green and yellow cube, as in fakeworld/view.py
        colors = [[90, 110, 230], [60, 180, 200], [230, 170, 60], [240, 240, 235], [130, 60, 170]]
        colors += [[80, 150, 95], [235, 225, 70]]
        detector = {"detector.colors": torch.tensor(colors).float(), "detector.label": label("SAM 3.1 detector")}
        (models / "sam").mkdir()
        torch.save({"model": detector}, models / "sam" / "detector.pt")
        mimic = models / "mimic"
        for name, text in (
            (f"video_backbone/{VIDEO_MODEL}.pt", "video backbone"),
            (f"action_decoder/{EXPERIMENT}_{ACTION_ITERATION}.pt", "action decoder"),
            (f"action_decoder/{PLANNER_EXPERIMENT}_{ACTION_ITERATION}.pt", "action decoder of planner data"),
        ):
            (mimic / name).parent.mkdir(parents=True, exist_ok=True)
            (mimic / name).write_text(text)
        write_json(mimic / "dataset_statistics" / "bridge.json", {"gain": 0.9})

        weights = {"mean": [0.0, 0.0], "std": [1.0, 1.0]}
        selector = {
            "rule": "two-model",
            "planner": {"features": ["plan_ok", "plan_path_ratio"], "tasks": [], **weights, "w": [2.0, -0.5], "b": 0.0},
            # The policy cannot turn its hand.
            "vla": {"features": ["grasp_turn_rad", "grasp_reach_m"], "tasks": [], **weights, "w": [-4.0, 1.0], "b": 3.0},
        }
        write_json(models / "selector.json", selector)
        # Per-move routing tries the planner first unless the policy looks better by more than 0.25.
        cautious = {**selector, "planner": {**selector["planner"], "b": -1.0}}
        write_json(models / "per_move.json", cautious)
        # Also trusts the policy with objects that it cannot grasp.
        write_json(models / "trusting.json", {**cautious, "vla": {**selector["vla"], "b": 9.0}})
        calibration = {"mode": "request", "observations": {"put carrot on plate": [0, 1, 0]}}
        support = {"commands": ["put the spoon on the towel"], "pairs": [["carrot", "plate"]]}
        rule = {"rule": "calibrated-two-model", "calibration": calibration, "support": support}
        write_json(models / "calibrated.json", {**selector, **rule})
        tasks = {"tasks": [TWO_MOVES, "ClutteredSpoonOnTowel-v0"], "mean": [0.0] * 4, "std": [1.0] * 4}
        for name, weights in (("planner", [2.0, -0.5, 0.0, -3.0]), ("vla", [-4.0, 1.0, 0.0, 1.0])):
            cautious[name] = {**cautious[name], **tasks, "w": weights}
        write_json(models / "per_task.json", cautious)

        machine = {
            **pythons,
            "simplerenv_path": str(self.root / "SimplerEnv"),
            "mimic_checkpoints": str(mimic),
            "runs_dir": str(self.root / "runs"),
            "default_ckpt": str(checkpoint),
        }
        self.machine = write_json(self.root / "machine.json", machine)

    def start(self, name: str, *options: str) -> subprocess.Popen[bytes]:
        trace = self.root / "traces" / name
        trace.mkdir(parents=True, exist_ok=True)
        (self.temporary / name).mkdir(exist_ok=True)
        for key, actions in load_golden(name)[1].items() if self.follow_golden else ():
            task, _, episode = key.split("/")
            actions.tofile(trace / f"{task.split('-')[0]}.{episode}.golden")
        config = write_json(self.root / "configs" / f"{name}.json", {"name": name, **RUNS[name]})
        env = {key: os.environ[key] for key in ("LANG", "LC_ALL", "LD_LIBRARY_PATH") if key in os.environ}
        env |= {
            "PATH": f"{self.root / 'bin'}:/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.temporary / name),
            "E2E_TRACE": str(trace),
            "E2E_WORKERS": str(RUNS[name]["workers"]),
            "E2E_ACTION_TOLERANCE": str(ACTION_TOLERANCE),
            "HF_HUB_OFFLINE": "1",  # a missing model must fail here and never be downloaded
            "TORCHDYNAMO_DISABLE": "1",  # torch.compile would need a C compiler
            **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"),
        }
        command = [sys.executable, "-m", "vpvla", "eval", "--config", config, "--machine-config", self.machine]
        with (trace / "eval.log").open("a") as log:
            return subprocess.Popen(
                [*command, *options], cwd=self.repo, env=env, stdout=log, stderr=log, start_new_session=True
            )

    def evaluate(self, name: str, *, interrupt: bool = False) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Run one evaluation, check that it stopped all its processes, and return its trace and executed actions."""
        options = []
        if interrupt:
            self._interrupt(name)
            options = ["--resume"]
        with running(self.start(name, *options), self.temporary / name) as process:
            if code := process.wait(TIMEOUT):
                raise RuntimeError(f"{name} exited with {code}\n{self._logs(name)}")
            self._check_cleanup(name)
        return self._collect(name)

    def _interrupt(self, name: str) -> None:
        """Stop a run in the middle of its second episode, where the simulator waits for the test."""
        trace = self.root / "traces" / name
        trace.mkdir(parents=True)
        (trace / "pause").write_text(f"{RUNS[name]['tasks'][0].split('-')[0]}.1")
        with running(self.start(name), self.temporary / name) as process:
            deadline = time.monotonic() + TIMEOUT
            while not (trace / "paused").exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{name} did not reach its second episode\n{self._logs(name)}")
                time.sleep(0.05)
            process.terminate()
            assert process.wait(TIMEOUT) == -signal.SIGTERM
            self._check_cleanup(name)
        assert len((self.root / "runs" / name / "episodes.jsonl").read_text().splitlines()) == 1
        for path in trace.glob("*.jsonl"):
            path.unlink()

    def _check_cleanup(self, name: str) -> None:
        """An evaluation that has ended leaves no process and no temporary file.

        Each child leads a process group. The trace files are named after the leaders, and the arguments of every
        child name the socket folder or the run folder.
        """
        groups = {path.stem for path in (self.root / "traces" / name).glob("*.jsonl")}
        folders = (f"{self.temporary}/{name}/", f"{self.root}/runs/{name}/")
        deadline = time.monotonic() + 10
        while left := [
            line
            for line in subprocess.check_output(["ps", "-Awwo", "pgid=,args="], text=True).splitlines()
            if line.split()[0] in groups or any(folder in line for folder in folders)
        ]:
            assert time.monotonic() < deadline, f"{name} left processes behind: {left}"
            time.sleep(0.05)
        left = [path.name for path in (self.temporary / name).glob("vpvla_*")]  # torch.compile also leaves some
        assert not left, f"{name} left temporary files behind: {left}"

    def _logs(self, name: str) -> str:
        logs = [self.root / "traces" / name / "eval.log", *(self.root / "runs" / name).glob("logs/*/*.log")]
        return "\n".join(f"== {log.name}\n" + "\n".join(log.read_text().splitlines()[-25:]) for log in logs)

    def _events(self, name: str) -> list[list[dict[str, Any]]]:
        """The traced events of each process. All of them ran the copied code."""
        events = []
        for path in sorted((self.root / "traces" / name).glob("*.jsonl")):
            start, *rest = map(json.loads, path.read_text(encoding="utf-8").splitlines())
            assert Path(start.pop("file")).is_relative_to(self.repo)
            events.append([start, *rest])
        return events

    def _collect(self, name: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        run_dir, events = self.root / "runs" / name, self._events(name)
        processes, calls, pipes, batched = [], {}, set(), set()
        for start, *rest in events:
            pipes |= {start["mps"]} - {None}
            start["mps"] = start["mps"] is not None
            loaded = [event for event in rest if event["event"] in ("load", "to")]
            processes.append({**start, **({"loaded": loaded} if loaded else {})})
            batches = [event for event in rest if event["event"] == "batch"]
            batched |= {start["module"]} if batches else set()
            calls.setdefault(start["module"], []).extend(e for e in rest if e not in loaded and e not in batches)
        inputs = json.loads((run_dir / "run.json").read_text())["provenance"]["inputs"]
        records = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
        actions = {}
        for record in records:
            file = self.root / "traces" / name / f"{record['task'].split('-')[0]}.{record['episode_id']}.f32"
            actions[record["episode_key"]] = np.fromfile(file, dtype=np.float32).reshape(-1, 7)
        found = {
            "inputs": {key: self._relative(value) for key, value in sorted(inputs.items())},
            "processes": sorted(processes, key=json.dumps),
            **self._mps_daemon(name, pipes),
            **({"batched": sorted(batched)} if batched else {}),
            "calls": {module: counted(events) for module, events in sorted(calls.items())},
            "episodes": {r["episode_key"]: without_timing(r) for r in sorted(records, key=lambda r: r["episode_key"])},
            "gripper": {key: gripper_changes(actions[key]) for key in sorted(actions)},
        }
        if name == "interrupted":
            found = {key: found[key] for key in INTERRUPTED_SECTIONS}
        return found, actions

    def _mps_daemon(self, name: str, clients: set[str]) -> dict[str, Any]:
        """What the MPS daemon was told. Its clients and every command use one folder."""
        log = self.root / "traces" / name / "mps.log"
        commands = [line.split(" ", 1) for line in log.read_text().splitlines()] if log.exists() else []
        assert clients == {folder for folder, _ in commands}
        return {"mps_daemon": [command for _, command in commands]} if commands else {}

    def _relative(self, value: dict[str, Any]) -> str:
        if "path" not in value:
            return value["model_id"]
        path = Path(value["path"])
        assert value["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), path
        return str(path.relative_to(self.repo))


def counted(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Equal events with their number. Parallel workers mix the order, so the text decides it."""
    counts = Counter(json.dumps(event, ensure_ascii=False) for event in events)
    return [{"count": count, **json.loads(text)} for text, count in sorted(counts.items())]


def without_timing(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key not in TIMING_FIELDS}
    return [without_timing(item) for item in value] if isinstance(value, list) else value


def gripper_changes(actions: np.ndarray) -> str:
    """The step and command of the first action and of every later change."""
    grip = actions[:, 6]
    changes = [i for i in range(len(grip)) if i == 0 or grip[i] != grip[i - 1]]
    return ", ".join(f"{i} {'open' if grip[i] > 0 else 'close'}" for i in changes)


@contextlib.contextmanager
def running(process: subprocess.Popen[bytes], temporary: Path) -> Iterator[subprocess.Popen[bytes]]:
    """Kill the evaluation with everything it started if the block fails.

    A guard does the same if this process is killed, because its input then closes.
    """
    script = 'read -r _; kill -s KILL -- "-$1"; rm -rf "$2"'
    guard = subprocess.Popen(
        ["/bin/sh", "-c", script, "guard", str(process.pid), temporary.parent],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        yield process
    finally:
        guard.kill()
        guard.communicate()
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def differences(want: Any, got: Any, where: str = "") -> Iterator[str]:
    if isinstance(want, dict) and isinstance(got, dict):
        for key in sorted(want.keys() | got.keys()):
            if key not in want or key not in got:
                yield f"{where}/{key}: only in the {'new run' if key in got else 'golden file'}"
            else:
                yield from differences(want[key], got[key], f"{where}/{key}")
    elif isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        for i, pair in enumerate(zip(want, got, strict=True)):
            yield from differences(*pair, f"{where}/{i}")
    elif isinstance(want, float) and isinstance(got, float):
        if abs(want - got) > TOLERANCE * max(1.0, abs(want)):
            yield f"{where}: {want} -> {got}"
    elif type(want) is not type(got) or want != got:
        yield f"{where}: {want!r} -> {got!r}"


def rounded(value: Any) -> Any:
    """Drop the digits that differ between machines, so that writing the files again shows real changes only."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return round(value, 6) if isinstance(value, float) else value


def load_golden(name: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(GOLDEN / f"{name}.npz") as archive:
        return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8")), dict(archive)


def temporary_folder() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="vpvla_e2e_", dir="/tmp")


@pytest.fixture(scope="module")
def outcomes(request, tmp_path_factory):
    """The selected runs, a few at a time."""
    chosen = {item.callspec.params["name"] for item in request.session.items if "outcomes" in item.fixturenames}
    with temporary_folder() as temporary, ThreadPoolExecutor(PARALLEL_RUNS) as pool:
        lab = Lab(tmp_path_factory.mktemp("lab"), Path(temporary))
        yield {name: pool.submit(lab.evaluate, name, interrupt=name == "interrupted") for name in RUNS if name in chosen}
        pool.shutdown(cancel_futures=True)  # after an interrupt or a failure with -x


@pytest.mark.parametrize("name", RUNS)
def test_run_matches_its_golden(outcomes, name) -> None:
    got, actions = outcomes[name].result()
    want, want_actions = load_golden(name)
    batched = set(got.pop("batched", []))
    assert batched >= set(want.pop("batched", [])), "these servers never ran requests of several workers together"
    found = list(differences(want, got))
    assert not found, "\n".join(found[:40])
    assert actions.keys() == want_actions.keys()
    for key, expected in want_actions.items():
        assert actions[key].shape == expected.shape, key
        np.testing.assert_allclose(actions[key], expected, rtol=0, atol=ACTION_TOLERANCE, err_msg=key)


def test_answers_of_a_vlm_batch_belong_to_their_prompts(tmp_path) -> None:
    """Whether two planner workers ask at the same time is chance, so this calls the model of the VLM server itself."""
    (tmp_path / "ask.py").write_text(
        "import json\n"
        "from vpvla.services.vlm import VLMModel, build_task_decomposition_prompt\n"
        "tasks = ('put carrot on plate', 'put the spoon on the towel and the carrot on the plate')\n"
        "items = [([], build_task_decomposition_prompt(task), 256) for task in tasks]\n"
        "model = VLMModel('.')\n"
        "print(json.dumps([model.generate_batch(items), [model.generate(*item) for item in items]]))\n"
    )
    write_json(tmp_path / "config.json", {"_name_or_path": "Qwen3-VL-4B-Instruct"})
    folders = [tmp_path, ROOT, ROOT / "tests" / "stubs" / "qwen", ROOT / "tests" / "stubs" / "shared"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, folders)), "E2E_TRACE": str(tmp_path)}
    env |= {"E2E_ENVIRONMENT": "vlm", "TORCHDYNAMO_DISABLE": "1"}  # torch.compile would need a C compiler
    out = subprocess.run([sys.executable, "-m", "ask"], cwd=tmp_path, env=env, check=True, capture_output=True).stdout
    together, alone = json.loads(out.splitlines()[-1])
    assert together == alone and together[0] != together[1]


def test_golden_runs_cover_the_situations_they_are_for() -> None:
    episodes = {name: list(load_golden(name)[0]["episodes"].values()) for name in RUNS}
    for runs in (
        ["planner_rule"],
        ["planner_vlm"],
        ["vpvla"],
        ["mimic"],
        ["selector_episode", "selector_moves"],
        ["depth_noise"],
        ["interrupted"],
    ):
        assert {e["success"] for run in runs for e in episodes[run]} == {True, False}, runs
        assert any(e["task"] == TWO_MOVES for run in runs for e in episodes[run]), runs

    def controllers(run: str) -> list[dict[str, Any]]:
        return [e["controller"] for e in episodes[run]]

    def looks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [s for c in records for s in c["sessions"] if s["driver"] == "planner"]

    def choices(run: str) -> set[tuple[str, ...]]:
        return {tuple(route["choice"] for route in c["routes"]) for c in controllers(run)}

    assert choices("selector_episode") == {("planner",), ("vla",)}
    assert choices("selector_moves") >= {("planner", "vla"), ("vla", "planner")}
    assert choices("selector_moves_noise") == {("vla", "vla")}
    noisy = controllers("selector_moves_noise")
    assert [p["status"] for s in looks(noisy) for p in s["plans"]] == [
        "Screw",
        "RRT Failed. Timeout",
        "Screw",
        "Success",
    ]
    assert [c["routes"][0]["end"] for c in noisy] == ["step_limit", "release"]

    # The planner hands over with and without the object in the gripper, also after it was tried first.
    empty, holding = controllers("selector_handover"), controllers("selector_handover_holding")
    for runs, held in ((empty, False), (holding, True)):
        routes = [route for c in runs for route in c["routes"]]
        assert {route["handover"]["holding"] for route in routes if "handover" in route} == {held}
        assert any(route.get("optimistic_try") for route in routes)
        assert any(route["move"] == 0 and route.get("end") == "release" for route in routes)

    # A point of the first frame no longer lies on a cube that was missed, or that an earlier move took away.
    moves = looks(controllers("planner_three_moves"))
    assert {f["which"] for s in moves for f in s["sam"] if not f["covers_point"]} == {"grasp", "place"}
    assert {p["status"] for s in moves for p in s["plans"]} == {"Screw", "Success", "RRT Failed. Timeout"}
    retries = [[s.get("grasp_retries", 0) for s in c["sessions"]] for c in controllers("planner_three_moves")]
    assert max(map(sum, retries)) == 2 and max(map(max, retries)) == 1  # each move may have one
    second_views = [*controllers("second_view"), *controllers("second_view_clear")]
    assert all(c["sessions"][0]["side_view"]["filled"] for c in second_views)
    assert load_golden("policy_workers")[0]["batched"] == ["vpvla.services.policy"]
    assert {e["depth_faults"]["target_depth_missing"] for e in episodes["depth_noise"]} == {True, False}
    assert any(s.get("grasp_retries") for s in looks(controllers("depth_noise")))
    assert any("depth" in e["model_calls"] for e in episodes["depth_noise"])


def write_golden(names: list[str]) -> None:
    GOLDEN.mkdir(exist_ok=True)
    with temporary_folder() as root, temporary_folder() as temporary, ThreadPoolExecutor(PARALLEL_RUNS) as pool:
        lab = Lab(Path(root), Path(temporary), follow_golden=False)
        for name, (found, actions) in zip(names, pool.map(lab.evaluate, names), strict=True):
            text = json.dumps(rounded(found), indent=1, ensure_ascii=False)
            (GOLDEN / f"{name}.json").write_text(text + "\n", encoding="utf-8")
            np.savez_compressed(GOLDEN / f"{name}.npz", **{key: np.round(a, 6) for key, a in sorted(actions.items())})
            print(f"wrote {name}: {sum(e['success'] for e in found['episodes'].values())}/{len(actions)} succeeded")


if __name__ == "__main__":
    write_golden(sys.argv[1:] or list(RUNS))
