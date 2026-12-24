"""The model servers of an evaluation, and what they share: a folder of sockets and an MPS daemon."""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from vpvla.config import EvalConfig, MachineConfig
from vpvla.processes import Processes
from vpvla.store import REPO_ROOT

READY_SECONDS = 1800.0
# The simulator needs few CPU threads. These match scripts/gpu0.sh.
WORKER_THREADS = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}

# Two things outlive a launcher that is killed: the folder of the sockets, and the MPS daemon, which detaches itself.
# This child makes both, so nobody else has to end them. It stops like every other one, when its input closes. The
# daemon's own folder is what keeps it apart from the daemons of other jobs.
KEEPER = """
trap : HUP INT TERM
mkdir -m 700 "$1" || exit
trap 'rm -rf "$1"' EXIT
if [ -n "$2" ]; then
  mkdir "$1/mps" && CUDA_VISIBLE_DEVICES=$2 nvidia-cuda-mps-control -d || exit
fi
touch "$1/ready"
cat
if [ -n "$2" ]; then echo quit | nvidia-cuda-mps-control; sleep 1; fi
"""


def child_env(machine: MachineConfig, gpu: int, *, worker: bool = False) -> dict[str, str]:
    """Environment of a child. `gpu` is an nvidia-smi index, and an explicit thread limit of the caller stays."""
    paths = [str(REPO_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    return {
        **(WORKER_THREADS if worker else {}),
        **os.environ,
        "PYTHONPATH": os.pathsep.join(paths),
        "SIMPLERENV_PATH": machine.simplerenv_path,
        # CUDA otherwise numbers the fastest GPU first, unlike nvidia-smi, NVML and the off-limits list.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
    }


def server_commands(cfg: EvalConfig, machine: MachineConfig) -> dict[str, list[str]]:
    """The model servers that `cfg` needs. A worker finds each one at <folder>/<name>.sock."""
    batch = ["--max-batch-size", str(cfg.workers)]
    commands = {}
    if cfg.needs_vp_servers():
        checkpoint = str(cfg.checkpoint(machine))
        commands["policy"] = [machine.starvla_python, "-m", "vpvla.services.policy", "--ckpt_path", checkpoint, *batch]
    elif cfg.needs_policy_server():
        options = ["--checkpoints", machine.mimic_checkpoints, "--execute", str(cfg.policy.mimic_execute)]
        if cfg.policy.mimic_action_steps is not None:
            options += ["--action-steps", str(cfg.policy.mimic_action_steps)]
        commands["policy"] = [machine.mimic_python, "-m", "vpvla.services.mimic_video", *options]
    if cfg.needs_policy_server():
        commands["policy"] += cfg.policy.policy_extra_args
    if cfg.needs_vp_servers() or cfg.needs_planner():
        commands["sam"] = [machine.sam31_python, "-m", "vpvla.services.sam31", *cfg.detector_args()]
    if cfg.needs_vp_servers() or cfg.needs_planner_vlm():
        commands["vlm"] = [machine.vlm_python, "-m", "vpvla.services.vlm", *batch]
    if cfg.needs_depth_server():
        commands["depth"] = [machine.vlm_python, "-m", "vpvla.services.depth"]
    return commands


def start_servers(children: Processes, cfg: EvalConfig, machine: MachineConfig, log_dir: Path) -> tuple[Path, list[str]]:
    """Start every server at once and wait until all accept requests.

    Returns the folder of their sockets, and the children that a run cannot lose.
    """
    env, gpu_uuid = child_env(machine, cfg.gpu), ""
    # A socket path may be only about 100 characters long.
    parent = tempfile.gettempdir()
    folder = Path("/tmp" if len(parent) > 70 else parent) / f"vpvla_{uuid.uuid4().hex[:12]}"
    if mps := cfg.needs_vp_servers():  # three servers then share the GPU with the workers
        query = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(cfg.gpu)]
        gpu_uuid = subprocess.check_output(query, text=True).strip()
        if not gpu_uuid:
            raise RuntimeError(f"nvidia-smi gives no UUID for GPU {cfg.gpu}")
        (log_dir / "mps").mkdir()
        env |= {"CUDA_MPS_PIPE_DIRECTORY": str(folder / "mps"), "CUDA_MPS_LOG_DIRECTORY": str(log_dir / "mps")}
    children.start("keeper", ["sh", "-c", KEEPER, "keeper", folder, gpu_uuid], log_dir / "keeper.log", env)
    children.wait_ready({"keeper": folder / "ready"}, 60)
    if mps:
        env["CUDA_VISIBLE_DEVICES"] = "0"  # how a client of the daemon sees its only GPU
    sockets = {}
    for name, command in server_commands(cfg, machine).items():
        sockets[name] = folder / f"{name}.sock"
        children.start(name, [*command, "--socket", sockets[name]], log_dir / f"{name}.log", env)
    children.wait_ready(sockets, READY_SECONDS)
    return folder, ["keeper", *sockets]
