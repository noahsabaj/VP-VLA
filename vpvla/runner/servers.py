"""The model servers of an evaluation, and what they share: a folder of sockets and an MPS daemon."""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from vpvla.machine import Machine
from vpvla.processes import Processes
from vpvla.resolve import servers
from vpvla.schema import MANIFEST_FILE
from vpvla.spec import Manifest, VpVla
from vpvla.store import REPO_ROOT

READY_SECONDS = 1800.0
# The simulator needs few CPU threads. These match scripts/gpu0.sh.
WORKER_THREADS = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}
HEADLESS = {"DISPLAY": "", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}

# Two things outlive a launcher that is killed: the folder of the sockets, and the MPS daemon, which detaches itself.
# This child makes both, so nobody else has to end them. It stops like every other one, when its input closes. The
# daemon's own folder is what keeps it apart from the daemons of other jobs. `quit` waits for the clients, and one that
# is stuck would leave a daemon that blocks the GPU for every later job, so after five seconds it is killed.
KEEPER = """
trap : HUP INT TERM
mkdir -m 700 "$1" || exit
trap 'rm -rf "$1"' EXIT
if [ -n "$2" ]; then
  mkdir "$1/mps" && CUDA_VISIBLE_DEVICES=$2 nvidia-cuda-mps-control -d || exit
fi
touch "$1/ready"
cat
if [ -n "$2" ]; then
  daemon=$(cat "$1/mps/nvidia-cuda-mps-control.pid")
  echo quit | nvidia-cuda-mps-control &
  if [ -z "$daemon" ]; then wait $!; sleep 1; fi
  for second in 1 2 3 4 5 6; do
    [ -n "$daemon" ] && kill -0 "$daemon" || break
    if [ $second = 6 ]; then
      echo "The MPS daemon $daemon of $1/mps did not quit and is killed"
      kill -KILL "-$daemon"; kill -KILL "$daemon"
    fi
    sleep 1
  done
fi
"""


def child_env(gpu: int, *, worker: bool = False) -> dict[str, str]:
    """Environment of a child. `gpu` is an nvidia-smi index, and an explicit thread limit of the caller stays."""
    inherited = os.environ  # noqa: TID251 - what a child inherits
    paths = [str(REPO_ROOT), *filter(None, [inherited.get("PYTHONPATH")])]
    return {
        **(WORKER_THREADS if worker else {}),
        **inherited,
        **(HEADLESS if worker else {}),
        "PYTHONPATH": os.pathsep.join(paths),
        # CUDA otherwise numbers the fastest GPU first, unlike nvidia-smi, NVML and the off-limits list.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
    }


def start_servers(children: Processes, run: Manifest, machine: Machine, attempt: Path) -> tuple[Path, list[str]]:
    """Start every server at once and wait until all accept requests.

    Returns the folder of their sockets, and the children that a run cannot lose.
    """
    # Every model has a local folder, so a request to the hub would be a mistake.
    env, gpu_uuid = child_env(run.gpu) | {"HF_HUB_OFFLINE": "1"}, ""
    # A socket path may be only about 100 characters long.
    parent = tempfile.gettempdir()
    folder = Path("/tmp" if len(parent) > 70 else parent) / f"vpvla_{uuid.uuid4().hex[:12]}"
    if mps := isinstance(run.spec.policy, VpVla):  # three servers then share the GPU with the workers
        query = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(run.gpu)]
        gpu_uuid = subprocess.check_output(query, text=True).strip()
        if not gpu_uuid:
            raise RuntimeError(f"nvidia-smi gives no UUID for GPU {run.gpu}")
        (attempt / "mps").mkdir()
        env |= {"CUDA_MPS_PIPE_DIRECTORY": str(folder / "mps"), "CUDA_MPS_LOG_DIRECTORY": str(attempt / "mps")}
    children.start("keeper", ["sh", "-c", KEEPER, "keeper", folder, gpu_uuid], attempt / "keeper.log", env)
    children.wait_ready({"keeper": folder / "ready"}, 60)
    if mps:
        env["CUDA_VISIBLE_DEVICES"] = "0"  # how a client of the daemon sees its only GPU
    sockets = {}
    for name, (role, module) in servers(run.spec).items():
        sockets[name] = folder / f"{name}.sock"
        command = [machine.python(role), "-m", module, "--run", attempt / MANIFEST_FILE, "--socket", sockets[name]]
        children.start(name, command, attempt / f"{name}.log", env)
    children.wait_ready(sockets, READY_SECONDS)
    return folder, ["keeper", *sockets]
