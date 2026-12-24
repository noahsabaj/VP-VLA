#!/usr/bin/env bash
# Run one experiment on YiLab, with the queue lock held until all workers return.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=${VPVLA_ROOT:-/data2/noah}
queue=${MAIN_QUEUE:-$root/gpu0_queue}
runs=${RUNS_DIR:-$root/runs}
[[ -O "$root" && -O "$root/vpvla-env.sh" ]] || { echo 'Expected a personal lab profile.' >&2; exit 1; }
root=$(realpath "$root")
queue=$(realpath -m "$queue")
runs=$(realpath -m "$runs")
[[ "$runs" == "$root/"* && "$queue" == "$root/"* ]] || { echo 'Keep runs and locks under the lab profile.' >&2; exit 1; }
[[ ",${OFF_LIMITS_GPUS:-}," != *,0,* ]] || { echo 'GPU 0 is off limits' >&2; exit 1; }
# shellcheck disable=SC1091
source "$root/vpvla-env.sh" >/dev/null
export RUNS_DIR="$runs" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export VPVLA_OUTPUT_ROOT="$runs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OFF_LIMITS_GPUS=1
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-$root/envs/simpler_env/bin/python}"
export STARVLA_PYTHON="${STARVLA_PYTHON:-$root/envs/starVLA/bin/python}"
export MIMIC_PYTHON="${MIMIC_PYTHON:-$root/mimic-video/model/.venv/bin/python}"
export MIMIC_CHECKPOINTS="${MIMIC_CHECKPOINTS:-$root/playground/Pretrained_models/mimic-video}"
export TMPDIR="${TMPDIR:-$root/tmp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
if [[ "${2:-}" == --core ]]; then
    mode=$1
    shift 2
    case "$mode" in
        environment) set -- environment --core-versions docs/yilab-core.json "$@" ;;
        eval) set -- eval "$@" ;;
        *) echo 'The combined profile is only for evaluation.' >&2; exit 2 ;;
    esac
    work="$root/iros27/runtime"
    core="$work/core-310/bin/python"
    [[ -x "$core" && -O "$core" && -O "$work/core-310" &&
       "$(realpath "$work/core-310")" == "$work/core-310" && "$(realpath "$core")" == "$root/"* ]] || {
        echo 'The verified personal evaluation environment is unavailable.' >&2; exit 1;
    }
    export SIMPLER_PYTHON="$core" STARVLA_PYTHON="$core"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$work/cache/mpl"
fi
if [[ "${1:-}" == environment ]]; then
    shift
    export CUDA_VISIBLE_DEVICES=""
    exec "$SIMPLER_PYTHON" -m vpvla.environment "$@"
fi
if [[ "${1:-}" != eval && "${1:-}" != finetune ]]; then
    echo 'Usage: scripts/gpu0.sh {environment|eval|finetune} [arguments]' >&2; exit 2
fi
for option in "$@"; do
    if [[ "$option" == --dry-run ]]; then  # a preview needs no GPU and no lock
        export CUDA_VISIBLE_DEVICES=""
        exec "$SIMPLER_PYTHON" -m vpvla "$@"
    fi
done
# What `vpvla compare` needs: no modified file, and no new one in the code.
check_revision() {
    local changes
    git rev-parse --verify HEAD >/dev/null
    changes=$(git status --porcelain --untracked-files=no && git status --porcelain -- vpvla starVLA)
    if [[ -n "$changes" ]]; then printf 'Use a clean revision for queue jobs.\n%s\n' "$changes" >&2; exit 1; fi
}

check_revision
mkdir -p "$queue/paper" "$TMPDIR"

check_stop() {
    for stop in "$queue/STOP" "$queue/paper/STOP" "$runs/STOP"; do
        if [[ -e "$stop" ]]; then echo "Stopped by $stop" >&2; exit 125; fi
    done
}

check_stop
exec 8>>"$queue/lock"
exec 9>>"$queue/paper/lock"
flock 8
flock 9
while true; do
    check_stop
    mem=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
    pids=$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)
    [[ "$mem" =~ ^[0-9]+$ ]] || { echo 'Cannot determine GPU 0 usage' >&2; exit 1; }
    if [[ -z "$pids" && "$mem" -lt 2000 ]]; then break; fi
    echo "$(date -u) Waiting for GPU 0 ($mem MiB used)" >&2
    sleep 45
done
check_revision  # the wait can be long
head=$(git rev-parse HEAD)
echo "$(date -u) $head $PWD"
"$SIMPLER_PYTHON" -m vpvla.gpu_guard "$OFF_LIMITS_GPUS"
check_stop
# The launchers start each child through Landlock. Around a launcher it would hide the
# forbidden device from the guards of its children, which must find it to block it.
# It takes the place of this script, so it gets the signals and holds the queue locks until it ends.
# None of its children inherits them.
exec "$SIMPLER_PYTHON" -m vpvla "$@"
