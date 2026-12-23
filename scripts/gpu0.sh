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
if [[ "${1:-}" == eval && "${2:-}" == --dry-run ]]; then
    shift
    export CUDA_VISIBLE_DEVICES=""
    exec "$SIMPLER_PYTHON" -m vpvla eval "$@"
fi
mkdir -p "$queue/paper" "$TMPDIR"

# The orchestrators launch each GPU child through Landlock. Nesting Landlock around
# the orchestrator would hide the forbidden device from its own verification.
guard=("$SIMPLER_PYTHON" -m vpvla.runner.gpu_guard)
case "${1:-}" in
    eval) command=("$SIMPLER_PYTHON" -m vpvla eval) ;;
    finetune) command=("$SIMPLER_PYTHON" -m vpvla finetune) ;;
    sweep) command=("$SIMPLER_PYTHON" -m experiments.paper.sweep_optimizations) ;;
    live) command=("$SIMPLER_PYTHON" -m experiments.live_imitation.run_live) ;;
    ark) command=("$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live) ;;
    ark-frozen) command=("${guard[@]}" "$SIMPLER_PYTHON" -m experiments.ark_memory.frozen) ;;
    placement) command=("${guard[@]}" "$SIMPLER_PYTHON" -m experiments.ark_memory.placement) ;;
    retarget) command=("${guard[@]}" "$SIMPLER_PYTHON" -m experiments.ark_memory.retarget) ;;
    counterfactual-collect) command=("${guard[@]}" "$SIMPLER_PYTHON" -m experiments.counterfactual_jepa.collect_data) ;;
    counterfactual-eval) command=("${guard[@]}" "${VLM_PYTHON:-$root/envs/sam3/bin/python}" -m experiments.counterfactual_jepa.run_eval) ;;
    live-benchmark) command=("${guard[@]}" "$STARVLA_PYTHON" -m vpvla.services.live_learner --benchmark) ;;
    ark-benchmark) command=("${guard[@]}" "$STARVLA_PYTHON" -m experiments.ark_memory.eval_ark_diagnostics) ;;
    *) echo 'Usage: scripts/gpu0.sh {environment|eval|finetune|sweep|live|ark|ark-frozen|placement|retarget|counterfactual-collect|counterfactual-eval|live-benchmark|ark-benchmark} [arguments]' >&2; exit 2 ;;
esac
shift

check_stop() {
    for stop in "$queue/STOP" "$queue/paper/STOP" "$queue/paper/fast_opt/STOP" "$queue/live_imitation/STOP" "$runs/STOP"; do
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
changes=$(git status --porcelain)
[[ -z "$changes" ]] || { echo 'Use a clean revision for queue jobs.' >&2; exit 1; }
head=$(git rev-parse HEAD)
echo "$(date -u) $head $PWD"
"${guard[@]}" --check
check_stop
"${command[@]}" "$@" 8>&- 9>&-
