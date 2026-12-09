#!/usr/bin/env bash
# Guarded GPU-0-only runner for Human-Free Live Imitation (Planner-in-the-Loop) on yilab.
#
# Safety guarantees:
# - Acquires `/data2/noah/gpu0_queue/lock` so it NEVER overlaps other GPU-0 jobs.
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU wait.
# - Writes strictly to `/data2/noah/live_imitation_runs/` (zero side effects on paper_runs*).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${LIVE_IM_OUT_DIR:-/data2/noah/live_imitation_runs}"
MAIN_QUEUE="${MAIN_QUEUE:-/data2/noah/gpu0_queue}"
LI_QUEUE="$MAIN_QUEUE/live_imitation"
LOG="$LI_QUEUE/run.log"
STATE="$LI_QUEUE/state"
STEP_LOGS="$LI_QUEUE/logs"

mkdir -p "$OUT_DIR" "$LI_QUEUE" "$STATE" "$STEP_LOGS"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export CUDA_VISIBLE_DEVICES=0
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export STARVLA_PYTHON="${STARVLA_PYTHON:-/data2/noah/envs/starVLA/bin/python}"
export SAM31_PYTHON="${SAM31_PYTHON:-/data2/noah/envs/sam31/bin/python}"
export VLM_PYTHON="${VLM_PYTHON:-/data2/noah/envs/sam3/bin/python}"
export SIMPLERENV_PATH="${SIMPLERENV_PATH:-/data2/noah/sim/SimplerEnv}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

log() {
    local msg="[$(date -u '+%F %T UTC')] [live_imitation] $*"
    echo "$msg" | tee -a "$LOG"
}

check_stop() {
    if [[ -f "$LI_QUEUE/STOP" || -f "$MAIN_QUEUE/STOP" ]]; then
        log "STOP file detected; exiting cleanly."
        exit 0
    fi
}

wait_gpu0_solo() {
    local waited=0
    while true; do
        check_stop
        local mem apps
        mem="$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
        apps="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]' || true)"
        if [[ "$apps" -eq 0 && "$mem" -lt 2000 ]]; then
            return 0
        fi
        if (( waited % 300 == 0 )); then
            log "Waiting for GPU 0 to be idle (apps=$apps, mem=${mem}MiB, waited=${waited}s)"
        fi
        sleep 30
        waited=$((waited + 30))
    done
}

run_step() {
    local step="$1"
    shift
    if [[ -f "$STATE/${step}.done" ]]; then
        log "[SKIP] $step (already done)"
        return 0
    fi
    check_stop
    wait_gpu0_solo
    local t0
    t0="$(date +%s)"
    log "[START] $step"
    "$@" > "$STEP_LOGS/${step}.log" 2>&1 8>&-
    local dur=$(( ($(date +%s) - t0) / 60 ))
    touch "$STATE/${step}.done"
    log "[DONE] $step (${dur}m)"
}

log "QUEUED (pid=$$): waiting for GPU-0 lock ($MAIN_QUEUE/lock)"
exec 8>>"$MAIN_QUEUE/lock"
flock 8
log "ACQUIRED lock; starting Human-Free Live Imitation suite on GPU 0"

# 0. Verify Landlock GPU guard before touching GPU 0
"$SIMPLER_PYTHON" -m vpvla.runner.gpu_guard --check >> "$LOG" 2>&1

# 1. Throughput and latency micro-benchmark
run_step benchmark \
    "$STARVLA_PYTHON" -m vpvla.services.live_learner \
        --device cuda --backbone resnet18 --image-size 160 --batch-size 256 --use-bf16 --compile --tf32 --benchmark

# 2. Live Imitation on PutCarrot (30 min wall clock, random weights, progress_watchdog)
run_step live_carrot \
    "$SIMPLER_PYTHON" -m experiments.live_imitation.run_live \
        --name live_carrot \
        --tasks PutCarrotOnPlateInScene-v0 \
        --out-root "$OUT_DIR" \
        --update-mode live \
        --trigger-mode progress_watchdog \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --compile \
        --minutes 30 \
        --eval-every-minutes 5 \
        --eval-episodes 24 \
        --gpu 0 \
        --resume

# 3. Live Imitation on PutSpoon (30 min wall clock, random weights, progress_watchdog)
run_step live_spoon \
    "$SIMPLER_PYTHON" -m experiments.live_imitation.run_live \
        --name live_spoon \
        --tasks PutSpoonOnTableClothInScene-v0 \
        --out-root "$OUT_DIR" \
        --update-mode live \
        --trigger-mode progress_watchdog \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --compile \
        --minutes 30 \
        --eval-every-minutes 5 \
        --eval-episodes 24 \
        --gpu 0 \
        --resume

# 4. Q2 Ablation: Batch-online retraining rounds on PutCarrot
run_step batch_online_carrot \
    "$SIMPLER_PYTHON" -m experiments.live_imitation.run_live \
        --name batch_online_carrot \
        --tasks PutCarrotOnPlateInScene-v0 \
        --out-root "$OUT_DIR" \
        --update-mode batch \
        --batch-collect-episodes 10 \
        --batch-train-steps 250 \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --compile \
        --minutes 30 \
        --eval-every-minutes 5 \
        --eval-episodes 24 \
        --gpu 0 \
        --resume

# 5. Offline-matched baseline on PutCarrot (40 planner demos + 3,000 offline steps)
run_step offline_matched_carrot \
    "$SIMPLER_PYTHON" -m experiments.live_imitation.run_live \
        --name offline_matched_carrot \
        --tasks PutCarrotOnPlateInScene-v0 \
        --out-root "$OUT_DIR" \
        --update-mode offline \
        --offline-episodes 40 \
        --offline-train-steps 3000 \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --compile \
        --eval-episodes 24 \
        --gpu 0 \
        --resume

# 6. Summary plot
run_step plot_summary \
    "$SIMPLER_PYTHON" -m experiments.live_imitation.plot_live \
        --runs \
            "$OUT_DIR/live_carrot" \
            "$OUT_DIR/batch_online_carrot" \
            "$OUT_DIR/offline_matched_carrot" \
        --out-prefix "$OUT_DIR/live_imitation_summary"

log "=== HUMAN-FREE LIVE IMITATION SUITE COMPLETE -> $OUT_DIR ==="
