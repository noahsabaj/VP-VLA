#!/usr/bin/env bash
# Guarded GPU-0-only runner for the standalone arXiv:2611.24778 Counterfactual JEPA stress-test
# on SimplerEnv WidowX (~30 min total).
#
# Safety guarantees:
# - Acquires `/data2/noah/gpu0_queue/paper/lock` AND `/data2/noah/gpu0_queue/lock` so it NEVER
#   overlaps with Gap #2, solo VLA-PL energy, or fast_opt.
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU wait.
# - Writes strictly to `/data2/noah/counterfactual_jepa_runs/` (zero side effects on paper_runs*).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${CF_JEPA_OUT_DIR:-/data2/noah/counterfactual_jepa_runs}"
DATA_DIR="$OUT_DIR/data"
RESULTS_JSON="$OUT_DIR/results_summary.json"
FIG_PREFIX="$OUT_DIR/counterfactual_jepa_summary"

QUEUE_DIR="${QUEUE_DIR:-/data2/noah/gpu0_queue/paper}"
MAIN_QUEUE="${MAIN_QUEUE:-/data2/noah/gpu0_queue}"
CF_QUEUE="$QUEUE_DIR/cf_jepa"
LOG="$CF_QUEUE/run.log"
STATE="$CF_QUEUE/state"
STEP_LOGS="$CF_QUEUE/logs"

mkdir -p "$OUT_DIR" "$DATA_DIR" "$CF_QUEUE" "$STATE" "$STEP_LOGS"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export CUDA_VISIBLE_DEVICES=0
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export VLM_PYTHON="${VLM_PYTHON:-/data2/noah/envs/sam3/bin/python}"
export SIMPLERENV_PATH="${SIMPLERENV_PATH:-/data2/noah/sim/SimplerEnv}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

log() {
    local msg="[$(date -u '+%F %T UTC')] [cf_jepa] $*"
    echo "$msg" | tee -a "$LOG"
}

check_stop() {
    if [[ -f "$CF_QUEUE/STOP" || -f "$QUEUE_DIR/STOP" || -f "$MAIN_QUEUE/STOP" ]]; then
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
    "$@" > "$STEP_LOGS/${step}.log" 2>&1 8>&- 9>&-
    local dur=$(( ($(date +%s) - t0) / 60 ))
    touch "$STATE/${step}.done"
    log "[DONE] $step (${dur}m)"
}

log "QUEUED (pid=$$): waiting for paper queue lock ($QUEUE_DIR/lock)"
exec 9>"$QUEUE_DIR/lock"
flock 9
exec 8>>"$MAIN_QUEUE/lock"
flock 8
log "ACQUIRED locks; starting arXiv:2611.24778 Counterfactual JEPA stress-test on GPU 0"

# 1. Verify Landlock GPU guard before touching GPU 0
"$SIMPLER_PYTHON" -m vpvla.runner.gpu_guard --check >> "$LOG" 2>&1

# 2. Collect unpaired factual rollouts + exact paired counterfactual triplets + 1-shot hindsight tasks
run_step collect_data \
    "$SIMPLER_PYTHON" -m experiments.counterfactual_jepa.collect_data \
        --out-dir "$DATA_DIR" \
        --simplerenv-path "$SIMPLERENV_PATH" \
        --factual-eps-per-cell 10 \
        --factual-steps 40 \
        --val-fraction 0.2 \
        --test-anchors-per-regime 200 \
        --hindsight-tasks-per-regime 50 \
        --hindsight-horizon 5 \
        --hindsight-candidates 24 \
        --seed 2026

# 3. Encode with frozen DINOv2-base & SigLIP2-base, train factual predictors, evaluate R^2, hindsight & failure probe
run_step run_eval \
    "$VLM_PYTHON" -m experiments.counterfactual_jepa.run_eval \
        --data-dir "$DATA_DIR" \
        --out "$RESULTS_JSON" \
        --backbones state_oracle dinov2_base siglip2_base \
        --epochs 60 \
        --oracle-epochs 50 \
        --hidden 512 \
        --batch-size 128 \
        --device cuda \
        --seed 2026

# 4. Generate 4-panel summary PDF & PNG figure (uses matplotlib in SIMPLER_PYTHON)
run_step plot_results \
    "$SIMPLER_PYTHON" -m experiments.counterfactual_jepa.plot_results \
        --summary "$RESULTS_JSON" \
        --out-prefix "$FIG_PREFIX"

log "=== COUNTERFACTUAL JEPA STRESS-TEST COMPLETE -> $OUT_DIR ==="
