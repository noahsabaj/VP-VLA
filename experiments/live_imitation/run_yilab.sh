#!/usr/bin/env bash
# Guarded GPU-0-only runner for Human-Free Live Imitation (Planner-in-the-Loop) on yilab.
#
# Safety guarantees:
# - Acquires `/data2/noah/gpu0_queue/lock` to serialize cooperating jobs.
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU wait.
# - Keeps training artifacts separate from the paper runs.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${LIVE_IM_OUT_DIR:-/data2/noah/live_imitation_runs}"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
STARVLA_PYTHON="${STARVLA_PYTHON:-/data2/noah/envs/starVLA/bin/python}"
mkdir -p "$OUT_DIR/logs"

run_step() {
    local step=$1
    shift
    echo "$(date -u) $step"
    "$@" 2>&1 | tee -a "$OUT_DIR/logs/$step.log"
}

# 1. Throughput and latency micro-benchmark
run_step benchmark \
    scripts/gpu0.sh live-benchmark \
        --device cuda --backbone resnet18 --image-size 160 --batch-size 256 --use-bf16 --compile --tf32

# 2. Live Imitation on PutCarrot (30 min wall clock, random weights, progress_watchdog)
run_step live_carrot \
    scripts/gpu0.sh live \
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
    scripts/gpu0.sh live \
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
    scripts/gpu0.sh live \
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
    scripts/gpu0.sh live \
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
    "$STARVLA_PYTHON" -m experiments.live_imitation.plot_live \
        --runs \
            "$OUT_DIR/live_carrot" \
            "$OUT_DIR/batch_online_carrot" \
            "$OUT_DIR/offline_matched_carrot" \
        --out-prefix "$OUT_DIR/live_imitation_summary"

echo "Live imitation suite complete in $OUT_DIR"
