#!/usr/bin/env bash
# Guarded GPU-0 runner for Ark-Routed Long-Horizon Memory experiments on yilab.
# Strictly isolates GPU 0 (OFF_LIMITS_GPUS=1) and holds /data2/noah/gpu0_queue/lock.
set -euo pipefail

MODE="${1:-bench}"
shift || true

source /data2/noah/vpvla-env.sh > /dev/null
export CUDA_VISIBLE_DEVICES=0
export OFF_LIMITS_GPUS=1
export SIMPLER_PYTHON=/data2/noah/envs/simpler_env/bin/python
export STARVLA_PYTHON=/data2/noah/envs/starVLA/bin/python
export PYTHONPATH=/home/noah/VP-VLA
OUT_ROOT="/data2/noah/ark_memory_runs"
mkdir -p "$OUT_ROOT"

case "$MODE" in
  bench)
    flock /data2/noah/gpu0_queue/lock \
      "$STARVLA_PYTHON" -m experiments.ark_memory.eval_ark_diagnostics \
        --device cuda \
        --backbone resnet18 \
        --image-size 160 \
        --batch-size 16 \
        --seq-len 64 \
        --out "$OUT_ROOT/p0_benchmark.json" \
        "$@"
    ;;

  cue_flash_ab)
    # P1: CueFlashTwoPlates (frames 0..4 flashed, shared task_id=0 -> Markovian ceiling ~50%)
    MINUTES="${MINUTES:-8}"
    EVAL_EVERY="${EVAL_EVERY:-4}"
    EVAL_EPS="${EVAL_EPS:-8}"

    # 1. Markovian 1-frame baseline
    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p1_cue_markov \
        --tasks CarrotOnNearPlate-v0 CarrotOnFarPlate-v0 \
        --out-root "$OUT_ROOT" \
        --policy-type markov \
        --probe cue_flash \
        --cue-steps 5 \
        --shared-task-id \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --batch-size 256 \
        --minutes "$MINUTES" \
        --eval-every-minutes "$EVAL_EVERY" \
        --eval-episodes "$EVAL_EPS" \
        --gpu 0 "$@"

    # 2. Ark-Routed Memory (15% KV target + zero-retraining causal rerouting diagnostics)
    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p1_cue_ark_15pct \
        --tasks CarrotOnNearPlate-v0 CarrotOnFarPlate-v0 \
        --out-root "$OUT_ROOT" \
        --policy-type ark \
        --ark-routing-mode learned \
        --ark-target-linear-frac 0.85 \
        --seq-len 64 \
        --probe cue_flash \
        --cue-steps 5 \
        --shared-task-id \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --batch-size 16 \
        --minutes "$MINUTES" \
        --eval-every-minutes "$EVAL_EVERY" \
        --eval-episodes "$EVAL_EPS" \
        --gpu 0 "$@"

    # 3. Pure Linear Recurrent (0% KV)
    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p1_cue_linear_0pct \
        --tasks CarrotOnNearPlate-v0 CarrotOnFarPlate-v0 \
        --out-root "$OUT_ROOT" \
        --policy-type ark \
        --ark-routing-mode all_linear \
        --seq-len 64 \
        --probe cue_flash \
        --cue-steps 5 \
        --shared-task-id \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --batch-size 16 \
        --minutes "$MINUTES" \
        --eval-every-minutes "$EVAL_EVERY" \
        --eval-episodes "$EVAL_EPS" \
        --no-causal-eval \
        --gpu 0 "$@"

    # 4. Full Softmax Transformer (100% KV)
    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p1_cue_allkv_100pct \
        --tasks CarrotOnNearPlate-v0 CarrotOnFarPlate-v0 \
        --out-root "$OUT_ROOT" \
        --policy-type ark \
        --ark-routing-mode all_kv \
        --seq-len 64 \
        --probe cue_flash \
        --cue-steps 5 \
        --shared-task-id \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --batch-size 16 \
        --minutes "$MINUTES" \
        --eval-every-minutes "$EVAL_EVERY" \
        --eval-episodes "$EVAL_EPS" \
        --no-causal-eval \
        --gpu 0 "$@"
    ;;

  twostep)
    # P3: Real multi-step long-horizon TwoStepSpoonAndCarrot-v0 (240 steps)
    MINUTES="${MINUTES:-15}"
    EVAL_EVERY="${EVAL_EVERY:-5}"
    EVAL_EPS="${EVAL_EPS:-8}"
    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p3_twostep_ark_15pct \
        --tasks TwoStepSpoonAndCarrot-v0 \
        --out-root "$OUT_ROOT" \
        --policy-type ark \
        --ark-routing-mode learned \
        --ark-target-linear-frac 0.85 \
        --seq-len 64 \
        --backbone resnet18 \
        --image-size 160 \
        --execute-steps 2 \
        --batch-size 16 \
        --minutes "$MINUTES" \
        --eval-every-minutes "$EVAL_EVERY" \
        --eval-episodes "$EVAL_EPS" \
        --gpu 0 "$@"
    ;;

  *)
    echo "Usage: $0 {bench|cue_flash_ab|twostep} [extra args]" >&2
    exit 1
    ;;
esac
