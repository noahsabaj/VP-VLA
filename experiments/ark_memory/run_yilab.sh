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
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
OUT_ROOT="${ARK_OUT_ROOT:-/data2/noah/ark_memory_runs}"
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
    # P1: CueFlashTwoPlates (frames 0..4 flashed, shared task_id=0, no explicit near/far label)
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

  fiveway_p2)
    # Full 5-way matched-budget comparison on BlackoutPutCarrot (t=6..26 blindfold)
    MINUTES="${MINUTES:-20}"
    EVAL_EVERY="${EVAL_EVERY:-5}"
    EVAL_EPS="${EVAL_EPS:-16}"
    COMMON_P2=(
      --tasks PutCarrotOnPlateInScene-v0
      --out-root "$OUT_ROOT"
      --probe blackout
      --blackout-start 6
      --blackout-end 26
      --backbone resnet18
      --image-size 160
      --execute-steps 2
      --minutes "$MINUTES"
      --eval-every-minutes "$EVAL_EVERY"
      --eval-episodes "$EVAL_EPS"
      --gpu 0
    )

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p2_5way_markov "${COMMON_P2[@]}" \
        --policy-type markov --batch-size 256 --no-causal-eval "$@"

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p2_5way_ark_15pct "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode learned --ark-target-linear-frac 0.85 \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 "$@"

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p2_5way_all_kv "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode all_kv \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p2_5way_all_linear "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode all_linear \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p2_5way_periodic_15pct "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode periodic_budget --ark-target-linear-frac 0.85 \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    "$STARVLA_PYTHON" -m experiments.ark_memory.plot_ark \
      --runs "$OUT_ROOT/p2_5way_markov" "$OUT_ROOT/p2_5way_ark_15pct" \
             "$OUT_ROOT/p2_5way_all_kv" "$OUT_ROOT/p2_5way_all_linear" \
             "$OUT_ROOT/p2_5way_periodic_15pct" \
      --ark-run "$OUT_ROOT/p2_5way_ark_15pct" \
      --out "$OUT_ROOT/p2_5way_summary.png"
    ;;

  twostep)
    # P3: Real multi-step long-horizon TwoStepSpoonAndCarrot-v0 (240 steps) A/B
    MINUTES="${MINUTES:-25}"
    EVAL_EVERY="${EVAL_EVERY:-5}"
    EVAL_EPS="${EVAL_EPS:-8}"
    COMMON_P3=(
      --tasks TwoStepSpoonAndCarrot-v0
      --out-root "$OUT_ROOT"
      --backbone resnet18
      --image-size 160
      --execute-steps 2
      --minutes "$MINUTES"
      --eval-every-minutes "$EVAL_EVERY"
      --eval-episodes "$EVAL_EPS"
      --gpu 0
    )

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p3_twostep_ark_15pct "${COMMON_P3[@]}" \
        --policy-type ark --ark-routing-mode learned --ark-target-linear-frac 0.85 \
        --seq-len 96 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 "$@"

    flock /data2/noah/gpu0_queue/lock \
      "$SIMPLER_PYTHON" -m experiments.ark_memory.run_ark_live \
        --name p3_twostep_markov "${COMMON_P3[@]}" \
        --policy-type markov --batch-size 256 --no-causal-eval "$@"

    "$STARVLA_PYTHON" -m experiments.ark_memory.plot_ark \
      --runs "$OUT_ROOT/p3_twostep_markov" "$OUT_ROOT/p3_twostep_ark_15pct" \
      --ark-run "$OUT_ROOT/p3_twostep_ark_15pct" \
      --out "$OUT_ROOT/p3_twostep_summary.png"
    ;;

  *)
    echo "Usage: $0 {bench|cue_flash_ab|fiveway_p2|twostep} [extra args]" >&2
    exit 1
    ;;
esac
