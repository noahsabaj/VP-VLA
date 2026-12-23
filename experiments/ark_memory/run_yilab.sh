#!/usr/bin/env bash
# Guarded GPU-0 runner for Ark-Routed Long-Horizon Memory experiments on yilab.
# Strictly isolates GPU 0 (OFF_LIMITS_GPUS=1) and holds /data2/noah/gpu0_queue/lock.
set -euo pipefail

MODE="${1:-bench}"
shift || true

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
export STARVLA_PYTHON="${STARVLA_PYTHON:-/data2/noah/envs/starVLA/bin/python}"
OUT_ROOT="${ARK_OUT_ROOT:-/data2/noah/ark_memory_runs}"
mkdir -p "$OUT_ROOT"

case "$MODE" in
  bench)
    scripts/gpu0.sh ark-benchmark \
        --device cuda \
        --backbone resnet18 \
        --image-size 160 \
        --batch-size 16 \
        --seq-len 64 \
        --out "$OUT_ROOT/p0_benchmark.json" \
        "$@"
    ;;

  cue_flash_ab)
    # P1: CueFlashTwoPlates (frames 0..4 flashed, shared task_id=0, no explicit near/far label).
    # NAME_SUFFIX keeps runs with other settings apart, for example MINUTES=12 NAME_SUFFIX=_12m.
    # The archived p1_cue_markov_12m and p1_cue_ark_12m have no recorded launch command. Their config.json
    # files are authoritative, and this mode names its learned arm p1_cue_ark_15pct.
    MINUTES="${MINUTES:-8}"
    EVAL_EVERY="${EVAL_EVERY:-4}"
    EVAL_EPS="${EVAL_EPS:-8}"
    SUFFIX="${NAME_SUFFIX:-}"
    COMMON_P1=(
      --tasks CarrotOnNearPlate-v0 CarrotOnFarPlate-v0
      --out-root "$OUT_ROOT"
      --probe cue_flash
      --cue-steps 5
      --shared-task-id
      --backbone resnet18
      --image-size 160
      --execute-steps 2
      --minutes "$MINUTES"
      --eval-every-minutes "$EVAL_EVERY"
      --eval-episodes "$EVAL_EPS"
      --gpu 0
    )

    # 1. Markovian 1-frame baseline
    scripts/gpu0.sh ark \
        --name "p1_cue_markov$SUFFIX" "${COMMON_P1[@]}" \
        --policy-type markov --batch-size 256 "$@"

    # 2. Ark-Routed Memory (15% KV target + zero-retraining causal rerouting diagnostics)
    scripts/gpu0.sh ark \
        --name "p1_cue_ark_15pct$SUFFIX" "${COMMON_P1[@]}" \
        --policy-type ark --ark-routing-mode learned --ark-target-linear-frac 0.85 \
        --seq-len 64 --batch-size 16 "$@"

    # 3. Pure Linear Recurrent (0% KV)
    scripts/gpu0.sh ark \
        --name "p1_cue_linear_0pct$SUFFIX" "${COMMON_P1[@]}" \
        --policy-type ark --ark-routing-mode all_linear \
        --seq-len 64 --batch-size 16 --no-causal-eval "$@"

    # 4. Full Softmax Transformer (100% KV)
    scripts/gpu0.sh ark \
        --name "p1_cue_allkv_100pct$SUFFIX" "${COMMON_P1[@]}" \
        --policy-type ark --ark-routing-mode all_kv \
        --seq-len 64 --batch-size 16 --no-causal-eval "$@"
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

    scripts/gpu0.sh ark \
        --name p2_5way_markov "${COMMON_P2[@]}" \
        --policy-type markov --batch-size 256 --no-causal-eval "$@"

    scripts/gpu0.sh ark \
        --name p2_5way_ark_15pct "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode learned --ark-target-linear-frac 0.85 \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 "$@"

    scripts/gpu0.sh ark \
        --name p2_5way_all_kv "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode all_kv \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    scripts/gpu0.sh ark \
        --name p2_5way_all_linear "${COMMON_P2[@]}" \
        --policy-type ark --ark-routing-mode all_linear \
        --seq-len 64 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    scripts/gpu0.sh ark \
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
    # P3: Real multi-step long-horizon TwoStepSpoonAndCarrot-v0 (240 steps)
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

    scripts/gpu0.sh ark \
        --name p3_twostep_ark_15pct "${COMMON_P3[@]}" \
        --policy-type ark --ark-routing-mode learned --ark-target-linear-frac 0.85 \
        --seq-len 96 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 "$@"

    scripts/gpu0.sh ark \
        --name p3_twostep_markov "${COMMON_P3[@]}" \
        --policy-type markov --batch-size 256 --no-causal-eval "$@"

    # The frozen rechecks need this arm too. The archived one has no recorded launch command, so treat its
    # config.json as authoritative and a run started here as a new run.
    scripts/gpu0.sh ark \
        --name p3_twostep_all_linear "${COMMON_P3[@]}" \
        --policy-type ark --ark-routing-mode all_linear \
        --seq-len 96 --iid-batch-size 128 --iid-loss-weight 0.5 \
        --state-noise-std 0.02 --mem-dropout 0.1 --batch-size 4 --no-causal-eval "$@"

    "$STARVLA_PYTHON" -m experiments.ark_memory.plot_ark \
      --runs "$OUT_ROOT/p3_twostep_markov" "$OUT_ROOT/p3_twostep_ark_15pct" \
             "$OUT_ROOT/p3_twostep_all_linear" \
      --ark-run "$OUT_ROOT/p3_twostep_ark_15pct" \
      --out "$OUT_ROOT/p3_twostep_summary.png"
    ;;

  *)
    echo "Usage: $0 {bench|cue_flash_ab|fiveway_p2|twostep} [extra args]" >&2
    exit 1
    ;;
esac
