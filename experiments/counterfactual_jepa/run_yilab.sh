#!/usr/bin/env bash
# Collect, evaluate and plot the counterfactual JEPA study on YiLab (about 70 minutes, mostly collection).
#
# scripts/gpu0.sh runs both GPU steps. It takes the queue locks, waits for an idle GPU 0, requires a clean
# revision and starts each command under the Landlock guard.
#
# A rerun reuses collected stages with the same settings and refuses any others. The settings do not include
# the code revision, so choose a new CF_JEPA_OUT_DIR after changing the collection code.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${CF_JEPA_OUT_DIR:-/data2/noah/counterfactual_jepa_runs}"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
mkdir -p "$OUT_DIR/logs"

run_step() {
    local step=$1
    shift
    echo "$(date -u) $step"
    "$@" 2>&1 | tee -a "$OUT_DIR/logs/$step.log"
}

# 1. Unpaired factual rollouts, exact paired counterfactual triplets and 1-shot hindsight tasks
run_step collect_data \
    scripts/gpu0.sh counterfactual-collect \
        --out-dir "$OUT_DIR/data" \
        --factual-eps-per-cell 10 \
        --factual-steps 40 \
        --val-fraction 0.2 \
        --test-anchors-per-regime 200 \
        --hindsight-tasks-per-regime 50 \
        --hindsight-horizon 5 \
        --hindsight-candidates 24 \
        --seed 2026

# 2. Frozen DINOv2-base and SigLIP2-base embeddings, factual predictors, R^2, hindsight planning and failure probe
run_step run_eval \
    scripts/gpu0.sh counterfactual-eval \
        --data-dir "$OUT_DIR/data" \
        --out "$OUT_DIR/results_summary.json" \
        --backbones state_oracle dinov2_base siglip2_base \
        --epochs 60 \
        --oracle-epochs 50 \
        --hidden 512 \
        --batch-size 128 \
        --device cuda \
        --seed 2026

# 3. Summary figure
run_step plot_results \
    "$SIMPLER_PYTHON" -m experiments.counterfactual_jepa.plot_results \
        --summary "$OUT_DIR/results_summary.json" \
        --out-prefix "$OUT_DIR/counterfactual_jepa_summary"

echo "Counterfactual JEPA study complete in $OUT_DIR"
