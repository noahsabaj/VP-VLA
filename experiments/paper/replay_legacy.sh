#!/usr/bin/env bash
# Read-only reproduction of the pre-refactor study reports from the original input logs.
set -euo pipefail
: "${RUNS_DIR:?Set RUNS_DIR to the selector_dev directory}"
runs=$(cd "$RUNS_DIR" && pwd -P)
py=${SIMPLER_PYTHON:-python3}
cd "$(dirname "$0")/../.."
archive=$(mktemp -d)
trap 'rm -rf "$archive"' EXIT
git archive 2cfc3a9f47e66d45e1f81041a6711773bc41c896 -- examples/SimplerEnv/eval_files | tar -x -C "$archive"
cd "$archive"
export PYTHONPATH="$archive" RUNS_DIR="$runs" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
check_report() {
    local name=$1 module=$2
    shift 2
    "$py" -m "examples.SimplerEnv.eval_files.planner.experiments.score_$module" "$@" > "$archive/$name.txt"
    cmp "$RUNS_DIR/${name}_scores.txt" "$archive/$name.txt"
    printf 'Verified %s\n' "$name"
}
for study in marriage instruction vlm_plan sweep missing_depth harder_system energy vlm_router; do
    check_report "$study" "$study"
done
check_report camera_noise two_model --runs cam --vla 'vla_{set}_{level}' --noise camera --other
