#!/usr/bin/env bash
# Check the paper numbers and the archived studies against the files in Git, as CI does.
# Needs no GPU, simulator or network access.
#
#   PYTHON=/path/to/python scripts/verify_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# These small fits otherwise wake every core.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python=${PYTHON:-python}

set -x
"$python" experiments/paper/score_paper.py --check-verified
"$python" -m experiments.paper.audit
"$python" -m experiments.paper.replay
"$python" -m experiments.transfer.depth_check
"$python" -m experiments.transfer.score paper/data/transfer --check
"$python" -m experiments.transfer.calibration paper/data/transfer --check
"$python" -m experiments.transfer.depth_check --fresh paper/data/transfer
"$python" -m experiments.transfer.repeat_words --check
"$python" -m experiments.transfer.views --check
"$python" -m experiments.transfer.profile --check
"$python" -m experiments.transfer.partial --check
"$python" -m experiments.learning_audit --check
"$python" -m experiments.live_imitation.fixed_actions --check
"$python" -m experiments.ark_memory.single_history --check
"$python" -m experiments.depth_audit.cleargrasp
"$python" -m experiments.depth_audit.thresholds
"$python" -m experiments.depth_audit.transfer --check
"$python" -m experiments.ark_memory.rechecks placement
"$python" -m experiments.ark_memory.rechecks retarget
"$python" -m experiments.ark_memory.rechecks frozen
"$python" -m experiments.paper.frontier
"$python" -m experiments.paper.demonstrations
"$python" paper/scripts/make_tables.py --check
"$python" paper/scripts/check_numbers.py
"$python" paper/scripts/release.py
