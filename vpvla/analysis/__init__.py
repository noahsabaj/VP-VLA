"""Statistical tests, composable Run comparison API, and offline ASM scoring."""

from .compare import (
    PairComparison,
    Run,
    compare_arms,
    compare_runs,
    offline_asm_eval,
)
from .stats import (
    bootstrap_interval,
    cluster_bootstrap_interval,
    sign_flip,
    unit_sums,
)

__all__ = [
    "PairComparison",
    "Run",
    "bootstrap_interval",
    "cluster_bootstrap_interval",
    "compare_arms",
    "compare_runs",
    "offline_asm_eval",
    "sign_flip",
    "unit_sums",
]
