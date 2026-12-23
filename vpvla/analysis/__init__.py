"""Statistical tests, composable Run comparison API, offline ASM scoring, and legacy importer."""

from .compare import (
    PairComparison,
    Run,
    compare_arms,
    compare_runs,
    holm_report,
    offline_asm_eval,
    offline_energy_pareto,
)
from .legacy import import_legacy_run
from .stats import (
    bootstrap_interval,
    cluster_bootstrap_interval,
    holm,
    mcnemar,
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
    "holm",
    "holm_report",
    "import_legacy_run",
    "mcnemar",
    "offline_asm_eval",
    "offline_energy_pareto",
    "sign_flip",
    "unit_sums",
]
