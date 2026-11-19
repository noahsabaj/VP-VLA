"""Statistical tests, composable Run comparison API, offline ASM scoring, and legacy importer."""

from .compare import PairComparison, Run, compare_arms, compare_runs, holm_report, offline_asm_eval
from .legacy import import_legacy_run
from .stats import (
    auc,
    auc_ranks,
    bootstrap_interval,
    brier,
    calibration_bins,
    cluster_bootstrap_interval,
    delong,
    ece,
    fleiss_kappa,
    holm,
    logloss,
    mcnemar,
    mh_risk_difference,
    sign_flip,
    unit_sums,
)

__all__ = [
    "PairComparison",
    "Run",
    "auc",
    "auc_ranks",
    "bootstrap_interval",
    "brier",
    "calibration_bins",
    "cluster_bootstrap_interval",
    "compare_arms",
    "compare_runs",
    "delong",
    "ece",
    "fleiss_kappa",
    "holm",
    "holm_report",
    "import_legacy_run",
    "logloss",
    "mcnemar",
    "mh_risk_difference",
    "offline_asm_eval",
    "sign_flip",
    "unit_sums",
]
