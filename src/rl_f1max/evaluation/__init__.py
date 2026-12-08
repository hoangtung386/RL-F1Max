"""Evaluation metrics, paired bootstrap statistics, and paper table builders."""

from rl_f1max.evaluation.bootstrap import BootstrapResult, paired_bootstrap_fmax
from rl_f1max.evaluation.fmax import (
    DEFAULT_THRESHOLDS,
    FmaxResult,
    weighted_fmax,
    weighted_pr_curve,
)
from rl_f1max.evaluation.metrics import (
    MultiNamespaceReport,
    aggregate_fold_seed_metrics,
    evaluate_all_namespaces,
)
from rl_f1max.evaluation.tables import (
    build_bootstrap_table,
    build_main_results_table,
    export_table,
    format_mean_std,
)

__all__ = [
    "DEFAULT_THRESHOLDS",
    "BootstrapResult",
    "FmaxResult",
    "MultiNamespaceReport",
    "aggregate_fold_seed_metrics",
    "build_bootstrap_table",
    "build_main_results_table",
    "evaluate_all_namespaces",
    "export_table",
    "format_mean_std",
    "paired_bootstrap_fmax",
    "weighted_fmax",
    "weighted_pr_curve",
]
