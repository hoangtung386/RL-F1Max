"""Data visualization, EDA plots, RL diagnostics, and paper figure generators."""

from rl_f1max.visualization.eda_plots import (
    plot_ia_by_depth,
    plot_labels_per_protein,
    plot_split_diagnostics,
    plot_topk_ia_coverage,
)
from rl_f1max.visualization.evaluation_plots import (
    plot_bootstrap_forest,
    plot_coverage_vs_fmax,
    plot_pr_curves,
)
from rl_f1max.visualization.policy_plots import plot_learned_thresholds
from rl_f1max.visualization.style import apply_publication_style, save_figure
from rl_f1max.visualization.training_plots import plot_base_learning_curves, plot_rl_convergence

__all__ = [
    "apply_publication_style",
    "plot_base_learning_curves",
    "plot_bootstrap_forest",
    "plot_coverage_vs_fmax",
    "plot_ia_by_depth",
    "plot_labels_per_protein",
    "plot_learned_thresholds",
    "plot_pr_curves",
    "plot_rl_convergence",
    "plot_split_diagnostics",
    "plot_topk_ia_coverage",
    "save_figure",
]
