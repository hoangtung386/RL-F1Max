"""Evaluation plots: PR curves, bootstrap CI forest plots, and Coverage vs. Fmax."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl_f1max.evaluation.bootstrap import BootstrapResult
from rl_f1max.visualization.style import apply_publication_style, save_figure


def plot_bootstrap_forest(
    comparisons: Mapping[str, BootstrapResult],
    output_stem: str | Path,
    *,
    title: str = "Paired Protein Bootstrap 95% CI for ΔFmax",
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot horizontal forest chart of paired bootstrap ΔFmax confidence intervals."""
    apply_publication_style()
    names = list(comparisons.keys())
    deltas = np.asarray([comparisons[n].delta_observed for n in names], dtype=np.float64)
    lows = np.asarray([comparisons[n].ci_low for n in names], dtype=np.float64)
    highs = np.asarray([comparisons[n].ci_high for n in names], dtype=np.float64)
    err_low = np.maximum(0.0, deltas - lows)
    err_high = np.maximum(0.0, highs - deltas)

    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.8 * len(names) + 1.5)))
    y_pos = np.arange(len(names))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.errorbar(
        deltas,
        y_pos,
        xerr=np.vstack([err_low, err_high]),
        fmt="o",
        capsize=4,
        linewidth=1.5,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("ΔFmax (Method A - Method B)")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_pr_curves(
    curves: Mapping[str, np.ndarray],
    output_stem: str | Path,
    *,
    title: str = "IA-Weighted Precision-Recall Curves",
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot IA-weighted precision-recall curves for multiple methods.

    Args:
        curves: Mapping from method label to array of shape ``(n_thr, 3)`` returned by
            :func:`weighted_pr_curve`.
        output_stem: Destination path without extension.
        title: Chart title.
        formats: Output image formats.
        dpi: Resolution for raster formats.

    Returns:
        List of written file paths.
    """
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name, curve in curves.items():
        ax.plot(curve[:, 1], curve[:, 0], linewidth=1.8, label=name)
    ax.set_xlabel("IA-Weighted Recall")
    ax.set_ylabel("IA-Weighted Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_coverage_vs_fmax(
    aggregated: pd.DataFrame,
    output_stem: str | Path,
    *,
    title: str = "Coverage vs. Fmax",
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Scatter mean coverage against mean Fmax for every base model, method, and namespace.

    Args:
        aggregated: Output of :func:`rl_f1max.evaluation.metrics.aggregate_fold_seed_metrics`
            with ``base_model``, ``method``, ``namespace``, ``fmax_mean`` and
            ``coverage_mean`` columns.
        output_stem: Destination path without extension.
        title: Figure title.
        formats: Output image formats.
        dpi: Resolution for raster formats.

    Returns:
        List of written file paths. Marker colour encodes the method, marker shape the
        namespace, so a policy that raises Fmax by dropping coverage is visible.
    """
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    markers = ["o", "s", "^", "D", "v", "P"]
    namespaces = sorted(aggregated["namespace"].unique())
    methods = list(dict.fromkeys(aggregated["method"]))
    cmap = plt.get_cmap("tab10")
    for _, row in aggregated.iterrows():
        ax.scatter(
            row["coverage_mean"],
            row["fmax_mean"],
            color=cmap(methods.index(row["method"]) % 10),
            marker=markers[namespaces.index(row["namespace"]) % len(markers)],
            s=36,
            alpha=0.8,
        )
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=cmap(i % 10), label=m)
        for i, m in enumerate(methods)
    ] + [
        plt.Line2D([], [], marker=markers[i % len(markers)], linestyle="", color="gray", label=ns)
        for i, ns in enumerate(namespaces)
    ]
    ax.legend(handles=handles, loc="best", fontsize=7)
    ax.set_xlabel("Mean coverage")
    ax.set_ylabel("Mean Fmax")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)
