"""Exploratory Data Analysis (EDA) visualizations for GO labels, IA, and splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rl_f1max.data.annotations import ia_weights
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.visualization.style import apply_publication_style, save_figure


def plot_labels_per_protein(
    labels_full: sp.csr_matrix,
    graph: GOGraph,
    namespaces: Sequence[str],
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot histogram of propagated GO labels per protein for each namespace."""
    apply_publication_style()
    fig, axes = plt.subplots(1, len(namespaces), figsize=(5 * len(namespaces), 4), squeeze=False)
    for ax, ns in zip(axes[0], namespaces, strict=True):
        idx = graph.namespace_indices(ns)
        counts = np.asarray(labels_full[:, idx].sum(axis=1)).ravel()
        pos_counts = counts[counts > 0]
        if pos_counts.size > 0:
            ax.hist(pos_counts, bins=30, alpha=0.85, edgecolor="white")
            ax.set_yscale("log")
        ax.set_title(ns.replace("_", " ").title())
        ax.set_xlabel("Propagated GO terms per protein")
        ax.set_ylabel("Protein count (log)")
    fig.suptitle("Propagated Annotation Distribution by GO Namespace")
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_ia_by_depth(
    graph: GOGraph,
    ia: Mapping[str, float],
    namespaces: Sequence[str],
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot mean Information Accretion weight vs. longest-path GO depth."""
    apply_publication_style()
    weights = ia_weights(graph, ia)
    depths = graph.node_depths

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ns in namespaces:
        idx = graph.namespace_indices(ns)
        if idx.size == 0:
            continue
        df = pd.DataFrame({"depth": depths[idx], "ia": weights[idx]})
        agg = df.groupby("depth", as_index=False)["ia"].mean()
        ax.plot(agg["depth"], agg["ia"], marker="o", label=ns.replace("_", " ").title())

    ax.set_title("Mean Information Accretion (IA) by GO Term Depth")
    ax.set_xlabel("Longest-path depth from namespace root")
    ax.set_ylabel("Mean IA weight")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_topk_ia_coverage(
    labels_full: sp.csr_matrix,
    graph: GOGraph,
    ia: Mapping[str, float],
    namespaces: Sequence[str],
    k_grid: Sequence[int],
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot annotation-weighted IA coverage as a function of top-K vocabulary size."""
    apply_publication_style()
    weights = ia_weights(graph, ia)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ns in namespaces:
        idx = graph.namespace_indices(ns)
        if idx.size == 0:
            continue
        counts = np.asarray(labels_full[:, idx].sum(axis=0)).ravel().astype(np.float64)
        order = np.argsort(-counts)
        sorted_ia_mass = counts[order] * weights[idx[order]]
        total_mass = float(sorted_ia_mass.sum())
        cum = np.cumsum(sorted_ia_mass) / total_mass if total_mass > 0 else np.zeros_like(counts)

        xs = [k for k in k_grid if k > 0]
        ys = [float(cum[min(k, len(cum)) - 1]) if len(cum) > 0 else 0.0 for k in xs]
        ax.plot(xs, ys, marker="o", label=ns.replace("_", " ").title())

    ax.set_title("Annotation-Weighted IA Coverage vs. Top-K Vocabulary Size")
    ax.set_xlabel("Top-K terms per namespace")
    ax.set_ylabel("Fraction of total training IA mass covered")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_split_diagnostics(
    splits: pd.DataFrame,
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot outer fold sizes and MMseqs2 cluster size distribution."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    fold_counts = splits["outer_fold"].value_counts().sort_index()
    ax1.bar(fold_counts.index.astype(str), fold_counts.to_numpy())
    ax1.set_title("Proteins per Outer Fold")
    ax1.set_xlabel("Outer Fold")
    ax1.set_ylabel("Number of proteins")

    cluster_sizes = splits["cluster_id"].value_counts().to_numpy()
    ax2.hist(cluster_sizes, bins=min(30, max(5, int(cluster_sizes.max()))), edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_title("Sequence-Similarity Cluster Sizes")
    ax2.set_xlabel("Proteins per cluster")
    ax2.set_ylabel("Cluster count (log)")

    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)
