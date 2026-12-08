"""Diagnostic plots analyzing learned RL thresholds (Paper Figure 3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl_f1max.visualization.style import apply_publication_style, save_figure


def plot_learned_thresholds(
    tau_matrix: np.ndarray,
    *,
    num_true_labels: np.ndarray,
    depth_bin_labels: Sequence[str] = ("Depth 1-2", "Depth 3-4", "Depth 5-6", "Depth >=7"),
    output_stem: str | Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot learned threshold distributions by GO depth bin and protein difficulty (Figure 3).

    Args:
        tau_matrix: Learned thresholds of shape ``(n_proteins, action_dim)``.
        num_true_labels: Number of propagated ground-truth terms per protein (difficulty proxy).
        depth_bin_labels: Labels for each column of ``tau_matrix`` when ``action_dim > 1``.
        output_stem: Destination path without extension.
        formats: Output image formats.
        dpi: Resolution for raster formats.

    Returns:
        List of written file paths.
    """
    apply_publication_style()
    arr = np.asarray(tau_matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left panel: distribution of learned tau by depth bin (or scalar histogram).
    if arr.shape[1] == 1:
        ax1.hist(arr[:, 0], bins=25, edgecolor="white")
        ax1.set_title("Learned Threshold Distribution (Scalar Policy)")
        ax1.set_xlabel("Learned threshold τ_i")
        ax1.set_ylabel("Protein count")
    else:
        labels = list(depth_bin_labels)[: arr.shape[1]]
        ax1.boxplot([arr[:, j] for j in range(arr.shape[1])], tick_labels=labels, showfliers=False)
        ax1.set_title("Learned Thresholds by GO Depth Group")
        ax1.set_ylabel("Learned threshold τ_{i, d}")

    # Right panel: mean learned threshold vs. protein annotation count (difficulty).
    mean_tau = arr.mean(axis=1)
    df = pd.DataFrame({"n_labels": num_true_labels, "mean_tau": mean_tau})
    ax2.scatter(df["n_labels"], df["mean_tau"], alpha=0.4, s=14)
    ax2.set_title("Learned Threshold vs. True Label Count")
    ax2.set_xlabel("Number of propagated ground-truth terms")
    ax2.set_ylabel("Mean learned threshold τ_i")

    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)
