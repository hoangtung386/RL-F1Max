"""Training convergence plots for base models and RL policies (Paper Figure 2)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from rl_f1max.visualization.style import apply_publication_style, save_figure


def plot_rl_convergence(
    history: pd.DataFrame,
    output_stem: str | Path,
    *,
    title: str = "RL Policy Convergence: Reward vs. OOF Fmax",
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot RL mean reward, OOF Fmax, and OOF coverage over training epochs (Figure 2).

    Args:
        history: DataFrame with columns ``epoch``, ``mean_reward``, ``val_fmax``,
            and ``val_coverage``.
        output_stem: Destination path without extension.
        title: Figure title.
        formats: Output image formats.
        dpi: Resolution for raster formats.

    Returns:
        List of written file paths.
    """
    apply_publication_style()
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))

    ax1.plot(history["epoch"], history["val_fmax"], marker="o", label="OOF Fmax (selection metric)")
    ax1.plot(
        history["epoch"],
        history["mean_reward"],
        marker="s",
        linestyle="--",
        label="Mean per-protein RL reward",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("F-measure")

    ax2 = ax1.twinx()
    ax2.plot(
        history["epoch"],
        history["val_coverage"],
        color="#2ca02c",
        linestyle=":",
        label="OOF Coverage",
    )
    ax2.set_ylabel("Coverage", color="#2ca02c")
    ax2.set_ylim(0.0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title(title)
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)
