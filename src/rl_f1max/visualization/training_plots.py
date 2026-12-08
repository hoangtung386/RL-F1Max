"""Training convergence plots for base models and RL policies (Paper Figure 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

from rl_f1max.visualization.style import apply_publication_style, save_figure


def _band(ax: Axes, history: pd.DataFrame, column: str, color: str | None = None) -> None:
    """Draw ``column ± column_std`` as a translucent band when the std column exists."""
    std_col = f"{column}_std"
    if std_col not in history.columns:
        return
    mean = history[column].to_numpy(dtype=float)
    std = history[std_col].to_numpy(dtype=float)
    ax.fill_between(history["epoch"], mean - std, mean + std, alpha=0.15, color=color)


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
            and ``val_coverage``. Optional ``<column>_std`` columns (see
            :func:`rl_f1max.evaluation.runs.mean_std_by_epoch`) draw a mean ± std band.
            NaN entries (e.g. reward at the epoch-0 warm-start) leave gaps in the line.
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
    for col in ("val_fmax", "mean_reward"):
        _band(ax1, history, col)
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
    _band(ax2, history, "val_coverage", color="#2ca02c")
    ax2.set_ylabel("Coverage", color="#2ca02c")
    ax2.set_ylim(0.0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title(title)
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)


def plot_base_learning_curves(
    histories: Mapping[str, pd.DataFrame],
    output_stem: str | Path,
    *,
    title: str = "Base Model Learning Curves",
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Plot train/val loss and validation Fmax of base models (mean ± std over folds).

    Args:
        histories: Mapping from a label (e.g. run name) to the concatenated ``history.csv``
            of that run. Each frame needs ``epoch``, ``train_loss``, ``val_loss`` and
            ``val_fmax``; rows from different seeds and folds are averaged per epoch.
        output_stem: Destination path without extension.
        title: Figure title.
        formats: Output image formats.
        dpi: Resolution for raster formats.

    Returns:
        List of written file paths.
    """
    apply_publication_style()
    fig, (ax_loss, ax_fmax) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for label, hist in histories.items():
        by_epoch = hist.groupby("epoch")[["train_loss", "val_loss", "val_fmax"]].agg(
            ["mean", "std"]
        )
        epochs = by_epoch.index.to_numpy()
        (line,) = ax_loss.plot(epochs, by_epoch[("val_loss", "mean")], label=f"{label} val")
        ax_loss.plot(
            epochs,
            by_epoch[("train_loss", "mean")],
            linestyle="--",
            color=line.get_color(),
            label=f"{label} train",
        )
        mean = by_epoch[("val_fmax", "mean")].to_numpy(dtype=float)
        std = by_epoch[("val_fmax", "std")].fillna(0.0).to_numpy(dtype=float)
        ax_fmax.plot(epochs, mean, color=line.get_color(), label=label)
        ax_fmax.fill_between(epochs, mean - std, mean + std, alpha=0.15, color=line.get_color())
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="best", fontsize=7)
    ax_fmax.set_xlabel("Epoch")
    ax_fmax.set_ylabel("Inner validation Fmax")
    ax_fmax.legend(loc="best", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, output_stem, formats=formats, dpi=dpi)
