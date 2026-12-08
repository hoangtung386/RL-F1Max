"""Unified publication plotting theme and multi-format figure saver."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.use("Agg")

PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def apply_publication_style() -> None:
    """Configure clean matplotlib/seaborn typography and colorblind-safe palette."""
    sns.set_theme(style="whitegrid", context="paper", palette=list(PALETTE))
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def save_figure(
    fig: plt.Figure,
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Save a matplotlib figure in one or more formats and close it.

    Args:
        fig: Matplotlib Figure instance.
        output_stem: Destination path without extension.
        formats: File extensions such as ``("png", "pdf")``.
        dpi: Raster resolution.

    Returns:
        List of written file paths.
    """
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        out_path = stem.with_suffix(f".{fmt.lstrip('.')}")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved
