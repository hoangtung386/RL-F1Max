"""Paper-ready table formatters (CSV, Markdown, and LaTeX) for Tables 1-3."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_f1max.evaluation.bootstrap import BootstrapResult


def format_mean_std(mean: float, std: float, digits: int = 4) -> str:
    """Format a metric as ``mean ± std``."""
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_main_results_table(aggregated: pd.DataFrame) -> pd.DataFrame:
    """Pivot aggregated fold/seed metrics into Paper Table 1 format.

    Args:
        aggregated: Output of :func:`aggregate_fold_seed_metrics`.

    Returns:
        Wide DataFrame with one row per method and formatted Fmax/Coverage columns.
    """
    rows: list[dict[str, str]] = []
    for method, grp in aggregated.groupby("method", sort=False):
        row: dict[str, str] = {"Method": str(method)}
        fmax_vals: list[float] = []
        cov_vals: list[float] = []
        for _, item in grp.iterrows():
            ns = str(item["namespace"])
            f_mean = float(item["fmax_mean"])
            f_std = float(item["fmax_std"])
            c_mean = float(item["coverage_mean"])
            row[f"{ns} Fmax"] = format_mean_std(f_mean, f_std)
            row[f"{ns} Cov"] = f"{c_mean:.3f}"
            fmax_vals.append(f_mean)
            cov_vals.append(c_mean)
        row["Mean Fmax"] = f"{sum(fmax_vals) / len(fmax_vals):.4f}" if fmax_vals else "0.0000"
        row["Mean Cov"] = f"{sum(cov_vals) / len(cov_vals):.3f}" if cov_vals else "0.000"
        rows.append(row)
    return pd.DataFrame(rows)


def build_bootstrap_table(comparisons: dict[str, BootstrapResult]) -> pd.DataFrame:
    """Format paired bootstrap results into Paper Table 3.

    Args:
        comparisons: Mapping from comparison label to :class:`BootstrapResult`.

    Returns:
        DataFrame with observed Fmax, ΔFmax, 95% CI, and empirical p-value.
    """
    rows = []
    for name, res in comparisons.items():
        rows.append(
            {
                "Comparison": name,
                "Fmax (A)": f"{res.fmax_a:.4f}",
                "Fmax (B)": f"{res.fmax_b:.4f}",
                "Delta Fmax": f"{res.delta_observed:+.4f}",
                "95% CI": f"[{res.ci_low:+.4f}, {res.ci_high:+.4f}]",
                "p-value": f"{res.p_value:.4f}",
            }
        )
    return pd.DataFrame(rows)


def export_table(frame: pd.DataFrame, output_stem: str | Path) -> dict[str, Path]:
    """Save a summary table simultaneously as CSV, Markdown, and LaTeX.

    Args:
        frame: Formatted table DataFrame.
        output_stem: Output path without file extension.

    Returns:
        Mapping from format name (``csv``, ``md``, ``tex``) to written path.
    """
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    md_path = stem.with_suffix(".md")
    tex_path = stem.with_suffix(".tex")

    frame.to_csv(csv_path, index=False)
    md_lines = [
        "| " + " | ".join(str(c) for c in frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for _, row in frame.iterrows():
        md_lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text(frame.to_latex(index=False, escape=True), encoding="utf-8")
    return {"csv": csv_path, "md": md_path, "tex": tex_path}
