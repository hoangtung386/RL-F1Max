"""Stage 6: Aggregate run metrics, run paired bootstrap, and export paper tables & figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rl_f1max.config.loader import load_yaml
from rl_f1max.evaluation.bootstrap import paired_bootstrap_fmax
from rl_f1max.evaluation.fmax import weighted_pr_curve
from rl_f1max.evaluation.metrics import aggregate_fold_seed_metrics
from rl_f1max.evaluation.tables import (
    build_bootstrap_table,
    build_main_results_table,
    export_table,
)
from rl_f1max.utils.logging import get_logger
from rl_f1max.visualization.evaluation_plots import plot_bootstrap_forest, plot_pr_curves
from rl_f1max.visualization.policy_plots import plot_learned_thresholds
from rl_f1max.visualization.training_plots import plot_rl_convergence


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Aggregate evaluation tables and paper figures.")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument(
        "--metrics-csv",
        nargs="+",
        required=True,
        help="One or more CSV files with columns method, namespace, fmax, coverage.",
    )
    parser.add_argument("--rl-history", default=None, help="Optional rl_history.csv for Figure 2")
    parser.add_argument("--tau-npy", default=None, help="Optional test_tau.npy for Figure 3")
    parser.add_argument("--truth-npy", default=None, help="Optional boolean truth .npy")
    parser.add_argument("--weights-npy", default=None, help="Optional top-K IA weights .npy")
    parser.add_argument(
        "--bootstrap-pair",
        nargs=3,
        action="append",
        metavar=("LABEL", "SCORES_A", "SCORES_B"),
        default=[],
        help="Repeatable paired bootstrap comparison: LABEL scores_a.npy scores_b.npy",
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for tables directory")
    return parser.parse_args()


def main() -> None:
    """Compile paper Tables 1 and 3 and diagnostic Figures 2 and 3."""
    args = parse_args()
    logger = get_logger("evaluate")
    cfg = load_yaml(args.config)
    tables_dir = Path(args.output_dir or cfg["output"]["tables_dir"])
    figures_dir = Path(cfg["output"]["figures_dir"])
    formats = tuple(cfg["output"].get("formats", ["png"]))
    dpi = int(cfg["output"].get("dpi", 300))

    # Table 1: Main results aggregated across folds and seeds.
    frames = [pd.read_csv(path) for path in args.metrics_csv]
    combined = pd.concat(frames, ignore_index=True)
    aggregated = aggregate_fold_seed_metrics(combined)
    table1 = build_main_results_table(aggregated)
    written = export_table(table1, tables_dir / "table1_main_results")
    logger.info("Exported Table 1 to %s", written)

    # Figure 2: RL convergence curve.
    if args.rl_history:
        hist_df = pd.read_csv(args.rl_history)
        plot_rl_convergence(hist_df, figures_dir / "fig2_rl_convergence", formats=formats, dpi=dpi)

    # Figure 3: Learned threshold distribution.
    if args.tau_npy and args.truth_npy:
        tau_mat = np.load(args.tau_npy)
        truth_mat = np.load(args.truth_npy).astype(bool)
        plot_learned_thresholds(
            tau_mat,
            num_true_labels=truth_mat.sum(axis=1),
            output_stem=figures_dir / "fig3_learned_thresholds",
            formats=formats,
            dpi=dpi,
        )

    # Table 3 & PR / Bootstrap Forest Plots.
    if args.bootstrap_pair and args.truth_npy and args.weights_npy:
        truth_mat = np.load(args.truth_npy).astype(bool)
        weights_arr = np.load(args.weights_npy).astype(np.float64)
        boot_cfg = cfg.get("bootstrap", {})
        comparisons = {}
        pr_curves = {}
        for label, path_a, path_b in args.bootstrap_pair:
            scores_a = np.load(path_a)
            scores_b = np.load(path_b)
            comparisons[label] = paired_bootstrap_fmax(
                scores_a,
                scores_b,
                truth_mat,
                weights_arr,
                n_resamples=int(boot_cfg.get("n_resamples", 1000)),
                confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
                seed=int(boot_cfg.get("seed", 42)),
            )
            pr_curves[f"{label} (A)"] = weighted_pr_curve(scores_a, truth_mat, weights_arr)
            pr_curves[f"{label} (B)"] = weighted_pr_curve(scores_b, truth_mat, weights_arr)

        table3 = build_bootstrap_table(comparisons)
        export_table(table3, tables_dir / "table3_bootstrap_ci")
        plot_bootstrap_forest(
            comparisons, figures_dir / "fig_bootstrap_forest", formats=formats, dpi=dpi
        )
        plot_pr_curves(pr_curves, figures_dir / "fig_pr_curves", formats=formats, dpi=dpi)
        logger.info("Exported Table 3 and bootstrap/PR figures to %s", figures_dir)


if __name__ == "__main__":
    main()
