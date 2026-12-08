"""Stage 6: Aggregate run metrics, run paired bootstrap, and export paper tables & figures."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rl_f1max.config.loader import load_yaml
from rl_f1max.config.schemas import PathsConfig
from rl_f1max.data.annotations import ia_weights, read_ia
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import load_label_spaces
from rl_f1max.evaluation.bootstrap import BootstrapResult, paired_bootstrap_fmax
from rl_f1max.evaluation.fmax import weighted_pr_curve
from rl_f1max.evaluation.metrics import aggregate_fold_seed_metrics
from rl_f1max.evaluation.runs import (
    ComparisonSpec,
    discover_metrics_files,
    infer_comparisons,
    load_base_histories,
    load_metrics,
    load_rl_histories,
    mean_std_by_epoch,
    parse_comparisons,
    pool_outer_folds,
)
from rl_f1max.evaluation.tables import (
    build_ablation_table,
    build_bootstrap_table,
    build_main_results_table,
    export_table,
)
from rl_f1max.utils.logging import get_logger
from rl_f1max.visualization.evaluation_plots import (
    plot_bootstrap_forest,
    plot_coverage_vs_fmax,
    plot_pr_curves,
)
from rl_f1max.visualization.policy_plots import plot_learned_thresholds
from rl_f1max.visualization.training_plots import plot_base_learning_curves, plot_rl_convergence

_RL_HISTORY_COLUMNS = ("mean_reward", "val_fmax", "val_coverage")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Aggregate evaluation tables and paper figures.")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Root of run directories (default: runs_dir of --paths). Used to discover "
        "*/seed_*/metrics.csv, histories, and per-fold scores.",
    )
    parser.add_argument(
        "--metrics-csv",
        nargs="*",
        default=None,
        help="Optional explicit metrics.csv files; overrides discovery under --runs-dir.",
    )
    parser.add_argument(
        "--rl-run",
        action="append",
        default=[],
        metavar="RUN_NAME",
        help="RL run directory name (repeatable). Figure 2 averages rl_history.csv over all "
        "seeds and outer folds of the run.",
    )
    parser.add_argument("--rl-history", default=None, help="Optional single rl_history.csv")
    parser.add_argument("--tau-npy", default=None, help="Optional test_tau.npy for Figure 3")
    parser.add_argument("--truth-npy", default=None, help="Optional boolean truth .npy")
    parser.add_argument("--weights-npy", default=None, help="Optional top-K IA weights .npy")
    parser.add_argument(
        "--bootstrap-pair",
        nargs=3,
        action="append",
        metavar=("LABEL", "SCORES_A", "SCORES_B"),
        default=[],
        help="Manual paired bootstrap: LABEL scores_a.npy scores_b.npy (needs --truth-npy "
        "and --weights-npy). Overrides automatic comparisons.",
    )
    parser.add_argument(
        "--infer-comparisons",
        action="store_true",
        help="Also compare every non-ablation rl_* method with global_tau, per_class_tau and "
        "supervised_oracle of the same base model.",
    )
    parser.add_argument(
        "--skip-bootstrap", action="store_true", help="Skip automatic bootstrap comparisons."
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for tables directory")
    return parser.parse_args()


@dataclass
class _NamespaceData:
    """Ground truth of one namespace needed to score pooled predictions."""

    labels_topk: sp.csr_matrix
    topk_ia: np.ndarray
    topk_idx: np.ndarray
    full_gt_w: np.ndarray


def _load_namespace_data(
    paths: PathsConfig, graph: GOGraph, labels_full: sp.csr_matrix, namespace: str
) -> _NamespaceData:
    space = load_label_spaces(paths.processed_dir / "label_space.json")[namespace]
    topk_idx = np.asarray(space.graph_indices, dtype=np.int64)
    all_ia = ia_weights(graph, read_ia(paths.raw_ia))
    ns_idx = graph.namespace_indices(namespace)
    full_gt = np.asarray(labels_full[:, ns_idx].astype(np.float64) @ all_ia[ns_idx]).ravel()
    return _NamespaceData(
        labels_topk=labels_full[:, topk_idx].tocsr(),
        topk_ia=np.asarray(space.ia_weights, dtype=np.float64),
        topk_idx=topk_idx,
        full_gt_w=full_gt,
    )


def _run_automatic_bootstrap(
    *,
    specs: list[ComparisonSpec],
    metrics: pd.DataFrame,
    paths: PathsConfig,
    runs_dir: Path,
    boot_cfg: dict[str, object],
    logger: logging.Logger,
) -> tuple[dict[str, BootstrapResult], dict[str, np.ndarray]]:
    """Pool per-fold scores per seed and run every comparison that has data.

    Bootstrap is computed separately for each ``(namespace, seed)`` because folds are
    pooled within a seed only; seeds are never mixed. Pairs with missing data are skipped
    with a warning naming the pair and the missing file.
    """
    comparisons: dict[str, BootstrapResult] = {}
    pr_curves: dict[str, np.ndarray] = {}
    if not specs:
        return comparisons, pr_curves

    graph = GOGraph.from_obo(paths.raw_obo)
    labels_full = sp.load_npz(paths.processed_dir / "labels_full.npz").tocsr()
    ns_cache: dict[str, _NamespaceData] = {}

    for spec in specs:
        sub_a = metrics[
            (metrics["base_model"] == spec.base_a) & (metrics["method"] == spec.method_a)
        ]
        sub_b = metrics[
            (metrics["base_model"] == spec.base_b) & (metrics["method"] == spec.method_b)
        ]
        if sub_a.empty or sub_b.empty:
            logger.warning("Comparison %r skipped: no metrics for one side", spec.name)
            continue
        shared_ns = sorted(set(sub_a["namespace"]) & set(sub_b["namespace"]))
        for ns in shared_ns:
            seeds = sorted(
                set(sub_a.loc[sub_a["namespace"] == ns, "seed"])
                & set(sub_b.loc[sub_b["namespace"] == ns, "seed"])
            )
            for seed in seeds:
                label = f"{spec.name} [{ns}, seed {int(seed)}]"
                try:
                    if ns not in ns_cache:
                        ns_cache[ns] = _load_namespace_data(paths, graph, labels_full, ns)
                    data = ns_cache[ns]
                    pooled = []
                    for base, method in (
                        (spec.base_a, spec.method_a),
                        (spec.base_b, spec.method_b),
                    ):
                        pooled.append(
                            pool_outer_folds(
                                runs_dir=runs_dir,
                                oof_root=paths.oof_predictions_dir,
                                base_model=base,
                                method=method,
                                namespace=ns,
                                seed=int(seed),
                                graph=graph,
                                topk_graph_indices=data.topk_idx,
                            )
                        )
                except FileNotFoundError as exc:
                    logger.warning("Comparison %r skipped: missing file %s", label, exc)
                    continue
                pa, pb = pooled
                if not np.array_equal(pa.test_indices, pb.test_indices):
                    logger.warning("Comparison %r skipped: test index mismatch", label)
                    continue
                idx = pa.test_indices
                truth = data.labels_topk[idx].toarray().astype(bool)
                comparisons[label] = paired_bootstrap_fmax(
                    pa.scores,
                    pb.scores,
                    truth,
                    data.topk_ia,
                    gt_weights=data.full_gt_w[idx],
                    n_resamples=int(boot_cfg.get("n_resamples", 1000)),
                    confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
                    seed=int(boot_cfg.get("seed", 42)),
                )
                gt_w = data.full_gt_w[idx]
                pr_curves[f"{label} (A)"] = weighted_pr_curve(
                    pa.scores, truth, data.topk_ia, gt_weights=gt_w
                )
                pr_curves[f"{label} (B)"] = weighted_pr_curve(
                    pb.scores, truth, data.topk_ia, gt_weights=gt_w
                )
    return comparisons, pr_curves


def main() -> None:
    """Compile paper Tables 1-3 and diagnostic figures from ``results/runs``."""
    args = parse_args()
    logger = get_logger("evaluate")
    cfg = load_yaml(args.config)
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(paths.runs_dir)
    tables_dir = Path(args.output_dir or cfg["output"]["tables_dir"])
    figures_dir = Path(cfg["output"]["figures_dir"])
    formats = tuple(cfg["output"].get("formats", ["png"]))
    dpi = int(cfg["output"].get("dpi", 300))
    boot_cfg = cfg.get("bootstrap", {})

    # Table 1 (and Table 2): aggregated over folds and seeds.
    metric_files = (
        [Path(p) for p in args.metrics_csv]
        if args.metrics_csv
        else (discover_metrics_files(runs_dir))
    )
    metrics = load_metrics(metric_files)
    logger.info("Loaded %d metrics files from %s", len(metric_files), runs_dir)
    aggregated = aggregate_fold_seed_metrics(metrics)
    written = export_table(build_main_results_table(aggregated), tables_dir / "table1_main_results")
    logger.info("Exported Table 1 to %s", written)

    full_method = str(cfg.get("ablation", {}).get("full_method", "rl_depth"))
    table2 = build_ablation_table(aggregated, full_method=full_method)
    if len(table2):
        export_table(table2, tables_dir / "table2_ablation")
    else:
        logger.info("No ablation runs found for %r; skipping Table 2", full_method)

    plot_coverage_vs_fmax(
        aggregated, figures_dir / "fig_coverage_vs_fmax", formats=formats, dpi=dpi
    )

    # Base model learning curves from stage 3 history.csv, one figure per namespace.
    base_histories = load_base_histories(runs_dir)
    for ns in sorted(metrics["namespace"].unique()):
        subset = {
            name.split("__")[0]: hist
            for name, hist in base_histories.items()
            if name.endswith(f"_{ns}")
        }
        if subset:
            plot_base_learning_curves(
                subset,
                figures_dir / f"fig_base_learning_curves_{ns}",
                title=f"Base Model Learning Curves ({ns})",
                formats=formats,
                dpi=dpi,
            )

    # Figure 2: RL convergence (single file, or mean ± std over seeds/folds of a run).
    if args.rl_history:
        hist_df = pd.read_csv(args.rl_history)
        plot_rl_convergence(hist_df, figures_dir / "fig2_rl_convergence", formats=formats, dpi=dpi)
    for run_name in args.rl_run:
        histories = load_rl_histories(runs_dir, run_name)
        if histories.empty:
            logger.warning("No rl_history.csv found for run %r", run_name)
            continue
        plot_rl_convergence(
            mean_std_by_epoch(histories, _RL_HISTORY_COLUMNS),
            figures_dir / f"fig2_rl_convergence__{run_name}",
            title=f"RL Policy Convergence ({run_name}, mean ± std)",
            formats=formats,
            dpi=dpi,
        )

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
    comparisons: dict[str, BootstrapResult] = {}
    pr_curves: dict[str, np.ndarray] = {}
    if args.bootstrap_pair and args.truth_npy and args.weights_npy:
        # Manual mode: explicit pooled arrays.
        truth_mat = np.load(args.truth_npy).astype(bool)
        weights_arr = np.load(args.weights_npy).astype(np.float64)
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
    elif not args.skip_bootstrap:
        specs = parse_comparisons(cfg.get("comparisons"))
        if args.infer_comparisons:
            known = {(s.base_a, s.method_a, s.base_b, s.method_b) for s in specs}
            specs += [
                s
                for s in infer_comparisons(metrics)
                if (s.base_a, s.method_a, s.base_b, s.method_b) not in known
            ]
        try:
            comparisons, pr_curves = _run_automatic_bootstrap(
                specs=specs,
                metrics=metrics,
                paths=paths,
                runs_dir=runs_dir,
                boot_cfg=boot_cfg,
                logger=logger,
            )
        except FileNotFoundError as exc:
            logger.warning("Automatic bootstrap skipped: missing input %s", exc)

    if comparisons:
        export_table(build_bootstrap_table(comparisons), tables_dir / "table3_bootstrap_ci")
        plot_bootstrap_forest(
            comparisons, figures_dir / "fig_bootstrap_forest", formats=formats, dpi=dpi
        )
        plot_pr_curves(pr_curves, figures_dir / "fig_pr_curves", formats=formats, dpi=dpi)
        logger.info("Exported Table 3 and bootstrap/PR figures to %s", figures_dir)
    else:
        logger.warning("No bootstrap comparisons were computed; Table 3 not written")


if __name__ == "__main__":
    main()
