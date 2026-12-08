"""Stage 2: Generate Exploratory Data Analysis (EDA) summary tables and figures."""

from __future__ import annotations

import argparse
import json

import scipy.sparse as sp

from rl_f1max.config.loader import load_yaml
from rl_f1max.config.schemas import PathsConfig
from rl_f1max.data.annotations import read_ia
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.splitting import load_splits
from rl_f1max.utils.logging import get_logger
from rl_f1max.visualization.eda_plots import (
    plot_ia_by_depth,
    plot_labels_per_protein,
    plot_split_diagnostics,
    plot_topk_ia_coverage,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run EDA and generate diagnostic figures.")
    parser.add_argument("--paths", default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--config", default="configs/eda.yaml", help="Path to eda.yaml")
    return parser.parse_args()


def main() -> None:
    """Execute EDA report and figure generation."""
    args = parse_args()
    logger = get_logger("eda")
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    data_cfg = load_yaml(args.data_config)
    eda_cfg = load_yaml(args.config)

    out_dir = paths.eda_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = tuple(eda_cfg.get("save_formats", ["png"]))
    dpi = int(eda_cfg.get("dpi", 300))

    graph = GOGraph.from_obo(
        paths.raw_obo, relations=tuple(data_cfg.get("obo_relations", ["is_a", "part_of"]))
    )
    labels_full = sp.load_npz(paths.processed_dir / "labels_full.npz").tocsr()
    splits = load_splits(paths.processed_dir / "splits.parquet")
    ia = read_ia(paths.raw_ia)
    namespaces = list(data_cfg["namespaces"].keys())

    plot_labels_per_protein(
        labels_full, graph, namespaces, out_dir / "labels_per_protein", formats=formats, dpi=dpi
    )
    plot_ia_by_depth(graph, ia, namespaces, out_dir / "ia_by_depth", formats=formats, dpi=dpi)
    plot_topk_ia_coverage(
        labels_full,
        graph,
        ia,
        namespaces,
        eda_cfg.get("top_k_curve_grid", [100, 500, 1500, 3000]),
        out_dir / "topk_ia_coverage",
        formats=formats,
        dpi=dpi,
    )
    plot_split_diagnostics(splits, out_dir / "split_diagnostics", formats=formats, dpi=dpi)

    summary = {
        "n_proteins": int(labels_full.shape[0]),
        "n_go_terms": len(graph.term_ids),
        "n_clusters": int(splits["cluster_id"].nunique()),
        "outer_fold_counts": splits["outer_fold"].value_counts().sort_index().to_dict(),
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved EDA artifacts to %s", out_dir)


if __name__ == "__main__":
    main()
