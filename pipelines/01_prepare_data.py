"""Stage 1: Parse GO OBO, propagate labels, select top-K spaces, and build fixed splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from rl_f1max.config.loader import load_yaml
from rl_f1max.config.schemas import PathsConfig
from rl_f1max.data.annotations import build_label_matrix, read_annotations, read_ia
from rl_f1max.data.fasta import read_fasta_lengths, read_taxonomy
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import save_label_spaces, select_topk_label_space
from rl_f1max.data.splitting import (
    build_nested_splits,
    read_mmseqs_clusters,
    run_mmseqs_clustering,
    save_splits,
)
from rl_f1max.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Prepare propagated CAFA 6 labels and splits.")
    parser.add_argument("--paths", default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument(
        "--clusters",
        default=None,
        help="Optional precomputed MMseqs2 *_cluster.tsv (skips running mmseqs).",
    )
    return parser.parse_args()


def main() -> None:
    """Run data preparation pipeline."""
    args = parse_args()
    logger = get_logger("prepare_data")
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    cfg = load_yaml(args.config)

    out_dir = paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    relations = tuple(cfg.get("obo_relations", ["is_a", "part_of"]))
    logger.info("Parsing GO OBO from %s with relations=%s", paths.raw_obo, relations)
    graph = GOGraph.from_obo(paths.raw_obo, relations=relations)

    logger.info("Reading annotations and propagating True Path Rule...")
    annotations = read_annotations(paths.raw_train_terms)
    labels_full, proteins = build_label_matrix(annotations, graph)
    sp.save_npz(out_dir / "labels_full.npz", labels_full)
    np.save(out_dir / "protein_ids.npy", np.asarray(proteins, dtype=str))

    ia = read_ia(paths.raw_ia)
    depth_edges = tuple(int(x) for x in cfg.get("depth_bin_edges", [2, 4, 6]))
    spaces = {}
    for ns, ns_cfg in cfg["namespaces"].items():
        space = select_topk_label_space(
            graph,
            labels_full,
            ia,
            namespace=ns,
            top_k=int(ns_cfg["top_k"]),
            depth_bin_edges=depth_edges,
            ensure_ancestor_closed=True,
        )
        spaces[ns] = space
        logger.info(
            "Namespace %s: %d terms (IA term cov=%.3f, ann cov=%.3f)",
            ns,
            len(space.term_ids),
            space.ia_coverage_terms,
            space.ia_coverage_annotations,
        )
    save_label_spaces(spaces, out_dir / "label_space.json")

    if args.clusters is not None:
        cluster_path = Path(args.clusters)
    else:
        clust_cfg = cfg.get("clustering", {})
        cluster_path = run_mmseqs_clustering(
            paths.raw_train_sequences,
            out_dir / "mmseqs" / "train",
            out_dir / "mmseqs" / "tmp",
            min_seq_id=float(clust_cfg.get("min_seq_id", 0.3)),
            coverage=float(clust_cfg.get("coverage", 0.8)),
            threads=int(clust_cfg.get("threads", 4)),
        )

    cluster_map = read_mmseqs_clusters(cluster_path)
    taxon_map = read_taxonomy(paths.raw_train_taxonomy)
    length_map = read_fasta_lengths(paths.raw_train_sequences)

    split_cfg = cfg.get("splits", {})
    splits_df = build_nested_splits(
        proteins,
        cluster_map,
        n_outer_folds=int(split_cfg.get("n_outer_folds", 5)),
        n_inner_folds=int(split_cfg.get("n_inner_folds", 4)),
        taxon_map=taxon_map,
        length_map=length_map,
    )
    splits_path = save_splits(splits_df, out_dir / "splits.parquet")
    logger.info("Saved fixed nested splits to %s (%d proteins)", splits_path, len(splits_df))


if __name__ == "__main__":
    main()
