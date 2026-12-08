"""Stage 3: Train base neural models under leak-free Nested OOF cross-validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from rl_f1max.config.loader import load_yaml, save_yaml
from rl_f1max.config.schemas import PathsConfig, TrainingConfig
from rl_f1max.data.annotations import ia_weights, read_ia
from rl_f1max.data.embeddings import load_embeddings
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import load_label_spaces
from rl_f1max.data.splitting import load_splits
from rl_f1max.models.losses import build_loss
from rl_f1max.models.mlp import BaseMLP
from rl_f1max.training.nested_oof import run_nested_oof
from rl_f1max.utils.logging import get_logger, write_run_manifest
from rl_f1max.utils.memory import get_memory_usage_mb


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train base MLP models with Nested OOF.")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument(
        "--config", required=True, help="Model YAML (e.g. configs/models/mlp_bce.yaml)"
    )
    parser.add_argument("--embeddings", required=True, help="Path to precomputed embeddings .npy")
    parser.add_argument("--embedding-ids", required=True, help="Path to matching protein IDs file")
    parser.add_argument("--namespace", required=True, help="Target GO namespace")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Optional seed override")
    return parser.parse_args()


def main() -> None:
    """Run Nested OOF base model training."""
    args = parse_args()
    logger = get_logger("train_base")
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    cfg = load_yaml(args.config)

    graph = GOGraph.from_obo(paths.raw_obo)
    labels_full = sp.load_npz(paths.processed_dir / "labels_full.npz").tocsr()
    splits = load_splits(paths.processed_dir / "splits.parquet")
    spaces = load_label_spaces(paths.processed_dir / "label_space.json")
    space = spaces[args.namespace]

    emb_store = load_embeddings(args.embeddings, args.embedding_ids, mmap=True)
    aligned_emb = emb_store.align_to(splits["protein_id"].tolist())

    topk_idx = np.asarray(space.graph_indices, dtype=np.int64)
    topk_ia = np.asarray(space.ia_weights, dtype=np.float64)
    labels_topk = labels_full[:, topk_idx].tocsr()

    # Full namespace ground-truth IA weight per protein ensures unbiased recall.
    all_ia = ia_weights(graph, read_ia(paths.raw_ia))
    ns_idx = graph.namespace_indices(args.namespace)
    full_gt_weights = np.asarray(labels_full[:, ns_idx].astype(np.float64) @ all_ia[ns_idx]).ravel()

    train_cfg_raw = cfg["training"]
    seeds = tuple(args.seeds) if args.seeds else tuple(train_cfg_raw.get("seeds", [0, 1, 2]))
    training_config = TrainingConfig(
        seeds=seeds,
        batch_size=int(train_cfg_raw.get("batch_size", 256)),
        eval_batch_size=int(train_cfg_raw.get("eval_batch_size", 512)),
        epochs=int(train_cfg_raw.get("epochs", 30)),
        lr=float(train_cfg_raw.get("lr", 1e-3)),
        weight_decay=float(train_cfg_raw.get("weight_decay", 1e-4)),
        grad_clip=float(train_cfg_raw.get("grad_clip", 1.0)),
        early_stopping_patience=int(train_cfg_raw.get("early_stopping_patience", 5)),
        use_amp=bool(train_cfg_raw.get("use_amp", True)),
        num_workers=int(train_cfg_raw.get("num_workers", 0)),
    )

    exp_name = f"{cfg.get('experiment_name', 'base')}_{args.namespace}"
    out_dir = Path(paths.oof_predictions_dir) / exp_name
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]

    for seed in seeds:
        logger.info("Running Nested OOF for %s (seed=%d)", exp_name, seed)
        results = run_nested_oof(
            splits=splits,
            embeddings=aligned_emb,
            labels_topk=labels_topk,
            graph=graph,
            topk_graph_indices=topk_idx,
            topk_ia_weights=topk_ia,
            model_factory=lambda: BaseMLP(
                input_dim=aligned_emb.shape[1],
                output_dim=topk_idx.size,
                hidden_dims=model_cfg.get("hidden_dims", [1024, 512]),
                dropout=float(model_cfg.get("dropout", 0.3)),
                norm=str(model_cfg.get("norm", "layer")),
                activation=str(model_cfg.get("activation", "gelu")),
                use_residual=bool(model_cfg.get("use_residual", True)),
            ),
            loss_factory=lambda: build_loss(loss_cfg, term_weights=topk_ia),
            training_config=training_config,
            seed=seed,
            full_gt_weights=full_gt_weights,
            output_dir=out_dir,
        )
        seed_dir = out_dir / f"seed_{seed}"
        save_yaml(cfg, seed_dir / "config_resolved.yaml")
        write_run_manifest(
            seed_dir,
            experiment_name=exp_name,
            seed=seed,
            config=cfg,
            extra={
                "outer_folds_completed": [r.outer_fold for r in results],
                "memory_mb": get_memory_usage_mb(),
            },
        )


if __name__ == "__main__":
    main()
