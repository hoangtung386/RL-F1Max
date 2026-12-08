"""Stage 4A: Fit and evaluate reference, post-hoc threshold, and supervised oracle baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rl_f1max.baselines.oracle import compute_oracle_thresholds
from rl_f1max.baselines.reference import KNNEmbeddingBaseline, NaiveBaseline
from rl_f1max.baselines.supervised_policy import (
    SupervisedPolicyTrainer,
    SupervisedThresholdNetwork,
)
from rl_f1max.baselines.thresholds import (
    fit_global_threshold,
    fit_per_class_thresholds,
    fit_per_depth_thresholds,
)
from rl_f1max.config.loader import load_yaml, save_yaml
from rl_f1max.config.schemas import PathsConfig
from rl_f1max.data.annotations import ia_weights, read_ia
from rl_f1max.data.embeddings import load_embeddings
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import load_label_spaces
from rl_f1max.data.splitting import load_splits
from rl_f1max.evaluation.fmax import weighted_fmax
from rl_f1max.evaluation.metrics import to_metrics_frame
from rl_f1max.features.state_builder import PolicyStateBuilder
from rl_f1max.rl.action_space import ThresholdActionSpace
from rl_f1max.rl.calibration import calibrate_and_propagate
from rl_f1max.training.checkpoints import save_checkpoint
from rl_f1max.utils.logging import get_logger, write_run_manifest
from rl_f1max.utils.naming import BASELINES_GROUP, resolve_base_model, run_dir_name
from rl_f1max.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run reference, threshold, and supervised oracle baselines."
    )
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--thresholds-config", default="configs/baselines/thresholds.yaml")
    parser.add_argument("--reference-config", default="configs/baselines/reference.yaml")
    parser.add_argument("--supervised-config", default="configs/baselines/supervised_oracle.yaml")
    parser.add_argument("--oof-dir", required=True, help="Directory containing seed_*/outer_* OOF")
    parser.add_argument(
        "--base-model",
        default=None,
        help="Base model name (default: inferred from --oof-dir '<base_model>_<namespace>')",
    )
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embeddings", default=None, help="Embeddings .npy for kNN & Supervised")
    parser.add_argument("--embedding-ids", default=None)
    return parser.parse_args()


def main() -> None:
    """Evaluate all baselines on each outer fold without data leakage."""
    args = parse_args()
    logger = get_logger("baselines")
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    thr_cfg = load_yaml(args.thresholds_config)
    ref_cfg = load_yaml(args.reference_config)
    sup_cfg = load_yaml(args.supervised_config)

    graph = GOGraph.from_obo(paths.raw_obo)
    labels_full = sp.load_npz(paths.processed_dir / "labels_full.npz").tocsr()
    splits = load_splits(paths.processed_dir / "splits.parquet")
    space = load_label_spaces(paths.processed_dir / "label_space.json")[args.namespace]
    taxa_all = splits["taxon_id"].astype(str).tolist()

    topk_idx = np.asarray(space.graph_indices, dtype=np.int64)
    topk_ia = np.asarray(space.ia_weights, dtype=np.float64)
    depth_bins = np.asarray(space.depth_bins, dtype=np.int64)
    n_depth_bins = int(depth_bins.max()) + 1
    labels_topk = labels_full[:, topk_idx].tocsr()

    all_ia = ia_weights(graph, read_ia(paths.raw_ia))
    ns_idx = graph.namespace_indices(args.namespace)
    full_gt_w = np.asarray(labels_full[:, ns_idx].astype(np.float64) @ all_ia[ns_idx]).ravel()

    aligned_emb = None
    if args.embeddings and args.embedding_ids:
        aligned_emb = load_embeddings(args.embeddings, args.embedding_ids).align_to(
            splits["protein_id"].tolist()
        )

    seed_dir = Path(args.oof_dir) / f"seed_{args.seed}"
    base_model = resolve_base_model(args.base_model, args.oof_dir, args.namespace)
    exp_name = run_dir_name(base_model, BASELINES_GROUP, args.namespace)
    run_dir = paths.runs_dir / exp_name / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    temp = float(thr_cfg.get("temperature", 1.0))

    for fold_dir in sorted(seed_dir.glob("outer_*")):
        outer_k = int(fold_dir.name.split("_")[-1])
        seed_everything(args.seed * 100 + outer_k)
        fold_out = run_dir / f"outer_{outer_k}"
        fold_out.mkdir(parents=True, exist_ok=True)

        train_idx = np.load(fold_dir / "train_indices.npy")
        test_idx = np.load(fold_dir / "test_indices.npy")
        oof_probs = np.load(fold_dir / "oof_probs.npy")
        test_probs = np.load(fold_dir / "test_probs.npy")

        y_train = labels_topk[train_idx].toarray().astype(bool)
        y_test = labels_topk[test_idx].toarray().astype(bool)
        gt_train = full_gt_w[train_idx]
        gt_test = full_gt_w[test_idx]

        # 1. Global threshold baseline
        g_tau = fit_global_threshold(
            oof_probs, y_train, topk_ia, graph, topk_idx, full_gt_weights=gt_train
        )
        global_scores = graph.propagate_max(test_probs, topk_idx)
        np.save(fold_out / "global_tau_scores.npy", global_scores)
        res_g = weighted_fmax(global_scores, y_test, topk_ia, gt_weights=gt_test)
        records.append(
            {
                "method": "global_tau",
                "namespace": args.namespace,
                "seed": args.seed,
                "outer_fold": outer_k,
                "fmax": res_g.fmax,
                "coverage": res_g.coverage,
            }
        )

        # 2. Per-class threshold baseline
        pc_cfg = thr_cfg.get("per_class", {})
        pc_tau = fit_per_class_thresholds(
            oof_probs,
            y_train,
            global_threshold=g_tau,
            tau_min=float(thr_cfg.get("tau_min", 0.05)),
            tau_max=float(thr_cfg.get("tau_max", 0.95)),
            shrinkage_strength=float(pc_cfg.get("shrinkage_strength", 10.0)),
            min_positives=int(pc_cfg.get("min_positives", 5)),
        )
        pc_scores = calibrate_and_propagate(
            test_probs, pc_tau[None, :], graph, topk_idx, temperature=temp
        )
        np.save(fold_out / "per_class_tau_scores.npy", pc_scores)
        res_pc = weighted_fmax(pc_scores, y_test, topk_ia, gt_weights=gt_test)
        records.append(
            {
                "method": "per_class_tau",
                "namespace": args.namespace,
                "seed": args.seed,
                "outer_fold": outer_k,
                "fmax": res_pc.fmax,
                "coverage": res_pc.coverage,
            }
        )

        # 3. Per-depth threshold baseline
        pd_cfg = thr_cfg.get("per_depth", {})
        pd_tau = fit_per_depth_thresholds(
            oof_probs,
            y_train,
            topk_ia,
            depth_bins,
            graph,
            topk_idx,
            global_threshold=g_tau,
            n_depth_bins=n_depth_bins,
            max_rounds=int(pd_cfg.get("max_coordinate_rounds", 3)),
            grid_step=float(pd_cfg.get("grid_step", 0.05)),
            temperature=temp,
            full_gt_weights=gt_train,
        )
        pd_scores = calibrate_and_propagate(
            test_probs, pd_tau[depth_bins][None, :], graph, topk_idx, temperature=temp
        )
        np.save(fold_out / "per_depth_tau_scores.npy", pd_scores)
        res_pd = weighted_fmax(pd_scores, y_test, topk_ia, gt_weights=gt_test)
        records.append(
            {
                "method": "per_depth_tau",
                "namespace": args.namespace,
                "seed": args.seed,
                "outer_fold": outer_k,
                "fmax": res_pd.fmax,
                "coverage": res_pd.coverage,
            }
        )

        # 4. Supervised Oracle Regression baseline (H2) when embeddings are provided
        if aligned_emb is not None:
            inner_vals = splits[f"inner_fold_{outer_k}"].to_numpy()[train_idx]
            val_mask = inner_vals == 0
            tr_mask = ~val_mask

            builder = PolicyStateBuilder(n_depth_bins=n_depth_bins, random_state=args.seed)
            tr_states = builder.fit_transform(
                oof_probs[tr_mask],
                depth_bins=depth_bins,
                embeddings=aligned_emb[train_idx[tr_mask]],
                taxa=[taxa_all[i] for i in train_idx[tr_mask]],
            )
            val_states = builder.transform(
                oof_probs[val_mask],
                depth_bins=depth_bins,
                embeddings=aligned_emb[train_idx[val_mask]],
                taxa=[taxa_all[i] for i in train_idx[val_mask]],
            )
            test_states = builder.transform(
                test_probs,
                depth_bins=depth_bins,
                embeddings=aligned_emb[test_idx],
                taxa=[taxa_all[i] for i in test_idx],
            )

            action_space = ThresholdActionSpace(
                str(sup_cfg.get("action_mode", "per_depth")),
                tau_min=float(sup_cfg.get("tau_min", 0.05)),
                tau_max=float(sup_cfg.get("tau_max", 0.95)),
                depth_bins=depth_bins,
                n_depth_bins=n_depth_bins,
            )
            oracle_tau = compute_oracle_thresholds(
                oof_probs[tr_mask],
                y_train[tr_mask],
                topk_ia,
                action_space,
                graph=graph,
                topk_graph_indices=topk_idx,
                full_gt_weights=gt_train[tr_mask],
                grid_step=float(sup_cfg.get("oracle_grid_step", 0.02)),
                coordinate_rounds=int(sup_cfg.get("oracle_coordinate_rounds", 2)),
                use_tpr=bool(sup_cfg.get("use_tpr_in_oracle", True)),
                default_tau=g_tau,
            )

            sup_model_cfg = sup_cfg.get("model", {})
            sup_train_cfg = sup_cfg.get("training", {})
            sup_net = SupervisedThresholdNetwork(
                state_dim=tr_states.shape[1],
                action_dim=action_space.action_dim,
                hidden_dims=sup_model_cfg.get("hidden_dims", [128, 64]),
                dropout=float(sup_model_cfg.get("dropout", 0.1)),
            )
            sup_trainer = SupervisedPolicyTrainer(
                sup_net,
                lr=float(sup_train_cfg.get("lr", 1e-3)),
                weight_decay=float(sup_train_cfg.get("weight_decay", 1e-4)),
                batch_size=int(sup_train_cfg.get("batch_size", 256)),
                epochs=int(sup_train_cfg.get("epochs", 40)),
                loss_name=str(sup_train_cfg.get("loss", "huber")),
                temperature=float(sup_cfg.get("temperature", 1.0)),
            )
            sup_res = sup_trainer.fit(
                train_states=tr_states,
                train_oracle_tau=oracle_tau,
                action_space=action_space,
                val_states=val_states,
                val_probs=oof_probs[val_mask],
                val_truth_topk=y_train[val_mask],
                topk_ia_weights=topk_ia,
                graph=graph,
                topk_graph_indices=topk_idx,
                val_full_gt_weights=gt_train[val_mask],
                seed=args.seed * 10 + outer_k,
            )
            pd.DataFrame(
                {
                    "epoch": np.arange(1, len(sup_res.val_fmax_history) + 1),
                    "train_loss": sup_res.train_losses,
                    "val_fmax": sup_res.val_fmax_history,
                }
            ).to_csv(fold_out / "oracle_history.csv", index=False)
            save_checkpoint(
                sup_net,
                fold_out / "best_supervised_policy.pt",
                metadata={"best_epoch": sup_res.best_epoch, "val_fmax": sup_res.best_val_fmax},
            )

            sup_u = sup_trainer.predict_unit_actions(test_states)
            sup_tau_terms = action_space.expand_to_terms(
                action_space.unit_to_tau(sup_u), test_probs.shape[1]
            )
            sup_scores = calibrate_and_propagate(
                test_probs,
                sup_tau_terms,
                graph,
                topk_idx,
                temperature=float(sup_cfg.get("temperature", 1.0)),
            )
            np.save(fold_out / "supervised_oracle_scores.npy", sup_scores)
            res_sup = weighted_fmax(sup_scores, y_test, topk_ia, gt_weights=gt_test)
            records.append(
                {
                    "method": "supervised_oracle",
                    "namespace": args.namespace,
                    "seed": args.seed,
                    "outer_fold": outer_k,
                    "fmax": res_sup.fmax,
                    "coverage": res_sup.coverage,
                }
            )

        # 5. Naive & kNN reference baselines
        if ref_cfg.get("naive", {}).get("enabled", True):
            naive_scores = graph.propagate_max(
                NaiveBaseline().fit(labels_topk[train_idx]).predict(test_idx.size), topk_idx
            )
            res_n = weighted_fmax(naive_scores, y_test, topk_ia, gt_weights=gt_test)
            records.append(
                {
                    "method": "naive",
                    "namespace": args.namespace,
                    "seed": args.seed,
                    "outer_fold": outer_k,
                    "fmax": res_n.fmax,
                    "coverage": res_n.coverage,
                }
            )
        if aligned_emb is not None and ref_cfg.get("knn", {}).get("enabled", True):
            knn_cfg = ref_cfg["knn"]
            knn = KNNEmbeddingBaseline(
                k=int(knn_cfg.get("k", 10)),
                batch_size=int(knn_cfg.get("batch_size", 512)),
            ).fit(aligned_emb[train_idx], labels_topk[train_idx])
            knn_scores = graph.propagate_max(knn.predict(aligned_emb[test_idx]), topk_idx)
            res_k = weighted_fmax(knn_scores, y_test, topk_ia, gt_weights=gt_test)
            records.append(
                {
                    "method": "knn_embedding",
                    "namespace": args.namespace,
                    "seed": args.seed,
                    "outer_fold": outer_k,
                    "fmax": res_k.fmax,
                    "coverage": res_k.coverage,
                }
            )

    resolved = {"thresholds": thr_cfg, "reference": ref_cfg, "supervised": sup_cfg}
    save_yaml(resolved, run_dir / "config_resolved.yaml")
    to_metrics_frame(records, base_model=base_model).to_csv(run_dir / "metrics.csv", index=False)
    write_run_manifest(
        run_dir,
        experiment_name=exp_name,
        seed=args.seed,
        config=resolved,
        extra={"base_model": base_model, "oof_dir": str(args.oof_dir)},
    )
    logger.info("Saved baseline results to %s", run_dir / "metrics.csv")


if __name__ == "__main__":
    main()
