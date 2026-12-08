"""Stage 4B: Train RL REINFORCE threshold policy (Action A/B & ablations) on OOF folds."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rl_f1max.baselines.thresholds import fit_global_threshold
from rl_f1max.config.loader import deep_merge, load_yaml, save_yaml
from rl_f1max.config.schemas import PathsConfig, RLConfig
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
from rl_f1max.rl.environment import ContextualBanditEnv
from rl_f1max.rl.policy_network import BetaPolicyNetwork
from rl_f1max.rl.reinforce import REINFORCEAgent
from rl_f1max.rl.trainer import RLTrainer
from rl_f1max.training.checkpoints import save_checkpoint
from rl_f1max.utils.logging import get_logger, write_run_manifest
from rl_f1max.utils.memory import get_memory_usage_mb
from rl_f1max.utils.naming import resolve_base_model, run_dir_name
from rl_f1max.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train RL threshold policy on nested OOF probs.")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--config", default="configs/rl/reinforce_depth.yaml")
    parser.add_argument(
        "--ablation",
        default=None,
        help="Optional ablation name defined in configs/rl/ablations.yaml",
    )
    parser.add_argument("--ablations-config", default="configs/rl/ablations.yaml")
    parser.add_argument("--oof-dir", required=True)
    parser.add_argument(
        "--base-model",
        default=None,
        help="Base model name (default: inferred from --oof-dir '<base_model>_<namespace>')",
    )
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--embedding-ids", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Run RL policy training and outer-test evaluation across folds."""
    args = parse_args()
    logger = get_logger("train_rl")
    paths = PathsConfig.from_dict(load_yaml(args.paths))
    cfg = load_yaml(args.config)

    if args.ablation is not None:
        abl_suite = load_yaml(args.ablations_config).get("ablations", {})
        if args.ablation not in abl_suite:
            raise ValueError(
                f"unknown ablation {args.ablation!r}; available: {sorted(abl_suite.keys())}"
            )
        cfg = deep_merge(cfg, abl_suite[args.ablation])
        cfg["experiment_name"] = f"{cfg.get('experiment_name', 'rl')}__{args.ablation}"

    graph = GOGraph.from_obo(paths.raw_obo)
    labels_full = sp.load_npz(paths.processed_dir / "labels_full.npz").tocsr()
    splits = load_splits(paths.processed_dir / "splits.parquet")
    space = load_label_spaces(paths.processed_dir / "label_space.json")[args.namespace]
    aligned_emb = load_embeddings(args.embeddings, args.embedding_ids).align_to(
        splits["protein_id"].tolist()
    )
    taxa_all = splits["taxon_id"].astype(str).tolist()

    topk_idx = np.asarray(space.graph_indices, dtype=np.int64)
    topk_ia = np.asarray(space.ia_weights, dtype=np.float64)
    depth_bins = np.asarray(space.depth_bins, dtype=np.int64)
    labels_topk = labels_full[:, topk_idx].tocsr()

    all_ia = ia_weights(graph, read_ia(paths.raw_ia))
    ns_idx = graph.namespace_indices(args.namespace)
    full_gt_w = np.asarray(labels_full[:, ns_idx].astype(np.float64) @ all_ia[ns_idx]).ravel()

    rl_cfg = cfg["reinforce"]
    pol_cfg = cfg["policy"]
    state_cfg = cfg.get("state", {})
    rl_config = RLConfig(
        action_mode=str(cfg.get("action_mode", "per_depth")),
        tau_min=float(cfg.get("tau_min", 0.05)),
        tau_max=float(cfg.get("tau_max", 0.95)),
        temperature=float(cfg.get("temperature", 1.0)),
        use_tpr_in_reward=bool(cfg.get("use_tpr_in_reward", True)),
        hidden_dims=tuple(int(x) for x in pol_cfg.get("hidden_dims", [128, 64])),
        dropout=float(pol_cfg.get("dropout", 0.1)),
        batch_size=int(rl_cfg.get("batch_size", 256)),
        epochs=int(rl_cfg.get("epochs", 40)),
        lr=float(rl_cfg.get("lr", 5e-4)),
        weight_decay=float(rl_cfg.get("weight_decay", 1e-4)),
        grad_clip=float(rl_cfg.get("grad_clip", 1.0)),
        entropy_coef=float(rl_cfg.get("entropy_coef", 0.01)),
        entropy_coef_end=float(rl_cfg.get("entropy_coef_end", 0.001)),
        normalize_advantage=bool(rl_cfg.get("normalize_advantage", True)),
        advantage_clip=rl_cfg.get("advantage_clip", 5.0),
        eval_every=int(rl_cfg.get("eval_every", 1)),
        n_action_samples=int(rl_cfg.get("n_action_samples", 4)),
        warm_start_global=bool(rl_cfg.get("warm_start_global", True)),
        init_concentration=float(rl_cfg.get("init_concentration", 12.0)),
    )

    action_space = ThresholdActionSpace(
        rl_config.action_mode,
        tau_min=rl_config.tau_min,
        tau_max=rl_config.tau_max,
        depth_bins=depth_bins,
        n_depth_bins=int(depth_bins.max()) + 1,
    )

    base_model = resolve_base_model(args.base_model, args.oof_dir, args.namespace)
    method = str(cfg.get("experiment_name", "rl"))
    exp_name = run_dir_name(base_model, method, args.namespace)
    run_dir = paths.runs_dir / exp_name / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = Path(args.oof_dir) / f"seed_{args.seed}"
    records: list[dict[str, object]] = []

    for fold_dir in sorted(seed_dir.glob("outer_*")):
        outer_k = int(fold_dir.name.split("_")[-1])
        seed_everything(args.seed * 100 + outer_k)
        train_idx = np.load(fold_dir / "train_indices.npy")
        test_idx = np.load(fold_dir / "test_indices.npy")
        oof_probs = np.load(fold_dir / "oof_probs.npy")
        test_probs = np.load(fold_dir / "test_probs.npy")

        y_train = labels_topk[train_idx].toarray().astype(bool)
        y_test = labels_topk[test_idx].toarray().astype(bool)
        gt_train = full_gt_w[train_idx]
        gt_test = full_gt_w[test_idx]

        # Split OOF train into RL-train and RL-val using inner_fold_{k} == 0 (no cluster leakage).
        inner_vals = splits[f"inner_fold_{outer_k}"].to_numpy()[train_idx]
        rl_val_mask = inner_vals == 0
        rl_tr_mask = ~rl_val_mask

        builder = PolicyStateBuilder(
            use_embedding_pca=bool(state_cfg.get("use_embedding_pca", True)),
            use_taxon=bool(state_cfg.get("use_taxon", True)),
            n_depth_bins=int(depth_bins.max()) + 1,
            random_state=args.seed,
        )
        tr_states = builder.fit_transform(
            oof_probs[rl_tr_mask],
            depth_bins=depth_bins,
            embeddings=aligned_emb[train_idx[rl_tr_mask]],
            taxa=[taxa_all[i] for i in train_idx[rl_tr_mask]],
        )
        val_states = builder.transform(
            oof_probs[rl_val_mask],
            depth_bins=depth_bins,
            embeddings=aligned_emb[train_idx[rl_val_mask]],
            taxa=[taxa_all[i] for i in train_idx[rl_val_mask]],
        )
        test_states = builder.transform(
            test_probs,
            depth_bins=depth_bins,
            embeddings=aligned_emb[test_idx],
            taxa=[taxa_all[i] for i in test_idx],
        )

        g_tau = fit_global_threshold(
            oof_probs[rl_tr_mask],
            y_train[rl_tr_mask],
            topk_ia,
            graph,
            topk_idx,
            full_gt_weights=gt_train[rl_tr_mask],
        )
        env = ContextualBanditEnv(
            states=tr_states,
            probs=oof_probs[rl_tr_mask],
            truth_topk=y_train[rl_tr_mask],
            topk_ia_weights=topk_ia,
            action_space=action_space,
            global_threshold=g_tau,
            graph=graph,
            topk_graph_indices=topk_idx,
            full_gt_weights=gt_train[rl_tr_mask],
            use_tpr_in_reward=rl_config.use_tpr_in_reward,
        )

        policy = BetaPolicyNetwork(
            state_dim=env.state_dim,
            action_dim=action_space.action_dim,
            hidden_dims=rl_config.hidden_dims,
            dropout=rl_config.dropout,
        )
        agent = REINFORCEAgent(policy, rl_config)
        trainer = RLTrainer(agent, rl_config)
        res = trainer.fit(
            env,
            val_states=val_states,
            val_probs=oof_probs[rl_val_mask],
            val_truth_topk=y_train[rl_val_mask],
            topk_ia_weights=topk_ia,
            graph=graph,
            topk_graph_indices=topk_idx,
            val_full_gt_weights=gt_train[rl_val_mask],
            seed=args.seed * 10 + outer_k,
        )

        test_u = agent.predict_unit_actions(test_states)
        test_tau_compact = action_space.unit_to_tau(test_u)
        test_tau_terms = action_space.expand_to_terms(test_tau_compact, test_probs.shape[1])
        test_scores = calibrate_and_propagate(
            test_probs, test_tau_terms, graph, topk_idx, temperature=rl_config.temperature
        )
        eval_res = weighted_fmax(test_scores, y_test, topk_ia, gt_weights=gt_test)
        records.append(
            {
                "method": method,
                "namespace": args.namespace,
                "seed": args.seed,
                "outer_fold": outer_k,
                "fmax": eval_res.fmax,
                "coverage": eval_res.coverage,
                "best_epoch": res.best_epoch,
            }
        )

        fold_out = run_dir / f"outer_{outer_k}"
        fold_out.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            agent.policy,
            fold_out / "best_policy.pt",
            metadata={"best_epoch": res.best_epoch, "val_fmax": res.best_val_fmax},
        )
        pd.DataFrame([asdict(r) for r in res.history]).to_csv(
            fold_out / "rl_history.csv", index=False
        )
        np.save(fold_out / "test_tau.npy", test_tau_compact)
        np.save(fold_out / "test_scores.npy", test_scores)

    save_yaml(cfg, run_dir / "config_resolved.yaml")
    to_metrics_frame(records, base_model=base_model).to_csv(run_dir / "metrics.csv", index=False)
    write_run_manifest(
        run_dir,
        experiment_name=exp_name,
        seed=args.seed,
        config=cfg,
        extra={
            "memory_mb": get_memory_usage_mb(),
            "base_model": base_model,
            "method": method,
            "oof_dir": str(args.oof_dir),
        },
    )
    logger.info("Finished RL policy training for %s -> %s", exp_name, run_dir)


if __name__ == "__main__":
    main()
