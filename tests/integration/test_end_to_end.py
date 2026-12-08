"""End-to-end integration test covering Data -> EDA -> Nested OOF -> Baselines -> RL -> Report."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from rl_f1max.baselines.thresholds import fit_global_threshold
from rl_f1max.config.schemas import RLConfig, TrainingConfig
from rl_f1max.data.annotations import build_label_matrix, read_annotations
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import select_topk_label_space
from rl_f1max.data.splitting import build_nested_splits
from rl_f1max.evaluation.bootstrap import paired_bootstrap_fmax
from rl_f1max.evaluation.fmax import weighted_fmax, weighted_pr_curve
from rl_f1max.features.state_builder import PolicyStateBuilder
from rl_f1max.models.losses import build_loss
from rl_f1max.models.mlp import BaseMLP
from rl_f1max.rl.action_space import ActionSpaceMode, ThresholdActionSpace
from rl_f1max.rl.calibration import calibrate_and_propagate
from rl_f1max.rl.environment import ContextualBanditEnv
from rl_f1max.rl.policy_network import BetaPolicyNetwork
from rl_f1max.rl.reinforce import REINFORCEAgent
from rl_f1max.rl.trainer import RLTrainer
from rl_f1max.training.nested_oof import run_nested_oof
from rl_f1max.visualization.eda_plots import plot_ia_by_depth, plot_split_diagnostics
from rl_f1max.visualization.evaluation_plots import plot_bootstrap_forest, plot_pr_curves
from rl_f1max.visualization.policy_plots import plot_learned_thresholds
from rl_f1max.visualization.training_plots import plot_rl_convergence


def test_end_to_end_mini_pipeline(small_obo: Path, tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    graph = GOGraph.from_obo(small_obo)
    bp_terms = ["GO:0000002", "GO:0000003", "GO:0000004"]

    # 1. Create synthetic annotations for 16 proteins across 8 clusters.
    proteins = [f"P{i:02d}" for i in range(16)]
    lines = ["EntryID\tterm\taspect\n"]
    for pid in proteins:
        chosen = rng.choice(bp_terms, size=int(rng.integers(1, 3)), replace=False)
        for term in chosen:
            lines.append(f"{pid}\t{term}\tP\n")
    terms_path = tmp_path / "train_terms.tsv"
    terms_path.write_text("".join(lines), encoding="utf-8")

    labels_full, ordered_proteins = build_label_matrix(read_annotations(terms_path), graph)
    ia = {"GO:0000001": 0.0, "GO:0000002": 1.0, "GO:0000003": 2.0, "GO:0000004": 3.0}
    space = select_topk_label_space(
        graph, labels_full, ia, namespace="biological_process", top_k=4, depth_bin_edges=(0, 1, 2)
    )
    cluster_map = {pid: f"C{i // 2}" for i, pid in enumerate(ordered_proteins)}
    splits = build_nested_splits(ordered_proteins, cluster_map, n_outer_folds=2, n_inner_folds=2)

    # 2. EDA plots smoke test.
    eda_files = plot_ia_by_depth(graph, ia, ["biological_process"], tmp_path / "eda_ia")
    eda_files += plot_split_diagnostics(splits, tmp_path / "eda_splits")
    assert all(p.exists() for p in eda_files)

    # 3. Nested OOF base MLP training.
    emb = rng.normal(size=(len(ordered_proteins), 12)).astype(np.float32)
    topk_idx = np.asarray(space.graph_indices, dtype=np.int64)
    topk_ia = np.asarray(space.ia_weights, dtype=np.float64)
    depth_bins = np.asarray(space.depth_bins, dtype=np.int64)
    labels_topk = labels_full[:, topk_idx].tocsr()

    oof_results = run_nested_oof(
        splits=splits,
        embeddings=emb,
        labels_topk=labels_topk,
        graph=graph,
        topk_graph_indices=topk_idx,
        topk_ia_weights=topk_ia,
        model_factory=lambda: BaseMLP(input_dim=12, output_dim=topk_idx.size, hidden_dims=(16,)),
        loss_factory=lambda: build_loss({"name": "bce"}),
        training_config=TrainingConfig(epochs=2, batch_size=4, eval_batch_size=8, use_amp=False),
        seed=0,
        device="cpu",
    )
    assert len(oof_results) == 2

    # 4. Fit RL policy on fold 0 OOF and compare against Global threshold on outer test 0.
    fold0 = oof_results[0]
    y_tr = labels_topk[fold0.train_indices].toarray().astype(bool)
    y_te = labels_topk[fold0.test_indices].toarray().astype(bool)

    builder = PolicyStateBuilder(pca_dim=4, top_taxa=2, n_depth_bins=3, random_state=0)
    tr_states = builder.fit_transform(
        fold0.oof_probs,
        depth_bins=depth_bins,
        embeddings=emb[fold0.train_indices],
        taxa=splits["taxon_id"].iloc[fold0.train_indices].tolist(),
    )
    te_states = builder.transform(
        fold0.test_probs,
        depth_bins=depth_bins,
        embeddings=emb[fold0.test_indices],
        taxa=splits["taxon_id"].iloc[fold0.test_indices].tolist(),
    )

    g_tau = fit_global_threshold(fold0.oof_probs, y_tr, topk_ia, graph, topk_idx)
    action_space = ThresholdActionSpace(
        ActionSpaceMode.PER_DEPTH, depth_bins=depth_bins, n_depth_bins=3
    )
    env = ContextualBanditEnv(
        states=tr_states,
        probs=fold0.oof_probs,
        truth_topk=y_tr,
        topk_ia_weights=topk_ia,
        action_space=action_space,
        global_threshold=g_tau,
        graph=graph,
        topk_graph_indices=topk_idx,
    )
    rl_cfg = RLConfig(action_mode="per_depth", hidden_dims=(16,), batch_size=4, epochs=3)
    agent = REINFORCEAgent(
        BetaPolicyNetwork(env.state_dim, action_space.action_dim, hidden_dims=(16,)),
        rl_cfg,
        device="cpu",
    )
    rl_res = RLTrainer(agent, rl_cfg).fit(
        env,
        val_states=tr_states,
        val_probs=fold0.oof_probs,
        val_truth_topk=y_tr,
        topk_ia_weights=topk_ia,
        graph=graph,
        topk_graph_indices=topk_idx,
    )

    te_u = agent.predict_unit_actions(te_states)
    te_tau_compact = action_space.unit_to_tau(te_u)
    rl_scores = calibrate_and_propagate(
        fold0.test_probs,
        action_space.expand_to_terms(te_tau_compact, topk_idx.size),
        graph,
        topk_idx,
    )
    global_scores = graph.propagate_max(fold0.test_probs, topk_idx)

    # 5. Evaluate, bootstrap, and render all diagnostic & paper figures.
    assert 0.0 <= weighted_fmax(rl_scores, y_te, topk_ia).fmax <= 1.0
    boot = paired_bootstrap_fmax(rl_scores, global_scores, y_te, topk_ia, n_resamples=30, seed=0)
    assert np.isfinite(boot.delta_observed)

    figs = plot_rl_convergence(pd.DataFrame([asdict(r) for r in rl_res.history]), tmp_path / "fig2")
    figs += plot_learned_thresholds(
        te_tau_compact, num_true_labels=y_te.sum(axis=1), output_stem=tmp_path / "fig3"
    )
    figs += plot_bootstrap_forest({"RL vs Global": boot}, tmp_path / "fig_boot")
    figs += plot_pr_curves(
        {
            "RL": weighted_pr_curve(rl_scores, y_te, topk_ia),
            "Global": weighted_pr_curve(global_scores, y_te, topk_ia),
        },
        tmp_path / "fig_pr",
    )
    assert all(p.exists() for p in figs)
