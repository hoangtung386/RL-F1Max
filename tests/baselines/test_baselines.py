"""Tests for reference baselines, threshold baselines, oracle solver, and supervised policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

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
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.rl.action_space import ActionSpaceMode, ThresholdActionSpace


def test_naive_and_knn_baselines() -> None:
    labels = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1]], dtype=np.float32)
    naive = NaiveBaseline().fit(labels)
    pred_n = naive.predict(2)
    np.testing.assert_allclose(pred_n[0], [2 / 3, 1 / 3, 2 / 3])

    emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    knn = KNNEmbeddingBaseline(k=1).fit(emb, labels)
    pred_k = knn.predict(np.array([[0.0, 1.0]], dtype=np.float32))
    np.testing.assert_allclose(pred_k, [[0.0, 0.0, 1.0]])


def test_oracle_finds_hand_computed_optimal_threshold() -> None:
    # Protein 0: probs [0.8, 0.3], truth [True, False] -> tau in (0.3, 0.8] gives F1 = 1.0
    # Protein 1: probs [0.2, 0.9], truth [True, True]  -> tau <= 0.2 gives F1 = 1.0
    probs = np.array([[0.8, 0.3], [0.2, 0.9]], dtype=np.float32)
    truth = np.array([[True, False], [True, True]])
    weights = np.array([1.0, 1.0])
    space = ThresholdActionSpace(ActionSpaceMode.SCALAR, tau_min=0.05, tau_max=0.95)

    oracle = compute_oracle_thresholds(probs, truth, weights, space, grid_step=0.05, use_tpr=False)
    assert 0.3 < oracle[0, 0] <= 0.8
    assert oracle[1, 0] <= 0.2 + 1e-6


def test_threshold_baselines_and_supervised_trainer(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    idx = graph.index_of(["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"])
    weights = np.array([0.0, 1.0, 2.0, 3.0])
    depth_bins = graph.depth_bins(idx, bin_edges=(0, 1, 2))

    rng = np.random.default_rng(1)
    probs = rng.random((16, 4)).astype(np.float32)
    truth = graph.propagate_max((probs > 0.5).astype(np.float32), idx) > 0

    g_tau = fit_global_threshold(probs, truth, weights, graph, idx)
    assert 0.01 <= g_tau <= 0.99

    pc_tau = fit_per_class_thresholds(probs, truth, global_threshold=g_tau, min_positives=1)
    assert pc_tau.shape == (4,)

    pd_tau = fit_per_depth_thresholds(
        probs, truth, weights, depth_bins, graph, idx, global_threshold=g_tau, n_depth_bins=3
    )
    assert pd_tau.shape == (3,)

    space = ThresholdActionSpace(ActionSpaceMode.PER_DEPTH, depth_bins=depth_bins, n_depth_bins=3)
    oracle = compute_oracle_thresholds(
        probs, truth, weights, space, graph=graph, topk_graph_indices=idx, grid_step=0.1
    )
    states = rng.normal(size=(16, 6)).astype(np.float32)
    net = SupervisedThresholdNetwork(state_dim=6, action_dim=3, hidden_dims=(16,))
    trainer = SupervisedPolicyTrainer(net, epochs=3, batch_size=8, device="cpu")
    res = trainer.fit(
        train_states=states[:12],
        train_oracle_tau=oracle[:12],
        action_space=space,
        val_states=states[12:],
        val_probs=probs[12:],
        val_truth_topk=truth[12:],
        topk_ia_weights=weights,
        graph=graph,
        topk_graph_indices=idx,
    )
    assert res.best_epoch >= 1
    assert 0.0 <= res.best_val_fmax <= 1.0 + 1e-6
    assert 0.0 <= res.best_val_coverage <= 1.0
