"""Tests for the Reinforcement Learning module (action space, reward, calibration, REINFORCE)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rl_f1max.config.schemas import RLConfig
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.rl.action_space import ActionSpaceMode, ThresholdActionSpace
from rl_f1max.rl.calibration import calibrate_and_propagate, thresholds_to_scores
from rl_f1max.rl.environment import ContextualBanditEnv
from rl_f1max.rl.policy_network import BetaPolicyNetwork
from rl_f1max.rl.reinforce import REINFORCEAgent
from rl_f1max.rl.reward import compute_per_protein_ia_f1
from rl_f1max.rl.trainer import RLTrainer


def test_thresholds_to_scores_preserves_decision_boundary() -> None:
    rng = np.random.default_rng(42)
    probs = rng.uniform(0.05, 0.95, size=(10, 6)).astype(np.float32)
    taus = rng.uniform(0.1, 0.9, size=(10, 6)).astype(np.float32)

    scores = thresholds_to_scores(probs, taus, temperature=1.0)
    np.testing.assert_array_equal(scores >= 0.5, probs >= taus)


def test_vectorized_reward_matches_hand_computation_with_and_without_tpr(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    # 0=root, 1=b, 2=c(part_of b, is_a root), 3=d(is_a b)
    idx = graph.index_of(["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"])
    sub_closure = graph.ancestor_closure[idx][:, idx].tocsr()
    weights = np.array([0.0, 1.0, 2.0, 3.0])

    # Protein 0 predicts only d (prob=0.9); truth has {root, b, d} (total IA = 4).
    # Without TPR: pred={d} -> pred_w=3, tp_w=3, gt_w=4 -> P=1.0, R=0.75, F1=6/7.
    # With TPR:    pred={root, b, d} -> pred_w=4, tp_w=4, gt_w=4 -> P=1.0, R=1.0, F1=1.0.
    probs = np.array([[0.1, 0.1, 0.1, 0.9]], dtype=np.float32)
    truth = np.array([[True, True, False, True]])

    f1_no_tpr, has_no_tpr = compute_per_protein_ia_f1(
        probs, 0.5, truth, weights, sub_ancestor_closure=sub_closure, use_tpr=False
    )
    f1_tpr, has_tpr = compute_per_protein_ia_f1(
        probs, 0.5, truth, weights, sub_ancestor_closure=sub_closure, use_tpr=True
    )
    assert has_no_tpr[0] and has_tpr[0]
    assert f1_no_tpr[0] == pytest.approx(6.0 / 7.0, abs=1e-6)
    assert f1_tpr[0] == pytest.approx(1.0, abs=1e-6)


def test_rl_trainer_runs_and_selects_checkpoint_by_oof_fmax(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    idx = graph.index_of(["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"])
    weights = np.array([0.0, 1.0, 2.0, 3.0])
    depth_bins = graph.depth_bins(idx, bin_edges=(0, 1, 2))

    rng = np.random.default_rng(123)
    probs = rng.random((20, 4)).astype(np.float32)
    truth = graph.propagate_max((probs > 0.45).astype(np.float32), idx) > 0
    states = rng.normal(size=(20, 8)).astype(np.float32)

    action_space = ThresholdActionSpace(
        ActionSpaceMode.PER_DEPTH,
        tau_min=0.05,
        tau_max=0.95,
        depth_bins=depth_bins,
        n_depth_bins=3,
    )
    env = ContextualBanditEnv(
        states=states[:14],
        probs=probs[:14],
        truth_topk=truth[:14],
        topk_ia_weights=weights,
        action_space=action_space,
        global_threshold=0.5,
        graph=graph,
        topk_graph_indices=idx,
        use_tpr_in_reward=True,
    )
    cfg = RLConfig(
        action_mode="per_depth",
        hidden_dims=(16,),
        batch_size=7,
        epochs=4,
        lr=1e-3,
        eval_every=1,
    )
    policy = BetaPolicyNetwork(state_dim=8, action_dim=3, hidden_dims=(16,))
    agent = REINFORCEAgent(policy, cfg, device="cpu")
    trainer = RLTrainer(agent, cfg)

    result = trainer.fit(
        env,
        val_states=states[14:],
        val_probs=probs[14:],
        val_truth_topk=truth[14:],
        topk_ia_weights=weights,
        graph=graph,
        topk_graph_indices=idx,
        seed=0,
    )
    # Epoch 0 (warm-start) plus 4 training epochs.
    assert len(result.history) == 5
    assert result.history[0].epoch == 0
    assert result.best_val_fmax >= max(row.val_fmax for row in result.history)

    # Verify calibration + propagation produces valid True-Path-consistent scores.
    val_u = agent.predict_unit_actions(states[14:])
    val_tau = action_space.expand_to_terms(action_space.unit_to_tau(val_u), 4)
    scores = calibrate_and_propagate(probs[14:], val_tau, graph, idx)
    # Root (col 0) must be >= all its descendants (cols 1, 2, 3).
    assert np.all(scores[:, 0] >= scores[:, 1] - 1e-6)
    assert np.all(scores[:, 0] >= scores[:, 3] - 1e-6)
