"""Contextual Bandit (1-step MDP) environment for per-protein threshold selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from rl_f1max.data.go_graph import GOGraph
from rl_f1max.rl.action_space import ThresholdActionSpace
from rl_f1max.rl.reward import compute_per_protein_ia_f1


@dataclass(frozen=True)
class StepResult:
    """Vectorized feedback returned by :meth:`ContextualBanditEnv.step`.

    Attributes:
        rewards: Per-protein IA-weighted F1 reward ``R_i``, shape ``(B,)``.
        advantages: Baseline-subtracted advantage ``R_i - R_{global, i}``, shape ``(B,)``.
        has_prediction: Boolean indicator of whether protein ``i`` has positive predicted IA.
        empty_pred_rate: Fraction of batch proteins with zero predicted IA mass.
        mean_tau: Mean threshold value applied across the batch.
    """

    rewards: np.ndarray
    advantages: np.ndarray
    has_prediction: np.ndarray
    empty_pred_rate: float
    mean_tau: float


class ContextualBanditEnv:
    """Single-step RL environment over an OOF training split of proteins."""

    def __init__(
        self,
        *,
        states: np.ndarray,
        probs: np.ndarray,
        truth_topk: np.ndarray,
        topk_ia_weights: np.ndarray,
        action_space: ThresholdActionSpace,
        global_threshold: float,
        graph: GOGraph | None = None,
        topk_graph_indices: np.ndarray | None = None,
        full_gt_weights: np.ndarray | None = None,
        use_tpr_in_reward: bool = True,
    ) -> None:
        """Initialize the contextual bandit environment.

        Args:
            states: Standardized state matrix of shape ``(N, state_dim)``.
            probs: Base-model OOF probabilities of shape ``(N, K)``.
            truth_topk: Propagated boolean ground truth on top-K terms ``(N, K)``.
            topk_ia_weights: IA weights of top-K terms ``(K,)``.
            action_space: Scalar or per-depth threshold action space.
            global_threshold: Optimal global threshold on OOF used to compute ``R_global``.
            graph: Optional GO DAG for True Path Rule propagation inside the reward.
            topk_graph_indices: Node indices in ``graph`` for the ``K`` columns.
            full_gt_weights: Optional full ground-truth IA weights per protein ``(N,)``.
            use_tpr_in_reward: Toggle True Path Rule inside the reward (for ablations).
        """
        self.states = np.asarray(states, dtype=np.float32)
        self.probs = np.asarray(probs, dtype=np.float32)
        self.truth_topk = np.asarray(truth_topk, dtype=bool)
        self.topk_ia_weights = np.asarray(topk_ia_weights, dtype=np.float64)
        self.action_space = action_space
        self.global_threshold = float(global_threshold)
        self.use_tpr_in_reward = bool(use_tpr_in_reward)
        self.full_gt_weights = (
            np.asarray(full_gt_weights, dtype=np.float64) if full_gt_weights is not None else None
        )

        self.sub_ancestor_closure: sp.csr_matrix | None = None
        if self.use_tpr_in_reward and graph is not None and topk_graph_indices is not None:
            idx = np.asarray(topk_graph_indices, dtype=np.int64)
            self.sub_ancestor_closure = graph.ancestor_closure[idx][:, idx].tocsr()

        # Precompute per-protein global baseline reward R_{global, i} once.
        self.r_global, _ = compute_per_protein_ia_f1(
            self.probs,
            self.global_threshold,
            self.truth_topk,
            self.topk_ia_weights,
            full_gt_weights=self.full_gt_weights,
            sub_ancestor_closure=self.sub_ancestor_closure,
            use_tpr=self.use_tpr_in_reward,
        )

    @property
    def num_proteins(self) -> int:
        """Return total number of proteins in the environment."""
        return int(self.states.shape[0])

    @property
    def state_dim(self) -> int:
        """Return dimensionality of the context vector."""
        return int(self.states.shape[1])

    def step(self, batch_indices: np.ndarray, unit_actions: np.ndarray) -> StepResult:
        """Evaluate a batch of policy actions and return rewards and advantages.

        Args:
            batch_indices: 1-D integer indices selecting ``B`` proteins.
            unit_actions: Normalized Beta actions in ``(0, 1)``, shape ``(B, action_dim)``.

        Returns:
            :class:`StepResult` containing rewards, baseline advantages, and diagnostics.
        """
        idx = np.asarray(batch_indices, dtype=np.int64)
        tau_compact = self.action_space.unit_to_tau(unit_actions)
        tau_terms = self.action_space.expand_to_terms(tau_compact, self.probs.shape[1])

        gt_w = self.full_gt_weights[idx] if self.full_gt_weights is not None else None
        rewards, has_pred = compute_per_protein_ia_f1(
            self.probs[idx],
            tau_terms,
            self.truth_topk[idx],
            self.topk_ia_weights,
            full_gt_weights=gt_w,
            sub_ancestor_closure=self.sub_ancestor_closure,
            use_tpr=self.use_tpr_in_reward,
        )
        advantages = (rewards - self.r_global[idx]).astype(np.float32)
        empty_rate = float(1.0 - np.mean(has_pred))
        return StepResult(
            rewards=rewards,
            advantages=advantages,
            has_prediction=has_pred,
            empty_pred_rate=empty_rate,
            mean_tau=float(np.mean(tau_compact)),
        )
