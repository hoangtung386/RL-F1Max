"""Vectorized oracle threshold solver for the H2 supervised baseline."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from rl_f1max.data.go_graph import GOGraph
from rl_f1max.rl.action_space import ActionSpaceMode, ThresholdActionSpace
from rl_f1max.rl.reward import compute_per_protein_ia_f1


def compute_oracle_thresholds(
    probs: np.ndarray,
    truth_topk: np.ndarray,
    topk_ia_weights: np.ndarray,
    action_space: ThresholdActionSpace,
    *,
    graph: GOGraph | None = None,
    topk_graph_indices: np.ndarray | None = None,
    full_gt_weights: np.ndarray | None = None,
    grid_step: float = 0.02,
    coordinate_rounds: int = 2,
    use_tpr: bool = True,
    default_tau: float = 0.5,
) -> np.ndarray:
    """Compute per-protein oracle thresholds maximizing deterministic IA-weighted F1.

    For ``ActionSpaceMode.SCALAR`` this performs an exact vectorized grid sweep over
    ``[tau_min, tau_max]``. For ``ActionSpaceMode.PER_DEPTH`` it initializes from the
    scalar oracle and runs vectorized coordinate ascent across the ``D`` depth bins.

    Args:
        probs: OOF probabilities of shape ``(N, K)``.
        truth_topk: Propagated boolean ground truth on top-K terms ``(N, K)``.
        topk_ia_weights: IA weights of top-K terms ``(K,)``.
        action_space: Scalar or per-depth threshold action space.
        graph: Optional GO DAG for True Path Rule propagation inside the reward.
        topk_graph_indices: Node indices in ``graph`` for top-K columns.
        full_gt_weights: Optional full ground-truth IA weights per protein.
        grid_step: Candidate threshold spacing.
        coordinate_rounds: Number of coordinate-ascent passes for per-depth mode.
        use_tpr: Apply True Path Rule when evaluating candidate thresholds.
        default_tau: Tie-breaking initial threshold when all candidates yield 0 F1.

    Returns:
        Float32 oracle threshold array of shape ``(N, action_dim)``.
    """
    n_proteins, n_terms = probs.shape
    grid = np.arange(action_space.tau_min, action_space.tau_max + 1e-9, grid_step, dtype=np.float32)
    sub_closure: sp.csr_matrix | None = None
    if use_tpr and graph is not None and topk_graph_indices is not None:
        idx = np.asarray(topk_graph_indices, dtype=np.int64)
        sub_closure = graph.ancestor_closure[idx][:, idx].tocsr()

    # Step 1: exact vectorized scalar sweep for every protein.
    best_f1 = np.full(n_proteins, -1.0, dtype=np.float32)
    best_scalar = np.full(n_proteins, default_tau, dtype=np.float32)
    for tau in grid:
        f1, _ = compute_per_protein_ia_f1(
            probs,
            float(tau),
            truth_topk,
            topk_ia_weights,
            full_gt_weights=full_gt_weights,
            sub_ancestor_closure=sub_closure,
            use_tpr=use_tpr,
        )
        improved = f1 > best_f1 + 1e-9
        best_f1[improved] = f1[improved]
        best_scalar[improved] = float(tau)

    if action_space.mode == ActionSpaceMode.SCALAR:
        return best_scalar[:, None]

    # Step 2: vectorized coordinate ascent per depth bin for Action Space B.
    oracle_bins = np.repeat(best_scalar[:, None], action_space.action_dim, axis=1)
    assert action_space.depth_bins is not None
    for _ in range(coordinate_rounds):
        for b in range(action_space.action_dim):
            if not np.any(action_space.depth_bins == b):
                continue
            for cand in grid:
                trial = oracle_bins.copy()
                trial[:, b] = float(cand)
                tau_terms = action_space.expand_to_terms(trial, n_terms)
                f1, _ = compute_per_protein_ia_f1(
                    probs,
                    tau_terms,
                    truth_topk,
                    topk_ia_weights,
                    full_gt_weights=full_gt_weights,
                    sub_ancestor_closure=sub_closure,
                    use_tpr=use_tpr,
                )
                improved = f1 > best_f1 + 1e-9
                best_f1[improved] = f1[improved]
                oracle_bins[improved, b] = float(cand)

    return oracle_bins.astype(np.float32)
