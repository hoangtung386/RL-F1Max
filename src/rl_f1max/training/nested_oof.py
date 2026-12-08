"""Leak-free Nested Out-of-Fold (OOF) orchestrator for base models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from torch import nn

from rl_f1max.config.schemas import TrainingConfig
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.training.trainer import BaseModelTrainer
from rl_f1max.utils.memory import cleanup_memory
from rl_f1max.utils.seed import seed_everything


@dataclass(frozen=True)
class NestedOOFResult:
    """Outputs generated for one outer fold of Nested OOF cross-validation.

    Attributes:
        outer_fold: Outer fold index ``k``.
        train_indices: Row indices of the outer training split (where OOF probs live).
        test_indices: Row indices of the outer test split.
        oof_probs: Out-of-fold probabilities on ``train_indices``, shape ``(n_train, K)``.
        test_probs: Ensemble-averaged probabilities on ``test_indices``, shape ``(n_test, K)``.
        inner_val_fmax: Validation Fmax achieved by each inner fold model.
    """

    outer_fold: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    oof_probs: np.ndarray
    test_probs: np.ndarray
    inner_val_fmax: tuple[float, ...]


def run_nested_oof(
    *,
    splits: pd.DataFrame,
    embeddings: np.ndarray,
    labels_topk: sp.csr_matrix,
    graph: GOGraph,
    topk_graph_indices: np.ndarray,
    topk_ia_weights: np.ndarray,
    model_factory: Callable[[], nn.Module],
    loss_factory: Callable[[], nn.Module],
    training_config: TrainingConfig,
    seed: int,
    full_gt_weights: np.ndarray | None = None,
    outer_folds: list[int] | None = None,
    output_dir: str | Path | None = None,
    device: str | None = None,
) -> list[NestedOOFResult]:
    """Execute leak-free Nested OOF training across outer folds.

    For each outer fold ``k``:
      1. Trains one base model per inner fold on the outer training split.
      2. Collects strictly out-of-fold probabilities for all outer training proteins.
      3. Averages the predictions of all inner models on the outer test fold ``k``.

    Args:
        splits: Fixed split DataFrame containing ``outer_fold`` and ``inner_fold_{k}``.
        embeddings: Aligned embedding array ``(N, D)``.
        labels_topk: Sparse CSR binary labels on top-K terms ``(N, K)``.
        graph: GO DAG for True Path Rule propagation during inner validation.
        topk_graph_indices: Node indices of top-K columns in ``graph``.
        topk_ia_weights: IA weights of top-K terms.
        model_factory: Zero-argument callable returning a freshly initialized model.
        loss_factory: Zero-argument callable returning a loss module.
        training_config: Trainer hyperparameters.
        seed: Base random seed.
        full_gt_weights: Optional precomputed full ground-truth IA weights per protein.
        outer_folds: Optional subset of outer fold indices to run (defaults to all).
        output_dir: Optional directory where ``oof_probs.npy`` and ``test_probs.npy``
            are persisted per outer fold.
        device: Optional PyTorch device string.

    Returns:
        List of :class:`NestedOOFResult` objects, one per executed outer fold.
    """
    all_outer = sorted(int(x) for x in splits["outer_fold"].unique())
    selected_outer = all_outer if outer_folds is None else outer_folds
    trainer = BaseModelTrainer(training_config, device=device)
    n_targets = labels_topk.shape[1]
    results: list[NestedOOFResult] = []

    for outer_k in selected_outer:
        inner_col = f"inner_fold_{outer_k}"
        if inner_col not in splits.columns:
            raise ValueError(f"splits DataFrame missing required column {inner_col!r}")

        outer_arr = splits["outer_fold"].to_numpy()
        inner_arr = splits[inner_col].to_numpy()
        train_idx = np.flatnonzero(outer_arr != outer_k)
        test_idx = np.flatnonzero(outer_arr == outer_k)
        inner_folds = sorted(int(x) for x in np.unique(inner_arr[train_idx]) if x >= 0)

        oof_probs = np.zeros((train_idx.size, n_targets), dtype=np.float32)
        test_probs_accum = np.zeros((test_idx.size, n_targets), dtype=np.float32)
        train_pos_lookup = {int(global_i): pos for pos, global_i in enumerate(train_idx)}
        inner_scores: list[float] = []

        for inner_j in inner_folds:
            seed_everything(seed * 100 + outer_k * 10 + inner_j)
            inner_val_idx = train_idx[inner_arr[train_idx] == inner_j]
            inner_tr_idx = train_idx[inner_arr[train_idx] != inner_j]

            model = model_factory()
            loss_fn = loss_factory()
            val_gt_w = full_gt_weights[inner_val_idx] if full_gt_weights is not None else None
            fit_res = trainer.fit(
                model,
                loss_fn,
                embeddings=embeddings,
                labels_topk=labels_topk,
                train_indices=inner_tr_idx,
                val_indices=inner_val_idx,
                graph=graph,
                topk_graph_indices=topk_graph_indices,
                topk_ia_weights=topk_ia_weights,
                val_full_gt_weights=val_gt_w,
            )
            inner_scores.append(fit_res.best_val_fmax)

            val_preds = trainer.predict_probs(model, embeddings, inner_val_idx)
            rel_rows = np.asarray([train_pos_lookup[int(i)] for i in inner_val_idx], dtype=np.int64)
            oof_probs[rel_rows] = val_preds

            test_preds = trainer.predict_probs(model, embeddings, test_idx)
            test_probs_accum += test_preds / float(len(inner_folds))
            cleanup_memory()

        result = NestedOOFResult(
            outer_fold=outer_k,
            train_indices=train_idx,
            test_indices=test_idx,
            oof_probs=oof_probs,
            test_probs=test_probs_accum,
            inner_val_fmax=tuple(inner_scores),
        )
        results.append(result)

        if output_dir is not None:
            fold_dir = Path(output_dir) / f"seed_{seed}" / f"outer_{outer_k}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            np.save(fold_dir / "train_indices.npy", train_idx)
            np.save(fold_dir / "test_indices.npy", test_idx)
            np.save(fold_dir / "oof_probs.npy", oof_probs)
            np.save(fold_dir / "test_probs.npy", test_probs_accum)

    return results
