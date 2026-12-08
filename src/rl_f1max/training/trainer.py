"""Standardized PyTorch training loop with AMP, early stopping, and OOF Fmax selection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.utils.data import DataLoader

from rl_f1max.config.schemas import TrainingConfig
from rl_f1max.data.dataset import ProteinEmbeddingDataset
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.evaluation.fmax import weighted_fmax
from rl_f1max.utils.memory import cleanup_memory


@dataclass(frozen=True)
class TrainHistoryRow:
    """Metrics recorded at the end of a single training epoch.

    Attributes:
        epoch: 1-based epoch index.
        train_loss: Mean mini-batch training loss.
        val_loss: Mean validation loss.
        val_fmax: Validation IA-weighted Fmax (after True Path Rule propagation).
        val_coverage: Fraction of validation proteins with at least one positive prediction.
        lr: Optimizer learning rate at this epoch.
    """

    epoch: int
    train_loss: float
    val_loss: float
    val_fmax: float
    val_coverage: float
    lr: float


@dataclass
class TrainResult:
    """Outcome of fitting one base model fold.

    Attributes:
        best_state_dict: Model weights achieving the highest validation Fmax.
        best_epoch: 1-based epoch of ``best_state_dict``.
        best_val_fmax: Best validation IA-weighted Fmax.
        best_val_coverage: Validation coverage at ``best_epoch``.
        history: Per-epoch training metrics.
    """

    best_state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_fmax: float
    best_val_coverage: float
    history: list[TrainHistoryRow]


class BaseModelTrainer:
    """Trainer for base embedding-to-GO neural models optimized for 4 GB VRAM."""

    def __init__(
        self,
        config: TrainingConfig,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize the trainer.

        Args:
            config: Training hyperparameters.
            device: Target device (defaults to CUDA if available, else CPU).
        """
        self.config = config
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

    @torch.no_grad()
    def predict_probs(
        self,
        model: nn.Module,
        embeddings: np.ndarray,
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run batched sigmoid inference and return float32 probabilities.

        Args:
            model: Trained PyTorch model outputting logits.
            embeddings: Full embedding array of shape ``(N, D)``.
            indices: Optional subset of row indices to score.

        Returns:
            Float32 probability matrix of shape ``(len(indices), K)``.
        """
        model.eval()
        idx = (
            np.arange(embeddings.shape[0], dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        preds: list[np.ndarray] = []
        step = self.config.eval_batch_size
        for start in range(0, idx.size, step):
            batch_idx = idx[start : start + step]
            x = torch.as_tensor(
                np.asarray(embeddings[batch_idx], dtype=np.float32), device=self.device
            )
            logits = model(x)
            preds.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
        return np.concatenate(preds, axis=0)

    def fit(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        *,
        embeddings: np.ndarray,
        labels_topk: sp.csr_matrix,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        graph: GOGraph,
        topk_graph_indices: np.ndarray,
        topk_ia_weights: np.ndarray,
        val_full_gt_weights: np.ndarray | None = None,
    ) -> TrainResult:
        """Train ``model`` on one fold and select the best weights by validation Fmax.

        Args:
            model: Neural network outputting raw logits for top-K terms.
            loss_fn: Multi-label loss function.
            embeddings: Full embedding matrix ``(N, D)``.
            labels_topk: Sparse CSR binary labels on top-K terms ``(N, K)``.
            train_indices: Row indices for training.
            val_indices: Row indices for validation.
            graph: GO DAG for True Path Rule max-propagation during validation.
            topk_graph_indices: Node indices of the top-K columns in ``graph``.
            topk_ia_weights: IA weights aligned to top-K columns.
            val_full_gt_weights: Optional precomputed full ground-truth IA weights for
                ``val_indices`` (ensuring recall accounts for terms outside top-K).

        Returns:
            :class:`TrainResult` with best weights and epoch history.
        """
        model = model.to(self.device)
        loss_fn = loss_fn.to(self.device)

        # Initialize output head bias from training-fold label frequencies only (no leakage).
        if self.config.init_prior_bias and hasattr(model, "init_output_bias"):
            pos_rates = np.asarray(labels_topk[train_indices].mean(axis=0)).ravel()
            model.init_output_bias(pos_rates)

        train_ds = ProteinEmbeddingDataset(embeddings, labels_topk, train_indices)
        val_ds = ProteinEmbeddingDataset(embeddings, labels_topk, val_indices)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.eval_batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.config.epochs)
        )
        use_amp = self.config.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        val_truth = labels_topk[val_indices].toarray().astype(bool)
        best_fmax = -1.0
        best_cov = 0.0
        best_epoch = 0
        best_state = deepcopy(model.state_dict())
        patience_left = self.config.early_stopping_patience
        history: list[TrainHistoryRow] = []

        for epoch in range(1, self.config.epochs + 1):
            model.train()
            train_losses: list[float] = []
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x_batch)
                    loss = loss_fn(logits, y_batch)
                scaler.scale(loss).backward()
                if self.config.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(float(loss.item()))

            val_loss = self._eval_loss(model, loss_fn, val_loader)
            val_probs = self.predict_probs(model, embeddings, val_indices)
            val_prop = graph.propagate_max(val_probs, topk_graph_indices)
            res = weighted_fmax(
                val_prop,
                val_truth,
                topk_ia_weights,
                gt_weights=val_full_gt_weights,
            )

            lr = float(optimizer.param_groups[0]["lr"])
            history.append(
                TrainHistoryRow(
                    epoch=epoch,
                    train_loss=float(np.mean(train_losses)) if train_losses else 0.0,
                    val_loss=val_loss,
                    val_fmax=res.fmax,
                    val_coverage=res.coverage,
                    lr=lr,
                )
            )
            scheduler.step()

            if res.fmax > best_fmax:
                best_fmax = res.fmax
                best_cov = res.coverage
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                patience_left = self.config.early_stopping_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        model.load_state_dict(best_state)
        cleanup_memory()
        return TrainResult(
            best_state_dict=best_state,
            best_epoch=best_epoch,
            best_val_fmax=best_fmax,
            best_val_coverage=best_cov,
            history=history,
        )

    @torch.no_grad()
    def _eval_loss(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    ) -> float:
        """Compute mean validation loss over a DataLoader."""
        model.eval()
        losses: list[float] = []
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(self.device))
            loss = loss_fn(logits, y_batch.to(self.device))
            losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0
