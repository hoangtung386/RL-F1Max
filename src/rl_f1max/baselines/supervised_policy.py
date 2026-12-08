"""Supervised regression baseline predicting oracle thresholds (Hypothesis H2)."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rl_f1max.data.go_graph import GOGraph
from rl_f1max.evaluation.fmax import weighted_fmax
from rl_f1max.rl.action_space import ThresholdActionSpace
from rl_f1max.rl.calibration import calibrate_and_propagate


class SupervisedThresholdNetwork(nn.Module):
    """MLP regressor matching the backbone of :class:`BetaPolicyNetwork` for fair H2 comparison."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        """Initialize the supervised threshold network.

        Args:
            state_dim: Input state dimension.
            action_dim: Output action dimension (1 for Action A, D for Action B).
            hidden_dims: Hidden layer widths matching the RL policy backbone.
            dropout: Dropout probability.
        """
        super().__init__()
        layers: list[nn.Module] = []
        prev = state_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, int(width)),
                    nn.LayerNorm(int(width)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = int(width)
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, action_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Predict normalized thresholds in ``(0, 1)``, shape ``(B, action_dim)``."""
        return torch.sigmoid(self.head(self.backbone(states)))


@dataclass
class SupervisedTrainResult:
    """Outcome of fitting the supervised oracle regression baseline."""

    best_state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_fmax: float
    best_val_coverage: float
    train_losses: list[float]
    val_fmax_history: list[float]


class SupervisedPolicyTrainer:
    """Trains :class:`SupervisedThresholdNetwork` to regress oracle thresholds."""

    def __init__(
        self,
        model: SupervisedThresholdNetwork,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 40,
        loss_name: str = "huber",
        temperature: float = 1.0,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize the supervised baseline trainer.

        Args:
            model: Threshold regressor sharing the RL policy backbone.
            lr: Learning rate for AdamW.
            weight_decay: Weight decay coefficient.
            batch_size: Mini-batch size.
            epochs: Number of training epochs.
            loss_name: ``huber`` or ``mse`` regression loss in unit action space.
            temperature: Calibration temperature ``T`` for validation Fmax selection.
            device: Target compute device.
        """
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.temperature = float(temperature)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        if loss_name == "huber":
            self.loss_fn: nn.Module = nn.HuberLoss(delta=0.1)
        elif loss_name == "mse":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError(f"unsupported loss_name: {loss_name!r}")

    @torch.no_grad()
    def predict_unit_actions(self, states: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Predict normalized thresholds in ``(0, 1)`` for ``states``."""
        self.model.eval()
        outs: list[np.ndarray] = []
        for start in range(0, states.shape[0], batch_size):
            x = torch.as_tensor(
                states[start : start + batch_size], dtype=torch.float32, device=self.device
            )
            outs.append(self.model(x).cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def fit(
        self,
        *,
        train_states: np.ndarray,
        train_oracle_tau: np.ndarray,
        action_space: ThresholdActionSpace,
        val_states: np.ndarray,
        val_probs: np.ndarray,
        val_truth_topk: np.ndarray,
        topk_ia_weights: np.ndarray,
        graph: GOGraph,
        topk_graph_indices: np.ndarray,
        val_full_gt_weights: np.ndarray | None = None,
        seed: int = 0,
    ) -> SupervisedTrainResult:
        """Fit the regressor on oracle targets and select checkpoint by validation OOF Fmax.

        Args:
            train_states: Standardized training states ``(N_tr, state_dim)``.
            train_oracle_tau: Oracle thresholds ``(N_tr, action_dim)`` in ``[tau_min, tau_max]``.
            action_space: Threshold action space matching the RL policy.
            val_states: Validation states.
            val_probs: Validation OOF probabilities.
            val_truth_topk: Validation propagated ground truth on top-K terms.
            topk_ia_weights: IA weights of top-K terms.
            graph: GO DAG for True Path Rule max-propagation.
            topk_graph_indices: Ancestor-closed node indices for top-K columns.
            val_full_gt_weights: Optional full ground-truth IA weights for validation.
            seed: RNG seed for mini-batch shuffling.

        Returns:
            :class:`SupervisedTrainResult` with best weights selected by OOF Fmax.
        """
        rng = np.random.default_rng(seed)
        target_u = action_space.tau_to_unit(train_oracle_tau)
        n_train = train_states.shape[0]
        best_fmax = -1.0
        best_cov = 0.0
        best_epoch = 0
        best_state = deepcopy(self.model.state_dict())
        train_losses: list[float] = []
        val_fmax_hist: list[float] = []

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            perm = rng.permutation(n_train)
            ep_losses: list[float] = []
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                x = torch.as_tensor(train_states[idx], dtype=torch.float32, device=self.device)
                y = torch.as_tensor(target_u[idx], dtype=torch.float32, device=self.device)
                pred = self.model(x)
                loss = self.loss_fn(pred, y)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                ep_losses.append(float(loss.item()))

            val_u = self.predict_unit_actions(val_states)
            val_tau = action_space.expand_to_terms(
                action_space.unit_to_tau(val_u), val_probs.shape[1]
            )
            val_scores = calibrate_and_propagate(
                val_probs, val_tau, graph, topk_graph_indices, temperature=self.temperature
            )
            res = weighted_fmax(
                val_scores,
                val_truth_topk,
                topk_ia_weights,
                gt_weights=val_full_gt_weights,
            )
            train_losses.append(float(np.mean(ep_losses)))
            val_fmax_hist.append(res.fmax)

            if res.fmax > best_fmax:
                best_fmax = res.fmax
                best_cov = res.coverage
                best_epoch = epoch
                best_state = deepcopy(self.model.state_dict())

        self.model.load_state_dict(best_state)
        return SupervisedTrainResult(
            best_state_dict=best_state,
            best_epoch=best_epoch,
            best_val_fmax=best_fmax,
            best_val_coverage=best_cov,
            train_losses=train_losses,
            val_fmax_history=val_fmax_hist,
        )
