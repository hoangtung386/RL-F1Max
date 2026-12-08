"""Stochastic Beta policy network for continuous threshold selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.distributions import Beta


def _inv_softplus(y: float) -> float:
    """Compute ``x`` such that ``softplus(x) == y`` for ``y > 0``."""
    y_safe = max(float(y), 1e-5)
    return math.log(math.expm1(y_safe))


class BetaPolicyNetwork(nn.Module):
    """MLP policy outputting unimodal ``Beta(alpha, beta)`` concentration parameters.

    Adding ``1.0`` to softplus outputs ensures ``alpha >= 1`` and ``beta >= 1``,
    preventing U-shaped distributions that collapse probability mass onto the
    boundaries 0 and 1.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        """Initialize the Beta policy network.

        Args:
            state_dim: Input state vector dimension.
            action_dim: Output action dimension (1 for Action A, D for Action B).
            hidden_dims: Hidden layer widths (shared with SupervisedPolicy for H2).
            dropout: Dropout probability between hidden layers.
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
        self.alpha_head = nn.Linear(prev, action_dim)
        self.beta_head = nn.Linear(prev, action_dim)

    @torch.no_grad()
    def initialize_near_unit_action(
        self,
        u_init: float,
        *,
        concentration: float = 12.0,
        head_weight_scale: float = 0.05,
    ) -> None:
        """Center the initial Beta distribution around ``u_init`` (e.g. ``tau_global``).

        Starting near the optimal global threshold with a moderate concentration
        ensures the policy begins at baseline quality on epoch 0 and focuses
        REINFORCE updates on learning residual per-protein/per-depth adjustments.

        Args:
            u_init: Target initial mean in ``(0, 1)``.
            concentration: Initial total extra concentration ``(alpha - 1) + (beta - 1)``.
            head_weight_scale: Factor shrinking initial head weights so initial outputs
                stay tightly centered around ``u_init``.
        """
        u = min(max(float(u_init), 0.05), 0.95)
        target_alpha_extra = max(concentration * u, 0.2)
        target_beta_extra = max(concentration * (1.0 - u), 0.2)
        self.alpha_head.weight.mul_(head_weight_scale)
        self.beta_head.weight.mul_(head_weight_scale)
        self.alpha_head.bias.fill_(_inv_softplus(target_alpha_extra))
        self.beta_head.bias.fill_(_inv_softplus(target_beta_extra))

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(alpha, beta)`` concentration parameters.

        Args:
            states: State tensor of shape ``(B, state_dim)``.

        Returns:
            Tuple ``(alpha, beta)`` each of shape ``(B, action_dim)`` with values ``>= 1.0``.
        """
        h = self.backbone(states)
        alpha = F.softplus(self.alpha_head(h)) + 1.0
        beta = F.softplus(self.beta_head(h)) + 1.0
        return alpha, beta

    def distribution(self, states: torch.Tensor) -> Beta:
        """Return the PyTorch ``Beta(alpha, beta)`` distribution for ``states``."""
        alpha, beta = self.forward(states)
        return Beta(alpha, beta)

    def sample(
        self,
        states: torch.Tensor,
        *,
        n_samples: int = 1,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample normalized actions and compute summed log-prob and entropy.

        Args:
            states: State tensor of shape ``(B, state_dim)``.
            n_samples: Number of Monte Carlo action samples per protein ``M``.
            eps: Boundary clipping value to keep ``log_prob`` finite.

        Returns:
            When ``n_samples == 1``: ``(unit_actions [B, A], log_prob [B], entropy [B])``.
            When ``n_samples > 1``: ``(unit_actions [M, B, A], log_prob [M, B], entropy [B])``.
        """
        dist = self.distribution(states)
        entropy = dist.entropy().sum(dim=-1)
        if n_samples == 1:
            action = dist.sample().clamp(eps, 1.0 - eps)
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob, entropy
        action = dist.sample((n_samples,)).clamp(eps, 1.0 - eps)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, entropy

    @torch.no_grad()
    def deterministic_action(self, states: torch.Tensor) -> torch.Tensor:
        """Return the analytical mean ``alpha / (alpha + beta)`` for evaluation.

        Args:
            states: State tensor of shape ``(B, state_dim)``.

        Returns:
            Deterministic normalized action tensor in ``(0, 1)``, shape ``(B, action_dim)``.
        """
        alpha, beta = self.forward(states)
        return alpha / (alpha + beta)
