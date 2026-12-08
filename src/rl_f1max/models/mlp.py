"""Base MLP classifier operating on precomputed protein embeddings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


def _make_norm(norm: str, dim: int) -> nn.Module:
    """Create a 1-D normalization layer."""
    if norm == "layer":
        return nn.LayerNorm(dim)
    if norm == "batch":
        return nn.BatchNorm1d(dim)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"unsupported norm: {norm!r}")


def _make_activation(activation: str) -> nn.Module:
    """Create a pointwise activation module."""
    if activation == "gelu":
        return nn.GELU()
    if activation == "relu":
        return nn.ReLU()
    if activation == "silu":
        return nn.SiLU()
    raise ValueError(f"unsupported activation: {activation!r}")


class _MLPBlock(nn.Module):
    """Linear -> Norm -> Activation -> Dropout block with optional residual shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        dropout: float,
        norm: str,
        activation: str,
        use_residual: bool,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            _make_norm(norm, out_dim),
            _make_activation(activation),
            nn.Dropout(dropout),
        )
        self.shortcut: nn.Module | None
        if use_residual:
            self.shortcut = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP block."""
        out = self.net(x)
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return out


class BaseMLP(nn.Module):
    """Multi-label MLP predicting raw GO term logits from protein embeddings."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dims: Sequence[int] = (1024, 512),
        dropout: float = 0.3,
        norm: str = "layer",
        activation: str = "gelu",
        use_residual: bool = True,
    ) -> None:
        """Initialize the base MLP.

        Args:
            input_dim: Dimension of input protein embeddings.
            output_dim: Number of target GO terms (top-K vocabulary size).
            hidden_dims: Sequence of hidden layer widths.
            dropout: Dropout probability applied after each hidden layer.
            norm: Normalization type (``layer``, ``batch``, or ``none``).
            activation: Activation function (``gelu``, ``relu``, or ``silu``).
            use_residual: Add skip connections across hidden blocks.
        """
        super().__init__()
        blocks: list[nn.Module] = []
        prev_dim = input_dim
        for width in hidden_dims:
            blocks.append(
                _MLPBlock(
                    prev_dim,
                    int(width),
                    dropout=dropout,
                    norm=norm,
                    activation=activation,
                    use_residual=use_residual,
                )
            )
            prev_dim = int(width)
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(prev_dim, output_dim)

    @torch.no_grad()
    def init_output_bias(self, pos_rates: np.ndarray, eps: float = 1e-4) -> None:
        """Initialize output head bias to the log-odds of training label frequencies.

        Stabilizes early optimization for sparse multi-label GO classification,
        especially for Soft-F1 and Asymmetric Loss where starting at ``p = 0.5``
        produces large false-positive mass on epoch 1.

        Args:
            pos_rates: Training positive frequency per term, shape ``(output_dim,)``.
            eps: Clipping floor/ceiling preventing infinite log-odds.
        """
        rates = np.clip(np.asarray(pos_rates, dtype=np.float32), eps, 1.0 - eps)
        logits = np.log(rates / (1.0 - rates))
        self.head.bias.copy_(
            torch.as_tensor(logits, dtype=self.head.bias.dtype, device=self.head.bias.device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw logits of shape ``(batch_size, output_dim)``.

        Args:
            x: Input embedding tensor of shape ``(batch_size, input_dim)``.

        Returns:
            Unnormalized logits tensor of shape ``(batch_size, output_dim)``.
        """
        return self.head(self.backbone(x))
