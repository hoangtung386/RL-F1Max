"""Multi-label loss functions: BCE, Asymmetric Loss (ASL), and IA-weighted Soft-F1."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for highly imbalanced multi-label classification.

    Reference: Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        """Initialize Asymmetric Loss.

        Args:
            gamma_neg: Focusing parameter for negative samples.
            gamma_pos: Focusing parameter for positive samples.
            clip: Probability shifting margin for easy negatives.
            eps: Numerical stability constant inside log.
        """
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean Asymmetric Loss over the batch.

        Args:
            logits: Raw model logits of shape ``(B, K)``.
            targets: Binary float targets of shape ``(B, K)``.

        Returns:
            Scalar mean loss tensor.
        """
        probs = torch.sigmoid(logits)
        probs_pos = probs
        probs_neg = 1.0 - probs
        if self.clip > 0.0:
            probs_neg = (probs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(probs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(probs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = probs_pos * targets + probs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            weight = torch.pow(1.0 - pt, gamma)
            loss = loss * weight

        return -loss.mean()


class SoftF1Loss(nn.Module):
    """Differentiable IA-weighted Soft-F1 surrogate loss."""

    def __init__(
        self,
        term_weights: np.ndarray | torch.Tensor | None = None,
        *,
        eps: float = 1e-6,
        macro_protein: bool = True,
    ) -> None:
        """Initialize Soft-F1 loss.

        Args:
            term_weights: Optional non-negative IA weights of shape ``(K,)``.
            eps: Smoothing constant to avoid division by zero.
            macro_protein: If True, average Soft-F1 over proteins with positive ground-truth
                mass; otherwise compute batch-level micro Soft-F1.
        """
        super().__init__()
        self.eps = eps
        self.macro_protein = macro_protein
        if term_weights is not None:
            w = torch.as_tensor(term_weights, dtype=torch.float32)
            self.register_buffer("weights", w)
        else:
            self.weights: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute ``1 - Soft-F1`` over the batch.

        Args:
            logits: Raw model logits of shape ``(B, K)``.
            targets: Binary float targets of shape ``(B, K)``.

        Returns:
            Scalar loss tensor in ``[0, 1]``.
        """
        probs = torch.sigmoid(logits)
        if self.weights is not None:
            w = self.weights.to(device=logits.device, dtype=logits.dtype)
            tp = (probs * targets) * w
            pred_mass = probs * w
            gt_mass = targets * w
        else:
            tp = probs * targets
            pred_mass = probs
            gt_mass = targets

        if self.macro_protein:
            tp_sum = tp.sum(dim=1)
            gt_sum = gt_mass.sum(dim=1)
            denom = pred_mass.sum(dim=1) + gt_sum
            f1 = (2.0 * tp_sum + self.eps) / (denom + self.eps)
            valid = gt_sum > 0
            if valid.any():
                return 1.0 - f1[valid].mean()
            return 1.0 - f1.mean()

        tp_sum = tp.sum()
        denom = pred_mass.sum() + gt_mass.sum()
        return 1.0 - (2.0 * tp_sum + self.eps) / (denom + self.eps)


def build_loss(
    loss_config: dict[str, Any],
    *,
    term_weights: np.ndarray | None = None,
) -> nn.Module:
    """Instantiate a loss module from a YAML configuration dictionary.

    Args:
        loss_config: Loss section from a model YAML config.
        term_weights: Optional IA weights used by ``soft_f1``.

    Returns:
        Configured PyTorch loss module.
    """
    name = str(loss_config.get("name", "bce")).lower()
    if name == "bce":
        pos_weight = loss_config.get("pos_weight")
        pw_tensor = torch.tensor(pos_weight, dtype=torch.float32) if pos_weight else None
        return nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
    if name == "asl":
        return AsymmetricLoss(
            gamma_neg=float(loss_config.get("gamma_neg", 4.0)),
            gamma_pos=float(loss_config.get("gamma_pos", 0.0)),
            clip=float(loss_config.get("clip", 0.05)),
        )
    if name == "soft_f1":
        return SoftF1Loss(
            term_weights=term_weights,
            eps=float(loss_config.get("eps", 1e-6)),
            macro_protein=bool(loss_config.get("macro_protein", True)),
        )
    raise ValueError(f"unsupported loss name: {name!r}")
