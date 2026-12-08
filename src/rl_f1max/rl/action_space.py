"""Action space definitions for scalar (Action A) and per-depth (Action B) policies."""

from __future__ import annotations

from enum import Enum

import numpy as np


class ActionSpaceMode(str, Enum):
    """Supported threshold action spaces."""

    SCALAR = "scalar"
    PER_DEPTH = "per_depth"


class ThresholdActionSpace:
    """Maps normalized Beta actions ``u in (0, 1)^m`` to per-term thresholds ``(B, K)``."""

    def __init__(
        self,
        mode: ActionSpaceMode | str,
        *,
        tau_min: float = 0.05,
        tau_max: float = 0.95,
        depth_bins: np.ndarray | None = None,
        n_depth_bins: int = 4,
    ) -> None:
        """Initialize the threshold action space.

        Args:
            mode: ``scalar`` (1 threshold per protein) or ``per_depth`` (D thresholds).
            tau_min: Minimum allowed threshold value.
            tau_max: Maximum allowed threshold value.
            depth_bins: Integer array of shape ``(K,)`` assigning each top-K term to a
                depth bin in ``0 .. n_depth_bins - 1``. Required when ``mode=per_depth``.
            n_depth_bins: Number of GO depth groups D.
        """
        self.mode = ActionSpaceMode(mode)
        if not 0.0 < tau_min < tau_max < 1.0:
            raise ValueError("must satisfy 0 < tau_min < tau_max < 1")
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.n_depth_bins = int(n_depth_bins)

        if self.mode == ActionSpaceMode.PER_DEPTH:
            if depth_bins is None:
                raise ValueError("depth_bins is required when mode='per_depth'")
            self.depth_bins: np.ndarray | None = np.asarray(depth_bins, dtype=np.int64)
            if self.depth_bins.ndim != 1:
                raise ValueError("depth_bins must be a 1-D array")
            if self.depth_bins.size > 0 and (
                int(self.depth_bins.min()) < 0 or int(self.depth_bins.max()) >= self.n_depth_bins
            ):
                raise ValueError("depth_bins values must lie in [0, n_depth_bins)")
        else:
            self.depth_bins = None

    @property
    def action_dim(self) -> int:
        """Return dimensionality ``m`` of the policy output vector."""
        return 1 if self.mode == ActionSpaceMode.SCALAR else self.n_depth_bins

    def unit_to_tau(self, unit_action: np.ndarray) -> np.ndarray:
        """Scale normalized actions in ``[0, 1]`` to ``[tau_min, tau_max]``.

        Args:
            unit_action: Array of shape ``(B, action_dim)`` in ``[0, 1]``.

        Returns:
            Float32 threshold array of shape ``(B, action_dim)``.
        """
        u = np.clip(np.asarray(unit_action, dtype=np.float32), 0.0, 1.0)
        return (self.tau_min + (self.tau_max - self.tau_min) * u).astype(np.float32)

    def tau_to_unit(self, tau: np.ndarray) -> np.ndarray:
        """Invert :meth:`unit_to_tau` into ``[0, 1]``.

        Args:
            tau: Threshold array in ``[tau_min, tau_max]``.

        Returns:
            Float32 normalized array in ``[0, 1]``.
        """
        span = self.tau_max - self.tau_min
        clipped = np.clip(np.asarray(tau, dtype=np.float32), self.tau_min, self.tau_max)
        return ((clipped - self.tau_min) / span).astype(np.float32)

    def expand_to_terms(self, tau: np.ndarray, n_terms: int) -> np.ndarray:
        """Broadcast compact thresholds ``(B, action_dim)`` to ``(B, n_terms)``.

        Args:
            tau: Threshold array of shape ``(B, action_dim)`` or ``(B,)``.
            n_terms: Number of top-K target terms ``K``.

        Returns:
            Float32 threshold matrix of shape ``(B, n_terms)``.
        """
        arr = np.asarray(tau, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] != self.action_dim:
            raise ValueError(f"expected tau width {self.action_dim}, got {arr.shape[1]}")
        if self.mode == ActionSpaceMode.SCALAR:
            return np.broadcast_to(arr, (arr.shape[0], n_terms)).copy()
        assert self.depth_bins is not None
        if self.depth_bins.size != n_terms:
            raise ValueError(f"depth_bins length {self.depth_bins.size} != n_terms {n_terms}")
        return arr[:, self.depth_bins]
