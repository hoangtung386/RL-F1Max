"""Leak-free PCA dimensionality reduction for protein embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class EmbeddingPCA:
    """PCA compressor fit exclusively on the training portion of an outer fold."""

    def __init__(self, n_components: int = 64, random_state: int = 0) -> None:
        """Initialize the PCA wrapper.

        Args:
            n_components: Target number of principal components.
            random_state: Seed for randomized SVD solver.
        """
        self.n_components = n_components
        self.random_state = random_state
        self._pca: PCA | None = None

    def fit(self, embeddings: np.ndarray) -> EmbeddingPCA:
        """Fit PCA on training embeddings.

        Args:
            embeddings: Array of shape ``(n_train, emb_dim)``.

        Returns:
            Self after fitting.
        """
        x = np.asarray(embeddings, dtype=np.float32)
        n_eff = min(self.n_components, x.shape[0], x.shape[1])
        self._pca = PCA(n_components=n_eff, random_state=self.random_state)
        self._pca.fit(x)
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings into the fitted PCA subspace.

        Args:
            embeddings: Array of shape ``(n_samples, emb_dim)``.

        Returns:
            Float32 array of shape ``(n_samples, n_eff)``.
        """
        if self._pca is None:
            raise RuntimeError("EmbeddingPCA must be fitted before calling transform")
        return self._pca.transform(np.asarray(embeddings, dtype=np.float32)).astype(np.float32)

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit on ``embeddings`` and return the projected coordinates.

        Args:
            embeddings: Array of shape ``(n_train, emb_dim)``.

        Returns:
            Float32 array of shape ``(n_train, n_eff)``.
        """
        return self.fit(embeddings).transform(embeddings)
