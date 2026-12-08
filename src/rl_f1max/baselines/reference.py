"""Reference baselines: Naive frequency predictor and cosine kNN on embeddings."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class NaiveBaseline:
    """Predicts each GO term's propagated training frequency for every protein."""

    def __init__(self) -> None:
        """Initialize the Naive baseline."""
        self.term_frequencies_: np.ndarray | None = None

    def fit(self, train_labels: sp.spmatrix | np.ndarray) -> NaiveBaseline:
        """Estimate term frequencies from propagated training labels.

        Args:
            train_labels: Binary label matrix of shape ``(n_train, K)``.

        Returns:
            Self after fitting.
        """
        if sp.issparse(train_labels):
            freqs = np.asarray(train_labels.mean(axis=0)).ravel().astype(np.float32)
        else:
            freqs = np.asarray(train_labels, dtype=np.float32).mean(axis=0)
        self.term_frequencies_ = freqs
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        """Broadcast training term frequencies to ``n_samples`` proteins.

        Args:
            n_samples: Number of proteins to score.

        Returns:
            Float32 score matrix of shape ``(n_samples, K)``.
        """
        if self.term_frequencies_ is None:
            raise RuntimeError("NaiveBaseline must be fitted before calling predict")
        return np.broadcast_to(
            self.term_frequencies_[None, :], (n_samples, self.term_frequencies_.size)
        ).copy()


class KNNEmbeddingBaseline:
    """Cosine-weighted k-nearest-neighbor transfer baseline on protein embeddings."""

    def __init__(self, k: int = 10, *, batch_size: int = 512, eps: float = 1e-8) -> None:
        """Initialize the kNN baseline.

        Args:
            k: Number of nearest training neighbors.
            batch_size: Query batch size to bound peak memory usage.
            eps: Numerical floor for L2 normalization.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = int(k)
        self.batch_size = int(batch_size)
        self.eps = float(eps)
        self._train_emb_norm: np.ndarray | None = None
        self._train_labels: sp.csr_matrix | None = None

    def _l2_normalize(self, x: np.ndarray) -> np.ndarray:
        """Row-wise L2 normalization."""
        arr = np.asarray(x, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, self.eps)

    def fit(
        self, train_embeddings: np.ndarray, train_labels: sp.spmatrix | np.ndarray
    ) -> KNNEmbeddingBaseline:
        """Store normalized training embeddings and sparse labels.

        Args:
            train_embeddings: Array of shape ``(n_train, D)``.
            train_labels: Binary label matrix of shape ``(n_train, K)``.

        Returns:
            Self after fitting.
        """
        self._train_emb_norm = self._l2_normalize(train_embeddings)
        self._train_labels = sp.csr_matrix(train_labels, dtype=np.float32)
        return self

    def predict(self, query_embeddings: np.ndarray) -> np.ndarray:
        """Score query proteins via cosine-weighted average of top-k neighbor labels.

        Args:
            query_embeddings: Array of shape ``(n_query, D)``.

        Returns:
            Float32 score matrix of shape ``(n_query, K)``.
        """
        if self._train_emb_norm is None or self._train_labels is None:
            raise RuntimeError("KNNEmbeddingBaseline must be fitted before calling predict")
        q_norm = self._l2_normalize(query_embeddings)
        n_query = q_norm.shape[0]
        n_train = self._train_emb_norm.shape[0]
        k_eff = min(self.k, n_train)
        n_terms = self._train_labels.shape[1]

        out = np.zeros((n_query, n_terms), dtype=np.float32)
        for start in range(0, n_query, self.batch_size):
            stop = min(start + self.batch_size, n_query)
            sims = q_norm[start:stop] @ self._train_emb_norm.T  # (B, n_train)
            if k_eff < n_train:
                top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
            else:
                top_idx = np.broadcast_to(np.arange(n_train)[None, :], (stop - start, n_train))
            top_sims = np.take_along_axis(sims, top_idx, axis=1)
            weights = np.clip(top_sims, 0.0, None)
            weight_sums = weights.sum(axis=1, keepdims=True)
            norm_weights = np.divide(
                weights,
                weight_sums,
                out=np.full_like(weights, 1.0 / k_eff),
                where=weight_sums > self.eps,
            )

            # Build a sparse (B, n_train) weight matrix and multiply with sparse labels.
            b_size = stop - start
            rows = np.repeat(np.arange(b_size, dtype=np.int64), k_eff)
            cols = top_idx.ravel()
            w_mat = sp.csr_matrix(
                (norm_weights.ravel().astype(np.float32), (rows, cols)),
                shape=(b_size, n_train),
            )
            out[start:stop] = (w_mat @ self._train_labels).toarray()
        return out
