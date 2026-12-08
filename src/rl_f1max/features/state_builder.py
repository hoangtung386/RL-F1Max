"""Unified policy state builder shared by RL and supervised oracle baselines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from rl_f1max.features.embedding_pca import EmbeddingPCA
from rl_f1max.features.prob_stats import extract_prob_stats
from rl_f1max.features.taxonomy import TaxonomyEncoder


class PolicyStateBuilder:
    """Construct standardized per-protein state vectors with ablation controls.

    Combines probability statistics, optional PCA-compressed embeddings, and
    optional one-hot taxonomy features. All stateful transformers (PCA, taxon
    vocabulary, and StandardScaler) are fitted strictly on training data.
    """

    def __init__(
        self,
        *,
        use_embedding_pca: bool = True,
        use_taxon: bool = True,
        pca_dim: int = 64,
        top_taxa: int = 32,
        n_depth_bins: int = 4,
        random_state: int = 0,
    ) -> None:
        """Initialize the state builder.

        Args:
            use_embedding_pca: Include PCA-compressed protein embeddings.
            use_taxon: Include one-hot taxonomy features.
            pca_dim: Number of PCA components for embeddings.
            top_taxa: Number of most frequent taxa to encode.
            n_depth_bins: Number of GO depth bins for probability statistics.
            random_state: Seed for PCA.
        """
        self.use_embedding_pca = use_embedding_pca
        self.use_taxon = use_taxon
        self.n_depth_bins = n_depth_bins
        self._pca = EmbeddingPCA(n_components=pca_dim, random_state=random_state)
        self._taxon = TaxonomyEncoder(top_k=top_taxa)
        self._scaler = StandardScaler()
        self._fitted = False

    def _assemble(
        self,
        probs: np.ndarray,
        *,
        depth_bins: np.ndarray | None,
        embeddings: np.ndarray | None,
        taxa: Sequence[str] | None,
        fit: bool,
    ) -> np.ndarray:
        """Assemble unscaled feature blocks."""
        blocks: list[np.ndarray] = [
            extract_prob_stats(probs, depth_bins=depth_bins, n_depth_bins=self.n_depth_bins)
        ]
        if self.use_embedding_pca:
            if embeddings is None:
                raise ValueError("embeddings are required when use_embedding_pca=True")
            emb_feat = (
                self._pca.fit_transform(embeddings) if fit else self._pca.transform(embeddings)
            )
            blocks.append(emb_feat)
        if self.use_taxon:
            if taxa is None:
                raise ValueError("taxa are required when use_taxon=True")
            tax_feat = self._taxon.fit_transform(taxa) if fit else self._taxon.transform(taxa)
            blocks.append(tax_feat)
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def fit_transform(
        self,
        probs: np.ndarray,
        *,
        depth_bins: np.ndarray | None = None,
        embeddings: np.ndarray | None = None,
        taxa: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Fit all state transformers on OOF training data and return standardized states.

        Args:
            probs: Training OOF probabilities of shape ``(n_train, n_terms)``.
            depth_bins: Optional depth bin index per term.
            embeddings: Optional training protein embeddings.
            taxa: Optional training taxon IDs.

        Returns:
            Standardized float32 state matrix of shape ``(n_train, state_dim)``.
        """
        raw = self._assemble(
            probs, depth_bins=depth_bins, embeddings=embeddings, taxa=taxa, fit=True
        )
        scaled = self._scaler.fit_transform(raw).astype(np.float32)
        self._fitted = True
        return scaled

    def transform(
        self,
        probs: np.ndarray,
        *,
        depth_bins: np.ndarray | None = None,
        embeddings: np.ndarray | None = None,
        taxa: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Transform validation or test proteins using transformers fitted on training data.

        Args:
            probs: Probabilities of shape ``(n_samples, n_terms)``.
            depth_bins: Optional depth bin index per term.
            embeddings: Optional protein embeddings.
            taxa: Optional taxon IDs.

        Returns:
            Standardized float32 state matrix of shape ``(n_samples, state_dim)``.
        """
        if not self._fitted:
            raise RuntimeError("PolicyStateBuilder must be fitted before calling transform")
        raw = self._assemble(
            probs, depth_bins=depth_bins, embeddings=embeddings, taxa=taxa, fit=False
        )
        return self._scaler.transform(raw).astype(np.float32)
