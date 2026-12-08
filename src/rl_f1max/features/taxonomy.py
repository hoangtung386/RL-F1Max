"""Leak-free one-hot encoder for the most frequent NCBI taxonomy IDs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np


class TaxonomyEncoder:
    """Encode frequent taxa as one-hot vectors with an ``other`` fallback bucket."""

    def __init__(self, top_k: int = 32) -> None:
        """Initialize the encoder.

        Args:
            top_k: Number of most common training taxa to keep as dedicated columns.
        """
        self.top_k = top_k
        self._vocab: dict[str, int] = {}

    @property
    def output_dim(self) -> int:
        """Return total number of one-hot columns (``len(vocab) + 1`` for ``other``)."""
        return len(self._vocab) + 1

    def fit(self, taxa: Sequence[str]) -> TaxonomyEncoder:
        """Build the frequent-taxon vocabulary from training proteins only.

        Args:
            taxa: Sequence of taxon ID strings from the training fold.

        Returns:
            Self after fitting.
        """
        counts = Counter(str(t) for t in taxa)
        top_taxa = [taxon for taxon, _ in counts.most_common(self.top_k)]
        self._vocab = {taxon: i for i, taxon in enumerate(top_taxa)}
        return self

    def transform(self, taxa: Sequence[str]) -> np.ndarray:
        """Encode taxon IDs into a float32 one-hot matrix.

        Args:
            taxa: Sequence of taxon ID strings.

        Returns:
            Float32 array of shape ``(len(taxa), output_dim)``.
        """
        if not self._vocab and self.top_k > 0:
            raise RuntimeError("TaxonomyEncoder must be fitted before calling transform")
        n = len(taxa)
        other_col = len(self._vocab)
        out = np.zeros((n, other_col + 1), dtype=np.float32)
        for row, taxon in enumerate(taxa):
            col = self._vocab.get(str(taxon), other_col)
            out[row, col] = 1.0
        return out

    def fit_transform(self, taxa: Sequence[str]) -> np.ndarray:
        """Fit on training taxa and return their one-hot encoding.

        Args:
            taxa: Sequence of taxon ID strings.

        Returns:
            Float32 array of shape ``(len(taxa), output_dim)``.
        """
        return self.fit(taxa).transform(taxa)
