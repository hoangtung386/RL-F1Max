"""Memory-efficient PyTorch Dataset over embeddings and sparse CSR labels."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


class ProteinEmbeddingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset yielding ``(embedding, dense_label_row)`` without densifying all labels.

    Attributes:
        embeddings: Float32 array of shape ``(n_proteins, emb_dim)``.
        labels: Sparse CSR matrix of shape ``(n_proteins, n_targets)``.
        indices: Optional subset of row indices exposed by this dataset.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        labels: sp.csr_matrix,
        indices: np.ndarray | None = None,
    ) -> None:
        """Initialize the dataset.

        Args:
            embeddings: Array of shape ``(N, D)``.
            labels: Sparse CSR label matrix of shape ``(N, K)``.
            indices: Optional 1-D integer array selecting a subset of proteins.
        """
        if embeddings.shape[0] != labels.shape[0]:
            raise ValueError("embeddings and labels must have the same number of rows")
        self.embeddings = embeddings
        self.labels = labels.tocsr()
        self.indices = (
            np.arange(embeddings.shape[0], dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )

    def __len__(self) -> int:
        """Return number of proteins in this dataset view."""
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one protein's embedding and float32 target label vector."""
        row_idx = int(self.indices[item])
        x = torch.as_tensor(np.asarray(self.embeddings[row_idx], dtype=np.float32))
        y_dense = self.labels[row_idx].toarray().ravel().astype(np.float32)
        y = torch.from_numpy(y_dense)
        return x, y
