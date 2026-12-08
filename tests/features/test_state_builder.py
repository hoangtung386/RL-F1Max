"""Tests for leak-free policy state extraction and ablation flags."""

from __future__ import annotations

import numpy as np

from rl_f1max.features.state_builder import PolicyStateBuilder


def test_state_builder_full_and_ablations() -> None:
    rng = np.random.default_rng(0)
    probs_tr = rng.random((20, 8)).astype(np.float32)
    probs_va = rng.random((6, 8)).astype(np.float32)
    emb_tr = rng.normal(size=(20, 16)).astype(np.float32)
    emb_va = rng.normal(size=(6, 16)).astype(np.float32)
    taxa_tr = ["9606"] * 10 + ["10090"] * 10
    taxa_va = ["9606", "7227", "10090", "unknown", "9606", "10090"]
    depth_bins = np.array([0, 0, 1, 1, 2, 2, 3, 3])

    full_builder = PolicyStateBuilder(
        use_embedding_pca=True, use_taxon=True, pca_dim=4, top_taxa=2, n_depth_bins=4
    )
    s_tr = full_builder.fit_transform(
        probs_tr, depth_bins=depth_bins, embeddings=emb_tr, taxa=taxa_tr
    )
    s_va = full_builder.transform(probs_va, depth_bins=depth_bins, embeddings=emb_va, taxa=taxa_va)
    assert s_tr.shape[0] == 20
    assert s_va.shape == (6, s_tr.shape[1])
    assert np.all(np.isfinite(s_tr)) and np.all(np.isfinite(s_va))

    no_emb = PolicyStateBuilder(use_embedding_pca=False, use_taxon=True, top_taxa=2, n_depth_bins=4)
    s_no_emb = no_emb.fit_transform(probs_tr, depth_bins=depth_bins, taxa=taxa_tr)
    assert s_no_emb.shape[1] == s_tr.shape[1] - 4

    no_tax = PolicyStateBuilder(use_embedding_pca=True, use_taxon=False, pca_dim=4, n_depth_bins=4)
    s_no_tax = no_tax.fit_transform(probs_tr, depth_bins=depth_bins, embeddings=emb_tr)
    assert s_no_tax.shape[1] == s_tr.shape[1] - 3  # 2 top taxa + 1 other
