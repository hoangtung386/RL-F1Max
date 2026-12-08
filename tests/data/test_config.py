"""Tests for YAML config loading, merging, saving, and schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from rl_f1max.config.loader import deep_merge, load_yaml, save_yaml
from rl_f1max.config.schemas import DataConfig, PathsConfig, RLConfig


def test_yaml_round_trip_and_deep_merge(tmp_path: Path) -> None:
    base = {"a": 1, "nested": {"x": 10, "y": 20}}
    override = {"nested": {"y": 99, "z": 30}}
    merged = deep_merge(base, override)
    assert merged == {"a": 1, "nested": {"x": 10, "y": 99, "z": 30}}
    assert base["nested"]["y"] == 20  # inputs are not mutated

    out = save_yaml(merged, tmp_path / "resolved.yaml")
    assert load_yaml(out) == merged


def test_config_schema_validation() -> None:
    paths = PathsConfig.from_dict({"dataset_dir": "custom_dataset"})
    assert paths.dataset_dir == Path("custom_dataset")

    data_cfg = DataConfig()
    assert data_cfg.n_outer_folds == 5

    with pytest.raises(ValueError, match="n_outer_folds"):
        DataConfig(n_outer_folds=1)
    with pytest.raises(ValueError, match="action_mode"):
        RLConfig(action_mode="invalid")
    with pytest.raises(ValueError, match="tau_min"):
        RLConfig(tau_min=0.8, tau_max=0.2)
