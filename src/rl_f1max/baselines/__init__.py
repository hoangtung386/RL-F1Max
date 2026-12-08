"""Reference, post-hoc threshold, and supervised oracle baselines."""

from rl_f1max.baselines.oracle import compute_oracle_thresholds
from rl_f1max.baselines.reference import KNNEmbeddingBaseline, NaiveBaseline
from rl_f1max.baselines.supervised_policy import (
    SupervisedPolicyTrainer,
    SupervisedThresholdNetwork,
    SupervisedTrainResult,
)
from rl_f1max.baselines.thresholds import (
    fit_global_threshold,
    fit_per_class_thresholds,
    fit_per_depth_thresholds,
)

__all__ = [
    "KNNEmbeddingBaseline",
    "NaiveBaseline",
    "SupervisedPolicyTrainer",
    "SupervisedThresholdNetwork",
    "SupervisedTrainResult",
    "compute_oracle_thresholds",
    "fit_global_threshold",
    "fit_per_class_thresholds",
    "fit_per_depth_thresholds",
]
