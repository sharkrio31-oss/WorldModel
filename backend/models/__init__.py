"""Learned residual and hybrid world models."""

from .hybrid_model import HybridRolloutResult, HybridWorldModel
from .residual_network import (
    FeatureMode,
    Normalizer,
    ResidualEnsemble,
    ResidualMLP,
    ResidualTrainingConfig,
    ResidualTrainingResult,
    SingleMemberHistory,
    encode_feature_matrix,
    encode_features,
    feature_dim_for_mode,
    train_residual_ensemble,
)

__all__ = [
    "FeatureMode",
    "HybridRolloutResult",
    "HybridWorldModel",
    "Normalizer",
    "ResidualEnsemble",
    "ResidualMLP",
    "ResidualTrainingConfig",
    "ResidualTrainingResult",
    "SingleMemberHistory",
    "encode_feature_matrix",
    "encode_features",
    "feature_dim_for_mode",
    "train_residual_ensemble",
]
