"""Active experimentation and uncertainty-guided exploration package."""

from .loop import (
    ActiveLearningConfig,
    RoundRecord,
    TrialResult,
    compute_interactions_to_target,
    run_active_learning_trial,
)
from .strategies import (
    CandidateExperiment,
    RandomExperimentSelector,
    SelectionResult,
    UncertaintyGuidedSelector,
    compute_action_penalty,
)

__all__ = [
    "ActiveLearningConfig",
    "CandidateExperiment",
    "RandomExperimentSelector",
    "RoundRecord",
    "SelectionResult",
    "TrialResult",
    "UncertaintyGuidedSelector",
    "compute_action_penalty",
    "compute_interactions_to_target",
    "run_active_learning_trial",
]
