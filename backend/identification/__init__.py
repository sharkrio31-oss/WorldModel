"""Mathematical system identification package."""

from .smoothing import (
    build_weak_form_linear_system,
    savitzky_golay_coeffs,
    savitzky_golay_filter,
    weak_form_weights,
)
from .system_identifier import (
    AccelerationDataset,
    IdentifiedParameters,
    SystemIdentifier,
    extract_acceleration_dataset,
)

__all__ = [
    "AccelerationDataset",
    "IdentifiedParameters",
    "SystemIdentifier",
    "build_weak_form_linear_system",
    "extract_acceleration_dataset",
    "savitzky_golay_coeffs",
    "savitzky_golay_filter",
    "weak_form_weights",
]
