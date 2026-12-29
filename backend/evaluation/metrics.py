"""Core error metrics for state prediction, rollouts, and system identification."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class RegressionMetrics:
    """Standard error statistics comparing predictions against ground truth."""

    mae: float
    rmse: float
    max_abs_error: float
    r2: float

    def to_dict(self) -> dict[str, float]:
        """Serialize metrics to a JSON-friendly dict."""
        return asdict(self)


@dataclass(frozen=True)
class ParameterErrorSummary:
    """Comparison between estimated baseline parameters and hidden true values."""

    true_params: dict[str, float]
    estimated_params: dict[str, float]
    abs_errors: dict[str, float]
    rel_errors_pct: dict[str, float]
    omitted_term: str
    omitted_parameter_value: float

    def to_dict(self) -> dict[str, object]:
        """Serialize parameter error summary to a JSON-friendly dict."""
        return asdict(self)


def compute_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination (R^2)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0:
        return 0.0
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 0.0:
        return 1.0 if ss_res <= 1e-16 else 0.0
    return 1.0 - (ss_res / ss_tot)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RegressionMetrics:
    """Compute MAE, RMSE, max absolute error, and R^2 between arrays."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    err = yp - yt
    abs_err = np.abs(err)
    return RegressionMetrics(
        mae=float(np.mean(abs_err)),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        max_abs_error=float(np.max(abs_err)),
        r2=compute_r2_score(yt, yp),
    )


def compute_parameter_errors(
    estimated_k: float,
    estimated_c: float,
    estimated_a: float,
    true_params: dict[str, float],
) -> ParameterErrorSummary:
    """Evaluate baseline parameter estimation errors strictly inside evaluation.

    The omitted quadratic drag parameter ``q`` is recorded separately to explain
    systematic bias in the estimated linear damping coefficient ``c``.
    """
    est = {
        "k": float(estimated_k),
        "c": float(estimated_c),
        "a": float(estimated_a),
    }
    true_subset = {
        "k": float(true_params["k"]),
        "c": float(true_params["c"]),
        "a": float(true_params["a"]),
    }
    abs_err = {name: abs(est[name] - true_subset[name]) for name in ("k", "c", "a")}
    rel_err = {
        name: (
            (abs_err[name] / abs(true_subset[name])) * 100.0
            if true_subset[name] != 0.0
            else float("inf")
        )
        for name in ("k", "c", "a")
    }
    return ParameterErrorSummary(
        true_params=dict(true_params),
        estimated_params=est,
        abs_errors=abs_err,
        rel_errors_pct=rel_err,
        omitted_term="-q * omega * |omega|",
        omitted_parameter_value=float(true_params["q"]),
    )
