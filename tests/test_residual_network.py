"""Tests for PyTorch residual MLP training, normalization, and reproducibility."""

from __future__ import annotations

import numpy as np
import torch

from backend.models.residual_network import (
    Normalizer,
    ResidualTrainingConfig,
    train_residual_ensemble,
)


def test_normalizer_roundtrip() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[1.0, -2.0, 3.0], scale=[0.5, 4.0, 1.5], size=(100, 3))
    norm = Normalizer.fit(data)
    scaled = norm.transform(data)
    recovered = norm.inverse_transform(scaled)
    np.testing.assert_allclose(scaled.mean(axis=0), np.zeros(3), atol=1e-7)
    np.testing.assert_allclose(scaled.std(axis=0), np.ones(3), atol=1e-7)
    np.testing.assert_allclose(recovered, data, atol=1e-7)


def test_residual_mlp_learns_nonlinear_drag() -> None:
    rng = np.random.default_rng(10)
    n_train, n_val, n_test = 1200, 300, 300
    x_all = np.column_stack(
        [
            rng.uniform(-np.pi, np.pi, size=n_train + n_val + n_test),
            rng.uniform(-4.0, 4.0, size=n_train + n_val + n_test),
            rng.uniform(-4.0, 4.0, size=n_train + n_val + n_test),
        ]
    )
    # Synthetic residual: 1.0 * omega - 0.6 * omega * |omega|
    y_all = 1.0 * x_all[:, 1] - 0.6 * x_all[:, 1] * np.abs(x_all[:, 1])

    cfg = ResidualTrainingConfig(
        hidden_dims=(64, 64),
        activation="tanh",
        learning_rate=3e-3,
        batch_size=128,
        max_epochs=120,
        patience=20,
        ensemble_size=1,
        seed=42,
        prefer_cuda=False,
    )
    result = train_residual_ensemble(
        x_train=x_all[:n_train],
        y_train=y_all[:n_train],
        x_val=x_all[n_train : n_train + n_val],
        y_val=y_all[n_train : n_train + n_val],
        config=cfg,
        device=torch.device("cpu"),
    )

    pred, std = result.ensemble.predict(x_all[n_train + n_val :])
    rmse = float(np.sqrt(np.mean((pred - y_all[n_train + n_val :]) ** 2)))
    assert rmse < 0.25
    assert np.allclose(std, 0.0)
    assert result.histories[0].val_losses[-1] < result.histories[0].val_losses[0]


def test_residual_training_reproducible_on_cpu() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 3))
    y = -0.5 * x[:, 1] * np.abs(x[:, 1])

    cfg = ResidualTrainingConfig(
        hidden_dims=(16, 16),
        max_epochs=15,
        patience=10,
        ensemble_size=2,
        seed=123,
        prefer_cuda=False,
    )
    r1 = train_residual_ensemble(x[:150], y[:150], x[150:], y[150:], cfg, device=torch.device("cpu"))
    r2 = train_residual_ensemble(x[:150], y[:150], x[150:], y[150:], cfg, device=torch.device("cpu"))

    p1, _ = r1.ensemble.predict(x[150:])
    p2, _ = r2.ensemble.predict(x[150:])
    np.testing.assert_allclose(p1, p2, atol=1e-6)
