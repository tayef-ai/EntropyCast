from __future__ import annotations

import numpy as np
import pytest
import torch

from entropycast.models import (
    RidgeForecaster,
    TrainSettings,
    build_forecaster,
    resolve_device,
    set_global_seed,
)

TINY_KWARGS = {
    "lstm": {"hidden_size": 8, "num_layers": 1, "dropout": 0.0},
    "transformer": {"d_model": 8, "num_heads": 2, "num_layers": 1, "dim_feedforward": 16, "dropout": 0.0},
    "hybrid": {
        "conv_filters": 4, "kernel_size": 3, "lstm_units": 8, "d_model": 8,
        "num_heads": 2, "dense_units": [8], "dropout": 0.0,
    },
}


def _toy_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_train, n_val, seq_len, n_features, horizon = 48, 12, 4, 3, 2
    x_train = rng.normal(size=(n_train, seq_len, n_features)).astype("float32")
    x_val = rng.normal(size=(n_val, seq_len, n_features)).astype("float32")
    # A learnable target depending mostly on the last timestep.
    y_train = np.stack([x_train[:, -1, :] * 0.5 + 0.1, x_train[:, -2, :] * 0.2], axis=1)
    y_val = np.stack([x_val[:, -1, :] * 0.5 + 0.1, x_val[:, -2, :] * 0.2], axis=1)
    return x_train, y_train, x_val, y_val


def test_persistence_and_ridge_forecasters():
    xtr, ytr, xva, yva = _toy_data()
    persistence = build_forecaster("persistence", 4, 2, 3, TrainSettings(epochs=1))
    persistence.fit(xtr, ytr, xva, yva)
    pred = persistence.predict(xva)
    assert pred.shape == (12, 2, 3)
    np.testing.assert_allclose(pred[:, 0, :], xva[:, -1, :])
    np.testing.assert_allclose(pred[:, 1, :], xva[:, -1, :])

    ridge = RidgeForecaster(alpha=0.1)
    ridge.fit(xtr, ytr, xva, yva)
    pred_r = ridge.predict(xva)
    assert pred_r.shape == (12, 2, 3)
    assert np.isfinite(pred_r).all()


@pytest.mark.parametrize("name", ["lstm", "transformer", "hybrid"])
def test_torch_forecasters_fit_and_predict(name):
    xtr, ytr, xva, yva = _toy_data()
    settings = TrainSettings(epochs=2, batch_size=16, patience=2, learning_rate=0.01, device="cpu", seed=3)
    model = build_forecaster(name, 4, 2, 3, settings, TINY_KWARGS[name])
    model.fit(xtr, ytr, xva, yva)
    pred = model.predict(xva)
    assert pred.shape == (12, 2, 3)
    assert np.isfinite(pred).all()
    assert len(model.history_["train_loss"]) == len(model.history_["val_loss"]) >= 1
    assert model.best_epoch_ >= 0


def test_hybrid_training_is_seed_deterministic_on_cpu():
    xtr, ytr, xva, yva = _toy_data()
    settings = TrainSettings(epochs=3, batch_size=16, patience=3, learning_rate=0.01, device="cpu", seed=11)
    preds = []
    for _ in range(2):
        set_global_seed(11)
        model = build_forecaster("hybrid", 4, 2, 3, settings, TINY_KWARGS["hybrid"])
        model.fit(xtr, ytr, xva, yva)
        preds.append(model.predict(xva))
    np.testing.assert_allclose(preds[0], preds[1], atol=1e-6, rtol=1e-5)


def test_invalid_architecture_and_device_errors():
    with pytest.raises(ValueError, match="divisible"):
        build_forecaster(
            "hybrid", 4, 2, 3, TrainSettings(epochs=1),
            {"d_model": 7, "num_heads": 2},
        )
    assert resolve_device("cpu") == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")
    with pytest.raises(ValueError, match="Unknown forecaster"):
        build_forecaster("nope", 4, 2, 3, TrainSettings(epochs=1))
