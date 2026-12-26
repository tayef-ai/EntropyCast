"""Forecasting models.

The persistence, ridge, LSTM, transformer, and hybrid forecasters share one
interface and never receive attack labels.  The hybrid model is a PyTorch port
of the original notebook's CNN–LSTM–Transformer architecture, generalized to
multivariate inputs and multi-horizon outputs.
"""

from __future__ import annotations

import copy
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

try:  # Keep persistence/ridge usable in minimal environments.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = TensorDataset = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> str:
    if not TORCH_AVAILABLE:
        return "cpu"
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment")
    if device == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is not available in this environment")
    return device


@dataclass
class TrainSettings:
    epochs: int = 30
    batch_size: int = 64
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    device: str = "auto"
    seed: int = 42


class Forecaster(ABC):
    name: str = "base"
    history_: dict[str, list[float]]

    @abstractmethod
    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "Forecaster":
        raise NotImplementedError

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PersistenceForecaster(Forecaster):
    """Repeat the last observed entropy vector for every future horizon."""

    name = "persistence"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "PersistenceForecaster":
        self.horizon_ = int(y_train.shape[1])
        self.history_ = {}
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        last = x[:, -1:, :]
        return np.repeat(last, self.horizon_, axis=1).astype(np.float64)


class RidgeForecaster(Forecaster):
    """Multi-output ridge regression on the flattened input window."""

    name = "ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "RidgeForecaster":
        from sklearn.linear_model import Ridge

        n, seq_len, n_features = x_train.shape
        self.horizon_ = int(y_train.shape[1])
        self.n_features_ = int(n_features)
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(x_train.reshape(n, seq_len * n_features), y_train.reshape(n, -1))
        self.history_ = {}
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        n, seq_len, n_features = x.shape
        pred = self.model_.predict(x.reshape(n, seq_len * n_features))
        return pred.reshape(n, self.horizon_, self.n_features_).astype(np.float64)


if TORCH_AVAILABLE:

    class PositionalEmbedding(nn.Module):
        """Learned additive positional embedding, as in the original notebook."""

        def __init__(self, max_len: int, d_model: int) -> None:
            super().__init__()
            self.position = nn.Parameter(torch.zeros(1, max_len, d_model))
            nn.init.normal_(self.position, mean=0.0, std=0.02)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.position[:, : x.shape[1], :]

    class HybridForecasterModel(nn.Module):
        """CNN + LSTM + self-attention branches fused by dense layers."""

        def __init__(
            self,
            seq_len: int,
            n_features: int,
            horizon: int,
            conv_filters: int = 65,
            kernel_size: int = 7,
            lstm_units: int = 80,
            d_model: int = 128,
            num_heads: int = 2,
            dense_units: tuple[int, ...] = (86, 94),
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            if d_model % num_heads != 0:
                raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
            self.horizon = horizon
            self.n_features = n_features

            # CNN branch: local temporal filters, per-timestep layer norm,
            # pooling, dropout, flatten (mirrors the original design).
            self.conv = nn.Conv1d(n_features, conv_filters, kernel_size=kernel_size, padding="same")
            self.conv_norm = nn.LayerNorm(conv_filters)
            self.conv_pool = nn.MaxPool1d(kernel_size=2, ceil_mode=True)
            self.conv_drop = nn.Dropout(dropout)
            pooled_len = math.ceil(seq_len / 2)
            self.cnn_dim = conv_filters * pooled_len

            # LSTM branch: last hidden state summarizes sequential dependence.
            self.lstm = nn.LSTM(n_features, lstm_units, batch_first=True)
            self.lstm_drop = nn.Dropout(dropout)

            # Transformer branch: projection + positional embedding + MHA.
            self.input_proj = nn.Linear(n_features, d_model)
            self.pos_emb = PositionalEmbedding(seq_len, d_model)
            self.attention = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.transformer_drop = nn.Dropout(dropout)
            self.transformer_dim = seq_len * d_model

            fused_dim = self.cnn_dim + lstm_units + self.transformer_dim
            dense: list[nn.Module] = []
            last = fused_dim
            for units in dense_units:
                dense.append(nn.Linear(last, int(units)))
                dense.append(nn.ReLU())
                dense.append(nn.Dropout(dropout))
                last = int(units)
            self.head = nn.Sequential(*dense)
            self.output = nn.Linear(last, horizon * n_features)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            batch = x.shape[0]

            cnn = self.conv(x.transpose(1, 2))              # (B, C, T)
            cnn = torch.relu(cnn)
            cnn = self.conv_norm(cnn.transpose(1, 2))      # (B, T, C)
            cnn = self.conv_pool(cnn.transpose(1, 2))      # (B, C, T')
            cnn = self.conv_drop(cnn).flatten(1)

            _, (hidden, _) = self.lstm(x)
            lstm = self.lstm_drop(hidden[-1])

            projected = self.input_proj(x)
            projected = self.pos_emb(projected)
            attn, _ = self.attention(projected, projected, projected, need_weights=False)
            attn = self.transformer_drop(attn).flatten(1)

            fused = torch.cat([cnn, lstm, attn], dim=1)
            out = self.output(self.head(fused))
            return out.view(batch, self.horizon, self.n_features)

    class LSTMForecasterModel(nn.Module):
        def __init__(
            self, n_features: int, horizon: int, hidden_size: int = 80,
            num_layers: int = 1, dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.horizon = horizon
            self.n_features = n_features
            self.lstm = nn.LSTM(
                n_features, hidden_size, num_layers=num_layers, batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.drop = nn.Dropout(dropout)
            self.output = nn.Linear(hidden_size, horizon * n_features)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            batch = x.shape[0]
            _, (hidden, _) = self.lstm(x)
            out = self.output(self.drop(hidden[-1]))
            return out.view(batch, self.horizon, self.n_features)

    class TransformerForecasterModel(nn.Module):
        def __init__(
            self, seq_len: int, n_features: int, horizon: int, d_model: int = 64,
            num_heads: int = 4, num_layers: int = 1, dim_feedforward: int = 128,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            if d_model % num_heads != 0:
                raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
            self.horizon = horizon
            self.n_features = n_features
            self.input_proj = nn.Linear(n_features, d_model)
            self.pos_emb = PositionalEmbedding(seq_len, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=num_heads, dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)
            self.output = nn.Linear(d_model, horizon * n_features)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            batch = x.shape[0]
            z = self.pos_emb(self.input_proj(x))
            z = self.norm(self.encoder(z))
            out = self.output(self.drop(z[:, -1, :]))
            return out.view(batch, self.horizon, self.n_features)

else:  # pragma: no cover
    PositionalEmbedding = HybridForecasterModel = LSTMForecasterModel = TransformerForecasterModel = None  # type: ignore


class TorchForecaster(Forecaster):
    """Training wrapper shared by the neural forecasters."""

    def __init__(
        self,
        name: str,
        model_factory: Callable[[], "nn.Module"],
        settings: TrainSettings,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for neural forecasters. Install 'torch' to use them.")
        self.name = name
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.model_factory = model_factory
        self.model_: "nn.Module | None" = None
        self.history_ = {}

    def _new_model(self) -> "nn.Module":
        return self.model_factory()

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "TorchForecaster":
        self.history_ = {}
        if x_train.shape[0] == 0 or x_val.shape[0] == 0:
            raise ValueError("Training and validation sequence sets must be non-empty")
        self.horizon_ = int(y_train.shape[1])
        self.n_features_ = int(y_train.shape[2])

        model = self._new_model().to(self.device)
        self.model_ = model
        train_ds = TensorDataset(
            torch.as_tensor(x_train, dtype=torch.float32),
            torch.as_tensor(y_train, dtype=torch.float32),
        )
        generator = torch.Generator()
        generator.manual_seed(int(self.settings.seed))
        train_loader = DataLoader(
            train_ds, batch_size=min(self.settings.batch_size, len(train_ds)),
            shuffle=True, generator=generator, num_workers=0,
            pin_memory=(self.device.startswith("cuda")),
        )
        x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=self.device)
        y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.settings.learning_rate, weight_decay=self.settings.weight_decay
        )
        loss_fn = nn.MSELoss()
        best_state = copy.deepcopy(model.state_dict())
        best_val = float("inf")
        stale = 0
        train_losses: list[float] = []
        val_losses: list[float] = []

        for _epoch in range(self.settings.epochs):
            model.train()
            running = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                running += float(loss.detach().cpu()) * len(xb)
                seen += len(xb)
            train_losses.append(running / max(seen, 1))

            model.eval()
            with torch.no_grad():
                val_total = 0.0
                for start in range(0, len(x_val_t), 1024):
                    xb = x_val_t[start:start + 1024]
                    yb = y_val_t[start:start + 1024]
                    val_total += float(loss_fn(model(xb), yb).detach().cpu()) * len(xb)
                val_loss = val_total / len(x_val_t)
            val_losses.append(float(val_loss))

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.settings.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        self.history_ = {"train_loss": train_losses, "val_loss": val_losses}
        self.best_val_loss_ = float(best_val)
        self.best_epoch_ = int(np.argmin(val_losses)) if val_losses else 0
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Forecaster has not been fitted")
        x = np.asarray(x, dtype=np.float32)
        self.model_.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x), 512):
                xb = torch.as_tensor(x[start:start + 512], dtype=torch.float32, device=self.device)
                out = self.model_(xb).detach().cpu().numpy()
                outputs.append(out)
        return np.concatenate(outputs, axis=0).astype(np.float64)


def build_forecaster(
    name: str,
    seq_len: int,
    horizon: int,
    n_features: int,
    train_settings: TrainSettings,
    model_kwargs: dict[str, Any] | None = None,
) -> Forecaster:
    """Factory for all supported forecasters."""
    model_kwargs = dict(model_kwargs or {})
    if name == "persistence":
        return PersistenceForecaster()
    if name == "ridge":
        return RidgeForecaster(alpha=float(model_kwargs.get("alpha", 1.0)))

    if not TORCH_AVAILABLE:
        raise ImportError(f"Model '{name}' requires PyTorch, which is not installed")

    if name == "hybrid":
        kwargs = {
            "conv_filters": 65, "kernel_size": 7, "lstm_units": 80, "d_model": 128,
            "num_heads": 2, "dense_units": (86, 94), "dropout": 0.3,
        }
        kwargs.update(model_kwargs)
        if int(kwargs["d_model"]) % int(kwargs["num_heads"]) != 0:
            raise ValueError(
                f"d_model={kwargs['d_model']} must be divisible by num_heads={kwargs['num_heads']}"
            )
        kwargs["dense_units"] = tuple(int(v) for v in kwargs["dense_units"])
        factory = lambda: HybridForecasterModel(
            seq_len=seq_len, n_features=n_features, horizon=horizon, **kwargs
        )
    elif name == "lstm":
        kwargs = {"hidden_size": 80, "num_layers": 1, "dropout": 0.2}
        kwargs.update(model_kwargs)
        factory = lambda: LSTMForecasterModel(
            n_features=n_features, horizon=horizon, **kwargs
        )
    elif name == "transformer":
        kwargs = {"d_model": 64, "num_heads": 4, "num_layers": 1, "dim_feedforward": 128, "dropout": 0.1}
        kwargs.update(model_kwargs)
        if int(kwargs["d_model"]) % int(kwargs["num_heads"]) != 0:
            raise ValueError(
                f"d_model={kwargs['d_model']} must be divisible by num_heads={kwargs['num_heads']}"
            )
        factory = lambda: TransformerForecasterModel(
            seq_len=seq_len, n_features=n_features, horizon=horizon, **kwargs
        )
    else:
        raise ValueError(f"Unknown forecaster '{name}'")
    return TorchForecaster(name=name, model_factory=factory, settings=train_settings)
