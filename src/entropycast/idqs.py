"""Benign-calibrated re-implementation of IDQS for leak-free comparison.

Reference
---------
M. Nakip, "A Predictive Neural Network Architecture for Early Detection of
Low-Rate Cyberattacks," *Knowledge-Based Systems* 343 (2026) 115995.
https://doi.org/10.1016/j.knosys.2026.115995

IDQS has two components: the Recurrent Trend Predictive QoS predictor
(RTP-QoS) and the Pairwise Decision Model (PDM).  RTP-QoS forecasts throughput
(a QoS metric) from four traffic features: packets/s, bytes/packet, flows/s and
average flow duration.  It runs a modified rTPNN level/trend predictor per
feature, concatenates the predicted levels and trends, passes them through
three fully connected layers and finally through a recurrent output neuron
that mixes the network output with the current observation and the previous
forecast.  The PDM compares actual and forecast QoS over recent slots and
combines them with future forecasts to decide whether an attack is present.

Adaptation documented for this repository
-----------------------------------------
*Published PDM vs. this protocol.*  The published PDM is a supervised softmax
classifier trained on labelled attack/no-attack QoS pairs.  EntropyCast's
protocol forbids attack labels in training, validation and calibration, so the
supervised PDM cannot be trained without leaking test-era labels.  We keep the
RTP-QoS predictor as published (benign training and validation only) and
replace the PDM classifier with a label-free comparator over the same
actual--forecast QoS pairs: at slot ``t`` the score is the largest absolute
normalised forecast residual among the ``T`` most recent pairs, with
``T = tau = 5`` (matching the published 50 s forecast lead).  Thresholds are
then set with exactly the same benign-calibration rules used by EntropyCast
(block-conformal single threshold, fixed-baseline two-sided CUSUM and its
gated-adaptive variant).

*Flow-level vs. window-level data.*  BCCC-CIC-IDS2017 splits provide one
record per completed flow with whole-flow packet/byte counters and durations
up to hours.  Treating a completed long flow's whole counters as a single
10 s observation would create huge outliers unrelated to when the traffic
occurred.  Packets and bytes are therefore apportioned uniformly over each
flow's recorded lifetime across the 10 s slots it overlaps; flows/s counts
flow starts and average flow duration averages the durations of flows that
start in the slot.  The QoS series is throughput in bytes/s per slot.

*Numeric details not fixed in the paper.*  The heavy-tailed apportioned
features and QoS are log1p-transformed and max-scaled with training-split
statistics only (no validation, calibration or test statistics are used).
Level/trend/output mixing weights are parameterised by softmax simplexes,
the QoS predictor uses ReLU hidden layers, hidden sizes are (32, 16, 8), and
the first ``tau`` slots use boundary warm starts.  Optimisation uses Adam with
learning rate 0.01, weight decay 1e-5, gradient clipping at 1.0 and early
stopping on validation MSE.  These choices are fixed once for both datasets
and all seeds; they are not tuned on the test split.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .calibration import block_conformal_threshold
from .config import ExperimentConfig, SegmentConfig
from .data import BENIGN_LABELS, DataFileResolver, normalize_name
from .detection import CUSUMDetector, alarm_active_mask, calibrate_cusum
from .metrics import bootstrap_window_metrics, evaluate_detection

IDQS_FEATURES: tuple[str, ...] = (
    "packets_per_second",
    "bytes_per_packet",
    "flows_per_second",
    "flow_duration",
)
IDQS_QOS = "qos_throughput_bps"
IDQS_MODEL_NAME = "idqs_rtpqos"
IDQS_REFERENCE = {
    "authors": "Nakip, M.",
    "year": 2026,
    "title": (
        "A Predictive Neural Network Architecture for Early Detection of "
        "Low-Rate Cyberattacks"
    ),
    "journal": "Knowledge-Based Systems",
    "volume": "343",
    "article": "115995",
    "publisher": "Elsevier",
    "doi": "10.1016/j.knosys.2026.115995",
    "arxiv": "2606.18771",
}
IDQS_VARIANT_LABELS = {
    "conformal_threshold": "Block-conformal threshold",
    "cusum_fixed": "Fixed-baseline CUSUM",
    "cusum_gated_adaptive": "Gated-adaptive CUSUM",
}


class IDQSDataError(ValueError):
    """Raised when flow data cannot be converted into IDQS feature windows."""


# ---------------------------------------------------------------------------
# Flow loading and apportioned 10 s window tables
# ---------------------------------------------------------------------------

_IDQS_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "flow_timestamp", "start_time", "first_seen"),
    "duration": ("duration", "flow_duration"),
    "packets_count": ("packets_count", "total_packets", "packets", "tot_pkts", "tot_fwd_pkts"),
    "total_payload_bytes": (
        "total_payload_bytes", "total_bytes", "total_length_of_fwd_header",
        "tot_bytes", "bytes",
    ),
    "label": ("label", "class", "attack_type", "attack", "category"),
}


def _resolve_idqs_columns(header: Sequence[object]) -> dict[str, str]:
    by_norm = {normalize_name(name): str(name) for name in header}
    resolved: dict[str, str] = {}
    for canonical, aliases in _IDQS_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in by_norm:
                resolved[canonical] = by_norm[alias]
                break
    missing = [key for key in _IDQS_COLUMN_ALIASES if key not in resolved]
    if missing:
        raise IDQSDataError(
            f"Flow file is missing columns needed by IDQS for {missing}. "
            f"Normalized header sample: {sorted(by_norm)[:30]}"
        )
    return resolved


def load_idqs_flows(
    path: str | os.PathLike[str],
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load only the columns IDQS needs, preserving labels for evaluation."""
    path = Path(path)
    if not path.exists():
        raise IDQSDataError(f"Flow file does not exist: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = _resolve_idqs_columns(header)
    actual = list(dict.fromkeys(cols.values()))
    raw = pd.read_csv(path, usecols=actual, low_memory=False)
    raw = raw.rename(columns={actual_name: canonical for canonical, actual_name in cols.items()})

    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    if getattr(raw["timestamp"].dt, "tz", None) is not None:
        raw["timestamp"] = raw["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    raw = raw.dropna(subset=["timestamp"]).copy()
    if start is not None:
        raw = raw[raw["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        raw = raw[raw["timestamp"] < pd.Timestamp(end)]
    if raw.empty:
        raise IDQSDataError(
            f"No flows remain in {path.name} for the requested time range [{start}, {end})"
        )

    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = raw["timestamp"]
    out["duration"] = pd.to_numeric(raw["duration"], errors="coerce").clip(lower=0).fillna(0.0)
    out["packets_count"] = pd.to_numeric(raw["packets_count"], errors="coerce").fillna(0.0).clip(lower=0)
    out["total_payload_bytes"] = (
        pd.to_numeric(raw["total_payload_bytes"], errors="coerce").fillna(0.0).clip(lower=0)
    )
    label_text = raw["label"].astype("string").str.strip()
    is_attack = ~label_text.fillna("").str.lower().isin(BENIGN_LABELS)
    out["is_attack"] = is_attack.fillna(False).astype(bool)
    out["attack_type"] = np.where(out["is_attack"], label_text.fillna("attack"), "benign").astype(str)
    return out.reset_index(drop=True)


def build_idqs_segment_table(
    segment: SegmentConfig,
    window: str,
    resolver: DataFileResolver,
    max_forward_fill: int = 6,
) -> pd.DataFrame:
    """Build a regular slot table with IDQS traffic features and QoS throughput.

    Whole-flow packets and bytes are apportioned to every 10 s slot overlapped
    by the flow in proportion to the overlap with its recorded lifetime.  A
    slot is labelled as attack when at least one attack flow starts in it,
    which matches EntropyCast's window-label convention.
    """
    window_td = pd.Timedelta(window)
    if window_td <= pd.Timedelta(0):
        raise IDQSDataError("window must be a positive duration")
    ws = float(window_td.total_seconds())

    frames: list[pd.DataFrame] = []
    declared_starts: list[pd.Timestamp] = []
    declared_ends: list[pd.Timestamp] = []
    for source in segment.sources:
        frames.append(load_idqs_flows(resolver.resolve(source.path), start=source.start, end=source.end))
        if source.start is not None:
            declared_starts.append(pd.Timestamp(source.start))
        if source.end is not None:
            declared_ends.append(pd.Timestamp(source.end))
    if not frames:
        raise IDQSDataError("IDQS segment contains no sources")
    flows = pd.concat(frames, ignore_index=True)
    if flows.empty:
        raise IDQSDataError("IDQS segment contains no flows")

    grid_start = min(declared_starts).floor(window_td) if declared_starts else flows["timestamp"].min().floor(window_td)
    grid_end = max(declared_ends).ceil(window_td) if declared_ends else flows["timestamp"].max().floor(window_td) + window_td
    if grid_end <= grid_start:
        raise IDQSDataError(f"Empty window grid: start={grid_start}, end={grid_end}")
    grid = pd.date_range(start=grid_start, end=grid_end - window_td, freq=window_td, inclusive="both")
    n = len(grid)
    if n == 0:
        raise IDQSDataError("IDQS window grid has zero rows")

    g0 = grid_start.value / 1e9
    starts = flows["timestamp"].astype("int64").to_numpy() / 1e9
    durations = flows["duration"].clip(lower=0).fillna(0.0).to_numpy(dtype=np.float64)
    ends = starts + durations

    start_slot = np.floor((starts - g0) / ws).astype(np.int64)
    end_slot = np.maximum(start_slot, np.floor((ends - g0 - 1e-9) / ws).astype(np.int64))
    a = np.clip(start_slot, 0, n - 1)
    b = np.clip(end_slot, 0, n - 1)
    b = np.maximum(a, b)
    count = b - a + 1

    flow_idx = np.repeat(np.arange(len(flows)), count)
    offsets = np.arange(len(flow_idx)) - np.repeat(np.cumsum(count) - count, count)
    slot = np.repeat(a, count) + offsets
    fs = starts[flow_idx]
    fe = ends[flow_idx]
    fd = durations[flow_idx]
    slot_start = g0 + slot * ws
    slot_end = slot_start + ws
    overlap = np.maximum(0.0, np.minimum(fe, slot_end) - np.maximum(fs, slot_start))
    fraction = np.where(fd > 0, overlap / np.maximum(fd, 1e-12), 1.0)
    fraction = np.clip(fraction, 0.0, 1.0)

    payload = flows["total_payload_bytes"].to_numpy(dtype=np.float64)[flow_idx]
    packets = flows["packets_count"].to_numpy(dtype=np.float64)[flow_idx]
    bytes_window = np.bincount(slot, weights=fraction * payload, minlength=n)
    packets_window = np.bincount(slot, weights=fraction * packets, minlength=n)

    valid = (start_slot >= 0) & (start_slot < n)
    starts_count = np.bincount(a[valid], minlength=n).astype(np.float64)
    duration_sum = np.bincount(a[valid], weights=durations[valid], minlength=n)

    table = pd.DataFrame(index=grid)
    table.index.name = "timestamp"
    table["flows_started"] = starts_count.astype(int)
    table["bytes_window"] = bytes_window
    table["packets_window"] = packets_window
    table["flows_per_second"] = starts_count / ws
    table["packets_per_second"] = packets_window / ws
    with np.errstate(divide="ignore", invalid="ignore"):
        table["bytes_per_packet"] = np.where(packets_window > 0, bytes_window / packets_window, np.nan)
        table["flow_duration"] = np.where(starts_count > 0, duration_sum / starts_count, np.nan)
    table["qos_throughput_bps"] = bytes_window / ws
    for column in ("bytes_per_packet", "flow_duration"):
        filled = table[column].ffill(limit=max_forward_fill)
        table[column] = filled.fillna(0.0).astype(float)

    # Labels are attached after features are computed and are never read by the
    # forecaster or the label-free comparator.
    table["is_attack"] = False
    table["attack_type"] = "benign"
    attack = flows[flows["is_attack"]]
    if len(attack):
        attack_slots = start_slot[attack.index.to_numpy(dtype=np.int64)]
        in_grid = (attack_slots >= 0) & (attack_slots < n)
        if in_grid.any():
            attack_frame = attack.loc[in_grid].copy()
            attack_frame["_slot"] = attack_slots[in_grid]
            table.iloc[np.unique(attack_frame["_slot"].to_numpy(dtype=np.int64)),
                       table.columns.get_loc("is_attack")] = True
            dominant = (
                attack_frame.groupby("_slot")["attack_type"]
                .agg(lambda values: values.value_counts().idxmax())
            )
            for slot_id, attack_type in dominant.items():
                table.iloc[int(slot_id), table.columns.get_loc("attack_type")] = str(attack_type)
    table["is_attack"] = table["is_attack"].astype(bool)
    table["attack_type"] = table["attack_type"].astype(str)
    return table


def build_idqs_tables(
    config: ExperimentConfig,
    resolver: DataFileResolver,
    cache_dir: str | os.PathLike[str] | None = None,
    cache_name: str | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build or load cached IDQS slot tables for all four configured splits."""
    dataset = config.dataset
    cache_prefix = cache_name or "".join(
        ch if ch.isalnum() else "_" for ch in dataset.name
    )[:60]
    out: dict[str, pd.DataFrame] = {}
    for split in ("train", "validation", "calibration", "test"):
        segments = getattr(dataset, split)
        if len(segments) != 1:
            raise IDQSDataError(
                f"IDQS re-implementation expects exactly one contiguous segment for "
                f"dataset.{split}; got {len(segments)}"
            )
        path = Path(cache_dir) / f"{cache_prefix}_{split}.parquet" if cache_dir else None
        if path is not None and path.exists():
            table = pd.read_parquet(path)
            if not isinstance(table.index, pd.DatetimeIndex):
                table.index = pd.to_datetime(table["timestamp"])
            table.index.name = "timestamp"
        else:
            table = build_idqs_segment_table(
                segments[0], dataset.window, resolver,
                max_forward_fill=dataset.max_forward_fill,
            )
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_parquet(path)
        # Cached tables from earlier prototypes may still contain raw NaNs in
        # the two ratio features; apply the same past-only fill budget.
        for column in ("bytes_per_packet", "flow_duration"):
            table[column] = (
                pd.to_numeric(table[column], errors="coerce")
                .ffill(limit=dataset.max_forward_fill)
                .fillna(0.0)
                .astype(float)
            )
        table["is_attack"] = table["is_attack"].astype(bool)
        table["attack_type"] = table["attack_type"].astype(str)
        if verbose:
            print(
                f"[idqs] {split}: windows={len(table)} attack_windows={int(table['is_attack'].sum())} "
                f"time={table.index[0]}..{table.index[-1]}",
                flush=True,
            )
        out[split] = table
    return out


# ---------------------------------------------------------------------------
# Scaling, model and training
# ---------------------------------------------------------------------------

@dataclass
class IDQSSettings:
    tau: int = 5
    pair_window: int = 5
    hidden_sizes: tuple[int, int, int] = (32, 16, 8)
    epochs: int = 60
    patience: int = 8
    learning_rate: float = 0.01
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        if self.tau < 1:
            raise ValueError("IDQS tau must be >= 1")
        if self.pair_window < 1:
            raise ValueError("IDQS pair_window must be >= 1")
        if len(self.hidden_sizes) != 3 or any(h < 1 for h in self.hidden_sizes):
            raise ValueError("IDQS hidden_sizes must contain three positive widths")
        if self.epochs < 1 or self.patience < 1:
            raise ValueError("IDQS epochs and patience must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("IDQS learning_rate must be positive")


def fit_idqs_scaler(train_table: pd.DataFrame) -> dict[str, Any]:
    """Fit train-only log1p/max scaling statistics for features and QoS."""
    x = np.log1p(train_table[list(IDQS_FEATURES)].to_numpy(dtype=np.float64))
    q = np.log1p(train_table[IDQS_QOS].to_numpy(dtype=np.float64))
    feature_max = np.maximum(x.max(axis=0), 1e-9)
    qos_max_log = float(max(q.max(), 1e-9))
    qos_max_raw = float(max(train_table[IDQS_QOS].max(), 1e-9))
    return {
        "features": list(IDQS_FEATURES),
        "qos": IDQS_QOS,
        "feature_max_log": [float(v) for v in feature_max],
        "qos_max_log": qos_max_log,
        "qos_max_raw": qos_max_raw,
        "transform": "log1p_then_train_max",
    }


def _encode_table(table: pd.DataFrame, scaler: dict[str, Any]) -> dict[str, Any]:
    x_log = np.log1p(table[list(IDQS_FEATURES)].to_numpy(dtype=np.float64))
    q_log = np.log1p(table[IDQS_QOS].to_numpy(dtype=np.float64))
    x_norm = x_log / np.asarray(scaler["feature_max_log"], dtype=np.float64)
    q_norm = q_log / float(scaler["qos_max_log"])
    return {
        "x": torch.tensor(x_norm, dtype=torch.float32),
        "q": torch.tensor(q_norm, dtype=torch.float32),
        "q_raw": table[IDQS_QOS].to_numpy(dtype=np.float64),
    }


def _encoded_splits(
    tables: dict[str, pd.DataFrame], scaler: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    return {split: _encode_table(table, scaler) for split, table in tables.items()}


class RTPQoS(nn.Module):
    """Recurrent Trend Predictive QoS predictor (IDQS, Section 3.2)."""

    def __init__(
        self,
        n_features: int = len(IDQS_FEATURES),
        hidden_sizes: tuple[int, int, int] = (32, 16, 8),
    ) -> None:
        super().__init__()
        self.n_features = n_features
        # Softmax simplex parameterisations keep the level, trend and output
        # mixing weights in the spirit of the published convex recurrences.
        self.raw_beta = nn.Parameter(
            torch.log(torch.tensor([[0.80, 0.10, 0.10]] * n_features, dtype=torch.float32))
        )
        self.raw_alpha = nn.Parameter(
            torch.log(torch.tensor([[0.40, 0.40, 0.20]] * n_features, dtype=torch.float32))
        )
        self.fc1 = nn.Linear(2 * n_features, hidden_sizes[0])
        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], hidden_sizes[2])
        self.qos_head = nn.Linear(hidden_sizes[2], 1)
        nn.init.constant_(self.qos_head.bias, -1.0)
        self.raw_gamma = nn.Parameter(torch.log(torch.tensor([0.40, 0.50, 0.10], dtype=torch.float32)))
        self.activation = nn.ReLU()

    def forward_series(
        self, x: torch.Tensor, q: torch.Tensor, tau: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the causal recurrence over one contiguous series.

        For step ``k`` the network emits the forecast for slot ``k + tau``
        using the feature observation at ``k`` and ``k - tau``, the recurrent
        level/trend/output states from ``k - tau``, and the observed QoS at
        ``k``.  Steps ``k < tau`` use boundary warm starts, so no future value
        ever enters an earlier state.
        """
        if tau < 1:
            raise ValueError("tau must be >= 1")
        beta = torch.softmax(self.raw_beta, dim=1)
        alpha = torch.softmax(self.raw_alpha, dim=1)
        gamma = torch.softmax(self.raw_gamma, dim=0)
        total = int(x.shape[0])
        levels: list[torch.Tensor] = []
        trends: list[torch.Tensor] = []
        forecasts: list[torch.Tensor] = []
        for k in range(total):
            xk = x[k]
            if k >= tau:
                x_lag = x[k - tau]
                prev_level = levels[k - tau]
                prev_trend = trends[k - tau]
                prev_forecast = forecasts[k - tau]
            else:
                x_lag = x[0]
                prev_level = xk
                prev_trend = torch.zeros_like(xk)
                prev_forecast = q[k]
            level = beta[:, 0] * xk + beta[:, 1] * x_lag + beta[:, 2] * prev_level
            trend = (
                alpha[:, 0] * (xk - x_lag)
                + alpha[:, 1] * (level - xk)
                + alpha[:, 2] * prev_trend
            )
            z = torch.cat([level, trend])
            h = self.activation(self.fc1(z))
            h = self.activation(self.fc2(h))
            h = self.activation(self.fc3(h))
            core = torch.sigmoid(self.qos_head(h).squeeze(-1))
            q_next = gamma[0] * core + gamma[1] * q[k] + gamma[2] * prev_forecast
            levels.append(level)
            trends.append(trend)
            forecasts.append(q_next)
        return torch.stack(forecasts), torch.stack(levels), torch.stack(trends)


def train_rtpqos(
    arrays: dict[str, dict[str, Any]],
    settings: IDQSSettings,
    seed: int,
    verbose: bool = False,
) -> tuple[RTPQoS, dict[str, Any]]:
    """Train RTP-QoS on benign training slots, early-stopping on validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RTPQoS(hidden_sizes=settings.hidden_sizes)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    x_train, q_train = arrays["train"]["x"], arrays["train"]["q"]
    x_valid, q_valid = arrays["validation"]["x"], arrays["validation"]["q"]
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    epochs_run = 0
    train_loss = float("nan")
    for epoch in range(1, settings.epochs + 1):
        epochs_run = epoch
        model.train()
        optimiser.zero_grad()
        q_hat, _, _ = model.forward_series(x_train, q_train, settings.tau)
        loss = torch.mean((q_hat[:-settings.tau] - q_train[settings.tau:]) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
        optimiser.step()
        train_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            q_valid_hat, _, _ = model.forward_series(x_valid, q_valid, settings.tau)
            valid_loss = float(
                torch.mean((q_valid_hat[:-settings.tau] - q_valid[settings.tau:]) ** 2).item()
            )
        if valid_loss < best_loss - 1e-8:
            best_loss = valid_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if verbose and (epoch <= 5 or epoch % 10 == 0):
            print(
                f"[idqs] seed={seed} epoch={epoch:3d} train_mse={train_loss:.6f} "
                f"val_mse={valid_loss:.6f} best={best_loss:.6f}",
                flush=True,
            )
        if stale >= settings.patience:
            break
    if best_state is None:  # defensive: should never happen
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "seed": seed,
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_loss),
        "epochs_run": int(epochs_run),
        "last_train_mse": float(train_loss),
    }
    return model, info


# ---------------------------------------------------------------------------
# QoS forecasts, residuals and the label-free PDM comparator
# ---------------------------------------------------------------------------

def qos_forecast_series(
    model: RTPQoS,
    encoded: dict[str, Any],
    scaler: dict[str, Any],
    tau: int,
) -> dict[str, np.ndarray]:
    """Return actual, issued forecast and target-aligned residual series.

    ``issued[k]`` is the raw-scale forecast for slot ``k + tau`` made at slot
    ``k``.  ``residual[t]`` is ``(actual[t] - issued[t - tau]) / qos_max_raw``
    for ``t >= tau`` and NaN before that; scaling uses the training maximum.
    """
    model.eval()
    with torch.no_grad():
        q_hat_norm, _, _ = model.forward_series(encoded["x"], encoded["q"], tau)
    qos_max_log = float(scaler["qos_max_log"])
    qos_max_raw = float(scaler["qos_max_raw"])
    actual = encoded["q_raw"].astype(np.float64)
    issued = np.expm1(q_hat_norm.numpy().astype(np.float64) * qos_max_log)
    residual = np.full(len(actual), np.nan, dtype=np.float64)
    if len(actual) > tau:
        residual[tau:] = (actual[tau:] - issued[:-tau]) / qos_max_raw
    return {"actual": actual, "issued": issued, "residual": residual}


def pairwise_discrepancy_scores(
    residual: np.ndarray,
    tau: int,
    pair_window: int,
) -> np.ndarray:
    """Label-free PDM comparator over the ``pair_window`` most recent pairs.

    The published PDM processes ``T`` recent actual-forecast QoS pairs in a
    pairwise layer.  Under benign-only calibration we use the monotone
    comparator ``max |residual|`` over those ``T`` pairs as the nonconformity
    score.  It is causal: ``score[t]`` uses residuals up to slot ``t`` only.
    """
    values = np.asarray(residual, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("residual must be a 1-D series")
    if tau < 1 or pair_window < 1:
        raise ValueError("tau and pair_window must be >= 1")
    scores = np.full(values.shape, np.nan, dtype=np.float64)
    for t in range(tau, len(values)):
        window = values[max(tau, t - pair_window + 1): t + 1]
        window = window[np.isfinite(window)]
        if window.size:
            scores[t] = float(np.max(np.abs(window)))
    return scores


def split_target_indices(config: ExperimentConfig, n_windows: int) -> np.ndarray:
    """Target slots aligned with EntropyCast's usable sequence targets."""
    seq_len = int(config.model.seq_len)
    horizon = int(config.model.horizon)
    last = n_windows - horizon
    if last < seq_len:
        raise IDQSDataError(
            f"Not enough IDQS windows ({n_windows}) for seq_len={seq_len}, horizon={horizon}"
        )
    return np.arange(seq_len, last + 1, dtype=np.int64)


def _forecast_metrics(actual: np.ndarray, pred: np.ndarray, persistence: np.ndarray) -> dict[str, float]:
    err = pred - actual
    pers_err = persistence - actual
    sse = float(np.sum(err ** 2))
    total = float(np.sum((actual - float(np.mean(actual))) ** 2))
    pers_sse = float(np.sum(pers_err ** 2))
    denom = np.abs(actual) + np.abs(pred) + 1e-9
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - sse / total) if total > 0 else float("nan"),
        "nsmape": float(100.0 * np.mean(2.0 * np.abs(err) / denom)),
        "persistence_mae": float(np.mean(np.abs(pers_err))),
        "persistence_rmse": float(np.sqrt(np.mean(pers_err ** 2))),
        "persistence_r2": float(1.0 - pers_sse / total) if total > 0 else float("nan"),
        "actual_mean": float(np.mean(actual)),
        "forecast_mean": float(np.mean(pred)),
    }


def _series_forecast_rows(
    series: dict[str, np.ndarray],
    table: pd.DataFrame,
    target_indices: np.ndarray,
    split: str,
    seed: int,
    tau: int,
) -> list[dict[str, Any]]:
    actual = series["actual"][target_indices]
    if tau > 0 and np.all(target_indices >= tau):
        forecast = series["issued"][target_indices - tau]
        persistence = series["actual"][target_indices - tau]
    else:
        raise IDQSDataError("Target indices must be >= tau for forecast evaluation")
    rows: list[dict[str, Any]] = []
    scopes: list[tuple[str, np.ndarray]] = [("all", np.ones(len(target_indices), dtype=bool))]
    if "is_attack" in table.columns:
        labels = table["is_attack"].to_numpy(dtype=bool)[target_indices]
        if labels.any() and (~labels).any():
            scopes.append(("attack", labels))
            scopes.append(("benign", ~labels))
    for scope, mask in scopes:
        metrics = _forecast_metrics(actual[mask], forecast[mask], persistence[mask])
        rows.append({
            "model": IDQS_MODEL_NAME,
            "seed": int(seed),
            "split": split,
            "scope": scope,
            "n_targets": int(mask.sum()),
            **metrics,
        })
    return rows


def _slug(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text))
    return "_".join(part for part in cleaned.split("_") if part)


def _bootstrap_columns(labels: np.ndarray, active: np.ndarray, detector_cfg: Any) -> dict[str, float]:
    if int(getattr(detector_cfg, "bootstrap_samples", 0)) <= 0:
        return {}
    result = bootstrap_window_metrics(
        labels,
        active,
        n_boot=int(detector_cfg.bootstrap_samples),
        block_size=int(detector_cfg.bootstrap_block_size),
        seed=int(detector_cfg.calibration_seed),
    )
    flat: dict[str, float] = {}
    for name in ("precision", "recall", "f1", "fpr"):
        if name in result:
            flat[f"{name}_ci_low"] = float(result[name]["ci_low"])
            flat[f"{name}_ci_high"] = float(result[name]["ci_high"])
    return flat


def _detection_row(
    variant: str,
    seed: int,
    labels: np.ndarray,
    attack_types: np.ndarray,
    alarm: np.ndarray,
    timestamps: Any,
    window_seconds: float,
    scores: np.ndarray,
    detector_cfg: Any,
    threshold: float,
) -> dict[str, Any]:
    hold = int(detector_cfg.alarm_hold_windows)
    metrics = evaluate_detection(
        labels,
        alarm,
        timestamps=timestamps,
        window_seconds=window_seconds,
        risk_score=scores,
        hold_windows=hold,
        episode_gap_windows=int(detector_cfg.episode_gap_windows),
        alarm_merge_gap_windows=int(detector_cfg.alarm_merge_gap_windows),
    )
    active = alarm_active_mask(alarm, hold) if hold >= 1 else alarm
    metrics.update(_bootstrap_columns(labels, active, detector_cfg))
    for attack_type in sorted({str(t) for t in attack_types if str(t) != "benign"}):
        mask = attack_types == attack_type
        if mask.any():
            metrics[f"window_recall_type_{_slug(attack_type)}"] = float(active[mask].mean())
    row: dict[str, Any] = {
        "model": IDQS_MODEL_NAME,
        "seed": int(seed),
        "variant": variant,
        "variant_label": IDQS_VARIANT_LABELS.get(variant, variant),
        "threshold": float(threshold),
    }
    row.update({k: v for k, v in metrics.items() if not isinstance(v, (list, dict))})
    return row


def _evaluate_seed(
    config: ExperimentConfig,
    tables: dict[str, pd.DataFrame],
    series_by_split: dict[str, dict[str, np.ndarray]],
    settings: IDQSSettings,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Apply identical EntropyCast decision rules to IDQS scores."""
    detector_cfg = config.detector
    window_s = float(pd.Timedelta(config.dataset.window).total_seconds())

    cal_scores_full = pairwise_discrepancy_scores(
        series_by_split["calibration"]["residual"], settings.tau, settings.pair_window
    )
    test_scores_full = pairwise_discrepancy_scores(
        series_by_split["test"]["residual"], settings.tau, settings.pair_window
    )
    cal_idx = split_target_indices(config, len(tables["calibration"]))
    test_idx = split_target_indices(config, len(tables["test"]))
    cal_scores = cal_scores_full[cal_idx]
    test_scores = test_scores_full[test_idx]
    if not (np.isfinite(cal_scores).all() and np.isfinite(test_scores).all()):
        raise IDQSDataError("Non-finite IDQS scores in calibration or test targets")

    test_table = tables["test"]
    test_labels = test_table["is_attack"].to_numpy(dtype=bool)[test_idx]
    test_types = test_table["attack_type"].to_numpy(dtype=object)[test_idx]
    test_timestamps = pd.to_datetime(test_table.index[test_idx])

    rows: list[dict[str, Any]] = []

    # 1) Same singly-thresholded block-conformal rule as EntropyCast.
    conformal_rng = np.random.default_rng(int(detector_cfg.calibration_seed) + int(seed))
    conformal_threshold = block_conformal_threshold(
        cal_scores,
        alpha=float(detector_cfg.conformal_alpha),
        block_size=int(detector_cfg.calibration_block_size),
        rng=conformal_rng,
    )
    conformal_alarm = test_scores > conformal_threshold
    rows.append(_detection_row(
        "conformal_threshold", seed, test_labels, test_types, conformal_alarm,
        test_timestamps, window_s, test_scores, detector_cfg, conformal_threshold,
    ))

    # 2/3) Same fixed-baseline and gated-adaptive two-sided CUSUMs.
    cusum_cal = calibrate_cusum(
        cal_scores,
        window_seconds=window_s,
        kappa=float(detector_cfg.cusum_kappa),
        target_false_alarms_per_hour=detector_cfg.target_false_alarms_per_hour,
        calibration_sim_length=int(detector_cfg.calibration_sim_length),
        calibration_sim_streams=int(detector_cfg.calibration_sim_streams),
        block_size=int(detector_cfg.calibration_block_size),
        seed=int(detector_cfg.calibration_seed) + int(seed),
        threshold_override=detector_cfg.cusum_threshold_override,
    )
    for variant, adaptive in (("cusum_fixed", False), ("cusum_gated_adaptive", True)):
        detector = CUSUMDetector(
            cusum_cal,
            channels=["idqs"],
            adaptive=adaptive,
            adaptive_gamma=float(detector_cfg.adaptive_gamma),
            adaptive_gate_hold_windows=int(detector_cfg.adaptive_gate_hold_windows),
            adaptive_state_fraction=float(detector_cfg.adaptive_state_fraction),
            adaptive_min_scale_fraction=float(detector_cfg.adaptive_min_scale_fraction),
            attribution_windows=int(detector_cfg.attribution_windows),
        )
        result = detector.run(test_scores, test_scores[:, None])
        rows.append(_detection_row(
            variant, seed, test_labels, test_types, result.alarm,
            test_timestamps, window_s, test_scores, detector_cfg, result.threshold,
        ))

    forecast_rows: list[dict[str, Any]] = []
    for split_name in ("validation", "calibration", "test"):
        idx = split_target_indices(config, len(tables[split_name]))
        forecast_rows.extend(_series_forecast_rows(
            series_by_split[split_name], tables[split_name], idx, split_name, seed, settings.tau
        ))

    arrays = {
        "calibration_index": cal_idx,
        "test_index": test_idx,
        "calibration_scores": cal_scores,
        "test_scores": test_scores,
        "test_labels": test_labels,
        "calibration_residual": series_by_split["calibration"]["residual"],
        "test_residual": series_by_split["test"]["residual"],
    }
    return rows, forecast_rows, arrays


# ---------------------------------------------------------------------------
# Artifact serialisation and experiment driver
# ---------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _aggregate_rows(rows: list[dict[str, Any]], keys: list[str], metrics: list[str]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    out: dict[str, Any] = {}
    for key_values, part in frame.groupby(keys, sort=False, dropna=False):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        label = "|".join(str(v) for v in key_values)
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for metric in metrics:
            if metric not in part.columns:
                continue
            values = pd.to_numeric(part[metric], errors="coerce").dropna()
            if values.empty:
                continue
            means[metric] = float(values.mean())
            stds[metric] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        out[label] = {"n": int(len(part)), "mean": means, "std": stds}
    return out


def _entropycast_reference(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "detection_metrics.csv"
    if not path.exists():
        return None
    det = pd.read_csv(path)
    metric_names = [
        "precision", "recall", "f1", "fpr", "false_alarms_per_hour",
        "delay_seconds_mean", "episode_recall", "score_pr_auc", "score_roc_auc",
    ]
    out: dict[str, Any] = {}
    for variant in ("conformal_threshold", "cusum_fixed", "cusum_gated_adaptive"):
        part = det[det["variant"] == variant]
        if part.empty:
            continue
        available = [m for m in metric_names if m in part.columns]
        means = part.groupby("model")[available].mean()
        best_model = str(means["f1"].idxmax())
        out[variant] = {
            "best_model_by_f1": best_model,
            "metrics": {k: float(v) for k, v in means.loc[best_model].items()},
        }
    return out


def run_idqs_comparison(
    config: ExperimentConfig,
    data_roots: Sequence[str | os.PathLike[str]],
    output_dir: str | os.PathLike[str],
    seeds: Sequence[int] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    cache_name: str | None = None,
    settings: IDQSSettings | None = None,
    epochs: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train/evaluate the IDQS baseline and write comparison artifacts."""
    settings = settings or IDQSSettings()
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        settings = IDQSSettings(**{**asdict(settings), "epochs": int(epochs),
                                     "patience": min(settings.patience, int(epochs))})
    seed_list = [int(s) for s in (seeds if seeds is not None else config.model.seeds)]
    if not seed_list:
        raise ValueError("At least one seed is required")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    resolver = DataFileResolver(data_roots)
    tables = build_idqs_tables(
        config, resolver, cache_dir=cache_dir, cache_name=cache_name, verbose=verbose
    )
    scaler = fit_idqs_scaler(tables["train"])
    encoded = _encoded_splits(tables, scaler)

    detection_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    arrays_dir = out_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    for seed in seed_list:
        fit_started = time.time()
        model, train_info = train_rtpqos(encoded, settings, seed=seed, verbose=verbose)
        fit_seconds = time.time() - fit_started
        series_by_split = {
            split: qos_forecast_series(model, encoded[split], scaler, settings.tau)
            for split in ("validation", "calibration", "test")
        }
        det_rows, fc_rows, arrays = _evaluate_seed(config, tables, series_by_split, settings, seed)
        detection_rows.extend(det_rows)
        forecast_rows.extend(fc_rows)
        run_rows.append({
            "model": IDQS_MODEL_NAME,
            "seed": int(seed),
            "fit_seconds": float(fit_seconds),
            **train_info,
            "n_train": int(len(tables["train"])),
            "n_validation": int(len(tables["validation"])),
            "n_calibration": int(len(tables["calibration"])),
            "n_test": int(len(tables["test"])),
        })
        np.savez_compressed(arrays_dir / f"idqs_seed{seed}.npz", **arrays)
        if verbose:
            print(f"[idqs] seed={seed} done in {fit_seconds:.1f}s", flush=True)

    det_frame = pd.DataFrame(detection_rows)
    fc_frame = pd.DataFrame(forecast_rows)
    run_frame = pd.DataFrame(run_rows)
    det_frame.to_csv(out_dir / "idqs_detection_metrics.csv", index=False)
    fc_frame.to_csv(out_dir / "idqs_forecast_metrics.csv", index=False)
    run_frame.to_csv(out_dir / "idqs_runs.csv", index=False)

    detection_metrics = [
        "precision", "recall", "f1", "fpr", "accuracy", "mcc", "episode_recall",
        "delay_seconds_mean", "false_alarms_per_hour", "alarm_triggers",
        "score_pr_auc", "score_roc_auc", "threshold",
    ]
    forecast_metrics = [
        "mae", "rmse", "r2", "nsmape", "persistence_mae", "persistence_rmse",
        "persistence_r2", "actual_mean", "forecast_mean",
    ]
    detection_aggregate = _aggregate_rows(detection_rows, ["variant"], detection_metrics)
    forecast_aggregate = _aggregate_rows(
        forecast_rows, ["split", "scope"], forecast_metrics
    )

    calibration_table = tables["calibration"]
    test_table = tables["test"]
    summary = {
        "method": "IDQS",
        "model": IDQS_MODEL_NAME,
        "reference": IDQS_REFERENCE,
        "citation": (
            "M. Nakip, A Predictive Neural Network Architecture for Early Detection of "
            "Low-Rate Cyberattacks, Knowledge-Based Systems 343 (2026) 115995, "
            "Elsevier. https://doi.org/10.1016/j.knosys.2026.115995"
        ),
        "protocol": {
            "dataset": config.dataset.name,
            "window": config.dataset.window,
            "split_roles": {
                "train": "fit scaler and RTP-QoS parameters (benign only)",
                "validation": "early stopping only (benign only)",
                "calibration": "score threshold / CUSUM baseline calibration (benign only)",
                "test": "single labelled evaluation",
            },
            "feature_table": "apportioned_10s_slots",
            "evaluation_target_alignment": (
                "target slots seq_len..N-horizon match EntropyCast usable target indices"
            ),
            "test_targets": int(len(split_target_indices(config, len(test_table)))),
            "calibration_targets": int(len(split_target_indices(config, len(calibration_table)))),
            "test_attack_windows": int(
                test_table["is_attack"].to_numpy(dtype=bool)[
                    split_target_indices(config, len(test_table))
                ].sum()
            ),
        },
        "adaptation_notes": [
            "Published PDM is a supervised attack/no-attack classifier; under EntropyCast's "
            "benign-only training/calibration protocol it is replaced by a label-free pairwise "
            "discrepancy comparator.",
            "Comparator score at slot t is max |actual - forecast| / train_max_qos over the "
            "T most recent actual-forecast QoS pairs, with T = tau = 5 slots (50 s lead).",
            "Whole-flow packets/bytes are apportioned uniformly over each flow's recorded "
            "duration across overlapping 10 s slots; flows/s counts flow starts.",
            "Features and QoS are log1p-transformed and max-scaled with training statistics "
            "only; level/trend/output weights use softmax simplex parameterisation.",
            "Detection thresholds use the identical block-conformal and CUSUM calibration "
            "rules, detector settings and metrics as the EntropyCast experiments.",
        ],
        "hyperparameters": asdict(settings),
        "seeds": seed_list,
        "scaler": scaler,
        "split_windows": {name: int(len(frame)) for name, frame in tables.items()},
        "cross_split_throughput_medians": {
            name: float(frame[IDQS_QOS].median()) for name, frame in tables.items()
        },
        "forecast_aggregate": forecast_aggregate,
        "detection_aggregate": detection_aggregate,
        "entropycast_reference": _entropycast_reference(out_dir),
        "runtime": {
            "fit_seconds_total": float(run_frame["fit_seconds"].sum()),
            "elapsed_seconds": float(time.time() - started),
        },
    }
    (out_dir / "idqs_comparison.json").write_text(
        json.dumps(_jsonable(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
