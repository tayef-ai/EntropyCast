"""Flow loading, regular time-window entropy construction, and sequence samples."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import DatasetConfig, SegmentConfig

CHANNEL_DESCRIPTIONS = {
    "src_ip": "Shannon entropy of source IP addresses (bits)",
    "dst_ip": "Shannon entropy of destination IP addresses (bits)",
    "src_port": "Shannon entropy of source ports (bits)",
    "dst_port": "Shannon entropy of destination ports (bits)",
    "src_dst_pair": "Shannon entropy of (source IP, destination IP) pairs (bits)",
}
PAIR_CHANNEL = "src_dst_pair"
BENIGN_LABELS = {"", "benign", "normal", "background", "0", "false", "nan", "none"}


class DataError(ValueError):
    """Raised when flow data or window construction is invalid."""


# Canonical name -> accepted normalized header names.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": (
        "timestamp", "flow_timestamp", "date_first_seen", "datetime", "date_time", "start_time",
        "ts", "first_seen", "flow_start",
    ),
    "src_ip": (
        "src_ip", "source_ip", "src_ip_addr", "source_ip_address", "srcip",
        "sourceip", "src_addr", "source_address",
    ),
    "dst_ip": (
        "dst_ip", "destination_ip", "dst_ip_addr", "destination_ip_address",
        "dstip", "destinationip", "dst_addr", "destination_address",
    ),
    "src_port": ("src_port", "source_port", "srcport", "sport"),
    "dst_port": ("dst_port", "destination_port", "dstport", "dport"),
    "label": ("label", "class", "attack_type", "attack", "category", "target"),
}


def normalize_name(name: object) -> str:
    """Normalize a CSV header to a lowercase underscore name."""
    text = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(name))
    return "_".join(part for part in text.split("_") if part)


class DataFileResolver:
    """Resolve configured dataset file names against one or more roots.

    Kaggle mounts datasets under deeply nested directories whose exact path can
    differ from the dataset slug. Configurations therefore use file names, and
    this resolver searches the supplied roots once, caching the index.
    """

    def __init__(self, roots: Sequence[str | os.PathLike[str]]) -> None:
        self.roots = [Path(r).expanduser().resolve() for r in roots if r is not None]
        self._index: dict[str, Path] | None = None

    def _build_index(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for root in self.roots:
            if not root.exists():
                continue
            for dirpath, _dirnames, filenames in os.walk(root):
                for filename in filenames:
                    candidate = Path(dirpath) / filename
                    index.setdefault(filename, candidate)
        return index

    def resolve(self, name: str) -> Path:
        candidate = Path(name)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        for root in self.roots:
            direct = root / name
            if direct.exists():
                return direct
        if self._index is None:
            self._index = self._build_index()
        filename = candidate.name
        if filename in self._index:
            return self._index[filename]
        raise DataError(
            f"Could not find dataset file '{name}' under roots {[str(r) for r in self.roots]}. "
            "Pass --data-root or set the correct dataset mount."
        )


def _resolve_columns(header: Sequence[object], column_map: dict[str, str] | None = None) -> dict[str, str]:
    by_norm: dict[str, str] = {}
    for actual in header:
        by_norm.setdefault(normalize_name(actual), str(actual))
    resolved: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if column_map and canonical in column_map:
            actual = column_map[canonical]
            if actual not in header:
                raise DataError(f"Configured column '{actual}' for '{canonical}' is absent from header")
            resolved[canonical] = actual
            continue
        for alias in aliases:
            if alias in by_norm:
                resolved[canonical] = by_norm[alias]
                break
    missing = [key for key in ("timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "label") if key not in resolved]
    if missing:
        raise DataError(
            f"Flow file is missing required columns for {missing}. "
            f"Normalized header sample: {sorted(by_norm)[:30]}"
        )
    return resolved


def _to_naive_utc(timestamps: pd.Series) -> pd.Series:
    ts = pd.to_datetime(timestamps, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def load_flows(
    path: str | os.PathLike[str],
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    column_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load and normalize only the flow fields needed for entropy windows.

    ``end`` is exclusive.  Labels are preserved for evaluation only; no model
    fitting function in this package consumes the label columns.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"Flow file does not exist: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = _resolve_columns(header, column_map=column_map)
    actual = list(dict.fromkeys(cols.values()))
    raw = pd.read_csv(path, usecols=actual, low_memory=False)
    raw = raw.rename(columns={actual_name: canonical for canonical, actual_name in cols.items()})

    raw["timestamp"] = _to_naive_utc(raw["timestamp"])
    raw = raw.dropna(subset=["timestamp"]).copy()

    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is not None:
            start_ts = start_ts.tz_convert("UTC").tz_localize(None)
        raw = raw[raw["timestamp"] >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end)
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert("UTC").tz_localize(None)
        raw = raw[raw["timestamp"] < end_ts]

    if raw.empty:
        raise DataError(f"No flows remain in {path.name} for the requested time range [{start}, {end})")

    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = raw["timestamp"]
    out["src_ip"] = raw["src_ip"].astype("string").str.strip()
    out["dst_ip"] = raw["dst_ip"].astype("string").str.strip()
    out["src_port"] = pd.to_numeric(raw["src_port"], errors="coerce")
    out["dst_port"] = pd.to_numeric(raw["dst_port"], errors="coerce")

    label_text = raw["label"].astype("string").str.strip()
    is_attack = ~label_text.fillna("").str.lower().isin(BENIGN_LABELS)
    out["is_attack"] = is_attack.fillna(False).astype(bool)
    out["attack_type"] = np.where(out["is_attack"], label_text.fillna("attack"), "benign")
    out["attack_type"] = out["attack_type"].astype(str)

    # Empty/NA IP strings are not valid symbols.  Port NaNs are ignored by
    # value_counts in the entropy computation.
    out.loc[out["src_ip"].fillna("") == "", "src_ip"] = pd.NA
    out.loc[out["dst_ip"].fillna("") == "", "dst_ip"] = pd.NA
    return out.reset_index(drop=True)


def shannon_entropy(values: pd.Series) -> float:
    """Shannon entropy in bits for a categorical series; NaN when empty."""
    clean = values.dropna()
    n = len(clean)
    if n == 0:
        return float("nan")
    counts = clean.value_counts(normalize=False).to_numpy(dtype=np.float64)
    probs = counts / n
    probs = probs[probs > 0]
    return float(-(probs * np.log2(probs)).sum())


def _channel_values(flows: pd.DataFrame, channel: str) -> pd.Series:
    if channel == PAIR_CHANNEL:
        pair = flows["src_ip"].astype("string") + "->" + flows["dst_ip"].astype("string")
        pair = pair.where(flows["src_ip"].notna() & flows["dst_ip"].notna())
        return pair
    return flows[channel]


def compute_window_table(
    flows: pd.DataFrame,
    window: str,
    channels: Sequence[str],
    grid_start: str | pd.Timestamp | None = None,
    grid_end: str | pd.Timestamp | None = None,
    max_forward_fill: int = 6,
) -> pd.DataFrame:
    """Aggregate flows into a complete, regular grid of entropy windows.

    ``grid_end`` is exclusive.  Empty windows are retained: their entropy is
    undefined and is forward-filled only from the past, for at most
    ``max_forward_fill`` windows.  Leading empty windows remain NaN so that a
    sequence builder can reject them rather than inventing information.
    """
    if flows.empty:
        raise DataError("Cannot compute entropy windows from an empty flow table")
    if set(channels) - set(CHANNEL_DESCRIPTIONS):
        raise DataError(f"Unsupported entropy channels: {sorted(set(channels) - set(CHANNEL_DESCRIPTIONS))}")

    window_td = pd.Timedelta(window)
    if window_td <= pd.Timedelta(0):
        raise DataError("window must be a positive duration")

    work = flows.copy()
    min_ts = work["timestamp"].min()
    max_ts = work["timestamp"].max()

    if grid_start is None:
        start = min_ts.floor(window_td)
    else:
        start = pd.Timestamp(grid_start)
    if grid_end is None:
        end_exclusive = max_ts.floor(window_td) + window_td
    else:
        end_exclusive = pd.Timestamp(grid_end)
        # If the requested end is not aligned, round up so the final partial
        # window is represented.
        floored = end_exclusive.floor(window_td)
        if end_exclusive > floored:
            end_exclusive = floored + window_td

    if end_exclusive <= start:
        raise DataError(f"Empty window grid: start={start}, end_exclusive={end_exclusive}")
    grid = pd.date_range(start=start, end=end_exclusive - window_td, freq=window_td, inclusive="both")
    if len(grid) == 0:
        raise DataError("Window grid has zero rows")

    work["_window"] = work["timestamp"].dt.floor(window_td)
    rows: list[dict[str, object]] = []
    for window_start, group in work.groupby("_window", sort=True):
        row: dict[str, object] = {
            "timestamp": window_start,
            "flow_count": int(len(group)),
            "is_attack": bool(group["is_attack"].any()),
            "attack_fraction": float(group["is_attack"].mean()),
        }
        attack_rows = group[group["is_attack"]]
        if len(attack_rows):
            row["attack_type"] = str(attack_rows["attack_type"].value_counts().idxmax())
            row["n_attack_flows"] = int(len(attack_rows))
        else:
            row["attack_type"] = "benign"
            row["n_attack_flows"] = 0
        for channel in channels:
            row[channel] = shannon_entropy(_channel_values(group, channel))
        rows.append(row)

    observed = pd.DataFrame(rows).set_index("timestamp")
    out = pd.DataFrame(index=grid)
    out.index.name = "timestamp"
    out["flow_count"] = observed["flow_count"].reindex(grid, fill_value=0).astype(int)
    out["is_attack"] = observed["is_attack"].reindex(grid, fill_value=False).astype(bool)
    out["attack_type"] = observed["attack_type"].reindex(grid, fill_value="benign").astype(str)
    out["attack_fraction"] = observed["attack_fraction"].reindex(grid, fill_value=0.0).astype(float)
    out["n_attack_flows"] = observed["n_attack_flows"].reindex(grid, fill_value=0).astype(int)

    was_observed = out["flow_count"] > 0
    out["observed"] = was_observed
    imputed = pd.Series(False, index=grid)
    for channel in channels:
        values = observed[channel].reindex(grid)
        if max_forward_fill > 0:
            filled = values.ffill(limit=max_forward_fill)
        else:
            filled = values
        imputed |= (~was_observed) & filled.notna()
        out[channel] = filled.astype(float)
    out["imputed"] = imputed.astype(bool)

    # A window with no flows cannot be an attack window; leading all-empty
    # windows remain NaN in the entropy columns and are excluded downstream.
    return out.reset_index()


def build_segment_windows(
    segment: SegmentConfig,
    dataset: DatasetConfig,
    resolver: DataFileResolver,
) -> pd.DataFrame:
    """Build one contiguous, regular window table from a configured segment."""
    frames: list[pd.DataFrame] = []
    declared_starts: list[pd.Timestamp] = []
    declared_ends: list[pd.Timestamp] = []
    for source in segment.sources:
        resolved = resolver.resolve(source.path)
        frame = load_flows(resolved, start=source.start, end=source.end)
        frames.append(frame)
        if source.start is not None:
            declared_starts.append(pd.Timestamp(source.start))
        if source.end is not None:
            declared_ends.append(pd.Timestamp(source.end))
    flows = pd.concat(frames, ignore_index=True)

    window_td = pd.Timedelta(dataset.window)
    if declared_starts:
        grid_start = min(declared_starts).floor(window_td)
    else:
        grid_start = flows["timestamp"].min().floor(window_td)
    if declared_ends:
        grid_end = max(declared_ends).ceil(window_td)
    else:
        grid_end = flows["timestamp"].max().floor(window_td) + window_td

    table = compute_window_table(
        flows,
        window=dataset.window,
        channels=dataset.channels,
        grid_start=grid_start,
        grid_end=grid_end,
        max_forward_fill=dataset.max_forward_fill,
    )
    table["segment_window"] = dataset.window
    return table


@dataclass
class SequenceSet:
    """Supervised windows built from a contiguous entropy segment.

    ``X[i]`` contains windows ``[i, i+L)`` relative to the valid series;
    ``Y[i]`` contains the next ``H`` windows.  ``target_index`` points to the
    first forecast target in the segment's window table.  Labels are stored for
    evaluation only and are never passed to model fitting.
    """

    X: np.ndarray
    Y: np.ndarray
    target_index: np.ndarray
    labels: np.ndarray
    attack_types: np.ndarray
    timestamps: np.ndarray
    seq_len: int
    horizon: int

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __post_init__(self) -> None:
        n = len(self.X)
        if self.Y.shape[0] != n or self.target_index.shape[0] != n:
            raise DataError("Sequence arrays have inconsistent sample counts")
        if self.labels.shape != (n, self.horizon):
            raise DataError("labels must have shape (N, horizon)")
        if self.attack_types.shape != (n, self.horizon):
            raise DataError("attack_types must have shape (N, horizon)")


def make_sequences(
    features: np.ndarray,
    window_table: pd.DataFrame,
    seq_len: int,
    horizon: int,
) -> SequenceSet:
    """Convert a window-level feature matrix into sliding forecast samples.

    Samples with any non-finite input or target are dropped.  Forward filling in
    :func:`compute_window_table` means the first sequences after a leading data
    gap are normally the only ones affected.  No future value is used to fill an
    earlier window.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise DataError("features must be a 2-D array of shape (windows, channels)")
    if len(features) != len(window_table):
        raise DataError("features and window_table must have the same number of rows")
    if seq_len < 1 or horizon < 1:
        raise DataError("seq_len and horizon must be positive")

    n_windows = len(features)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    target_indices: list[int] = []
    for target in range(seq_len, n_windows - horizon + 1):
        x = features[target - seq_len:target]
        y = features[target:target + horizon]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            continue
        xs.append(x)
        ys.append(y)
        target_indices.append(target)

    if not xs:
        raise DataError(
            "No valid sequences could be built. Check the window size, sequence length, "
            "horizon, and leading empty windows."
        )

    target_index = np.asarray(target_indices, dtype=np.int64)
    labels = window_table["is_attack"].to_numpy(dtype=bool)[target_index[:, None] + np.arange(horizon)[None, :]]
    attack_values = window_table["attack_type"].to_numpy(dtype=object)
    attack_types = attack_values[target_index[:, None] + np.arange(horizon)[None, :]]
    timestamps = window_table.index.to_numpy()[target_index] if isinstance(window_table.index, pd.DatetimeIndex) else np.asarray([], dtype=object)
    if timestamps.size == 0:
        timestamp_col = window_table["timestamp"].to_numpy()
        timestamps = timestamp_col[target_index]
    return SequenceSet(
        X=np.asarray(xs, dtype=np.float64),
        Y=np.asarray(ys, dtype=np.float64),
        target_index=target_index,
        labels=np.asarray(labels, dtype=bool),
        attack_types=np.asarray(attack_types, dtype=object),
        timestamps=np.asarray(timestamps),
        seq_len=seq_len,
        horizon=horizon,
    )


def pool_sequences(sets: Iterable[SequenceSet]) -> SequenceSet:
    """Concatenate sequence sets that share seq_len and horizon."""
    sets = list(sets)
    if not sets:
        raise DataError("Cannot pool an empty list of sequence sets")
    first = sets[0]
    for s in sets[1:]:
        if s.seq_len != first.seq_len or s.horizon != first.horizon:
            raise DataError("All sequence sets must share seq_len and horizon to be pooled")
    return SequenceSet(
        X=np.concatenate([s.X for s in sets], axis=0),
        Y=np.concatenate([s.Y for s in sets], axis=0),
        target_index=np.concatenate([s.target_index for s in sets], axis=0),
        labels=np.concatenate([s.labels for s in sets], axis=0),
        attack_types=np.concatenate([s.attack_types for s in sets], axis=0),
        timestamps=np.concatenate([s.timestamps for s in sets], axis=0),
        seq_len=first.seq_len,
        horizon=first.horizon,
    )


def subset_sequence_channels(seq: SequenceSet, indices: Sequence[int]) -> SequenceSet:
    indices = list(indices)
    if not indices or any(i < 0 or i >= seq.X.shape[2] for i in indices):
        raise DataError("Invalid channel subset indices")
    return SequenceSet(
        X=np.ascontiguousarray(seq.X[:, :, indices]),
        Y=np.ascontiguousarray(seq.Y[:, :, indices]),
        target_index=seq.target_index.copy(),
        labels=seq.labels.copy(),
        attack_types=seq.attack_types.copy(),
        timestamps=seq.timestamps.copy(),
        seq_len=seq.seq_len,
        horizon=seq.horizon,
    )


def subset_sequence_rows(seq: SequenceSet, mask: np.ndarray) -> SequenceSet:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(seq),):
        raise DataError("Row mask has the wrong shape")
    if not mask.any():
        raise DataError("Row mask selects no sequences")
    return SequenceSet(
        X=np.ascontiguousarray(seq.X[mask]),
        Y=np.ascontiguousarray(seq.Y[mask]),
        target_index=seq.target_index[mask],
        labels=seq.labels[mask],
        attack_types=seq.attack_types[mask],
        timestamps=seq.timestamps[mask],
        seq_len=seq.seq_len,
        horizon=seq.horizon,
    )


@dataclass
class ChannelScaler:
    mean_: np.ndarray
    scale_: np.ndarray
    channels: list[str]

    @classmethod
    def fit(cls, arrays: Iterable[np.ndarray], channels: Sequence[str]) -> "ChannelScaler":
        stacked = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1, len(channels)) for a in arrays], axis=0)
        finite = np.isfinite(stacked)
        if not finite.any(axis=0).all():
            raise DataError("A channel has no finite values in the training windows")
        mean = np.array([stacked[finite[:, j], j].mean() for j in range(stacked.shape[1])], dtype=np.float64)
        scale = np.array([stacked[finite[:, j], j].std(ddof=0) for j in range(stacked.shape[1])], dtype=np.float64)
        scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
        return cls(mean_=mean, scale_=scale, channels=list(channels))

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return (np.asarray(arr, dtype=np.float64) - self.mean_) / self.scale_

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float64) * self.scale_ + self.mean_
