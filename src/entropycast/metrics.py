"""Forecasting, detection, episode, and bootstrap evaluation metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .calibration import moving_block_indices
from .detection import alarm_active_mask


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R2, and std-normalised MAE over finite entries."""
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same number of elements")
    mask = np.isfinite(true) & np.isfinite(pred)
    if not mask.any():
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "nmae": float("nan")}
    t = true[mask]
    p = pred[mask]
    err = p - t
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(t))
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((t - t.mean()) ** 2)) if np.sum((t - t.mean()) ** 2) > 1e-15 else float("nan")
    nmae = float(mae / math.sqrt(var)) if var > 1e-15 else float("nan")
    return {"n": int(mask.sum()), "mae": mae, "rmse": rmse, "r2": r2, "nmae": nmae}


def binary_episodes(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Return inclusive [start, end] runs of True values, merging small gaps."""
    values = np.asarray(mask, dtype=bool).reshape(-1)
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    idx = np.flatnonzero(values)
    if idx.size == 0:
        return []
    episodes: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if cur - prev - 1 <= max_gap:
            prev = cur
            continue
        episodes.append((start, prev))
        start = prev = cur
    episodes.append((start, prev))
    return episodes


def _timestamps_to_seconds(timestamps: Any, n: int, window_seconds: float) -> tuple[float, str | None, str | None]:
    if timestamps is None or len(timestamps) != n:
        return float(n) * window_seconds, None, None
    try:
        ts = pd.to_datetime(pd.Series(timestamps), errors="raise")
    except Exception:
        return float(n) * window_seconds, None, None
    if ts.isna().any():
        return float(n) * window_seconds, None, None
    if n == 1:
        duration = float(window_seconds)
    else:
        duration = float((ts.iloc[-1] - ts.iloc[0]).total_seconds()) + float(window_seconds)
    return duration, ts.iloc[0].isoformat(), ts.iloc[-1].isoformat()


def confusion_metrics(labels: np.ndarray, active: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(active, dtype=bool)
    if y.shape != p.shape:
        raise ValueError("labels and active alarm mask must have the same length")
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    tn = int(np.sum(~y & ~p))
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0 if (tp + fp + fn) > 0 else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fnr = fn / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "fpr": fpr, "fnr": fnr, "specificity": specificity,
        "accuracy": accuracy, "mcc": mcc,
        "balanced_accuracy": 0.5 * (recall + specificity) if np.isfinite(recall) and np.isfinite(specificity) else float("nan"),
    }


def evaluate_detection(
    labels: np.ndarray,
    alarm: np.ndarray,
    timestamps: Any = None,
    window_seconds: float = 10.0,
    risk_score: np.ndarray | None = None,
    hold_windows: int = 5,
    episode_gap_windows: int = 2,
    alarm_merge_gap_windows: int = 5,
) -> dict[str, Any]:
    """Evaluate sequential alarms against labelled attack windows.

    Window-level precision/recall/F1/FPR are computed on the operational alarm
    state (each trigger holds for ``hold_windows`` windows).  Episode recall,
    detection delay and false alarms per hour are computed from alarm triggers
    so that a 20-minute attack is not dominated by thousands of benign windows.
    """
    y = np.asarray(labels, dtype=bool).reshape(-1)
    a = np.asarray(alarm, dtype=bool).reshape(-1)
    if y.size == 0 or y.shape != a.shape:
        raise ValueError("labels and alarm must be non-empty and have the same shape")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    n = len(y)
    duration_seconds, first_ts, last_ts = _timestamps_to_seconds(timestamps, n, window_seconds)
    duration_hours = duration_seconds / 3600.0
    active = alarm_active_mask(a, hold_windows) if hold_windows >= 1 else a.copy()

    out = confusion_metrics(y, active)
    out["n_windows"] = int(n)
    out["attack_windows"] = int(y.sum())
    out["attack_prevalence"] = float(y.mean())
    out["alarm_triggers"] = int(a.sum())
    out["true_alarm_triggers"] = int(np.sum(a & y))
    out["false_alarm_triggers"] = int(np.sum(a & ~y))
    out["duration_seconds"] = duration_seconds
    out["duration_hours"] = duration_hours
    out["first_timestamp"] = first_ts
    out["last_timestamp"] = last_ts

    true_episodes = binary_episodes(y, max_gap=episode_gap_windows)
    delays: list[int] = []
    detected = 0
    for start, end in true_episodes:
        inner = a[start:end + 1]
        if inner.any():
            detected += 1
            delays.append(int(np.argmax(inner)))
    out["attack_episodes"] = int(len(true_episodes))
    out["detected_attack_episodes"] = int(detected)
    out["episode_recall"] = detected / len(true_episodes) if true_episodes else float("nan")
    out["delay_windows_mean"] = float(np.mean(delays)) if delays else float("nan")
    out["delay_windows_median"] = float(np.median(delays)) if delays else float("nan")
    out["delay_windows_max"] = float(np.max(delays)) if delays else float("nan")
    out["delay_seconds_mean"] = float(np.mean(delays) * window_seconds) if delays else float("nan")
    out["delay_seconds_median"] = float(np.median(delays) * window_seconds) if delays else float("nan")
    out["delays_windows"] = delays

    false_triggers = a & ~y
    false_episodes = binary_episodes(false_triggers, max_gap=alarm_merge_gap_windows)
    out["false_alarm_episodes"] = int(len(false_episodes))
    out["false_alarms_per_hour"] = float(len(false_episodes) / duration_hours) if duration_hours > 0 else float("nan")
    out["false_alarm_windows_per_hour"] = float(out["fp"] / duration_hours) if duration_hours > 0 else float("nan")
    out["false_alarm_episode_starts"] = [int(s) for s, _ in false_episodes]

    if risk_score is not None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        score = np.asarray(risk_score, dtype=np.float64).reshape(-1)
        if score.shape != y.shape or not np.isfinite(score).all():
            raise ValueError("risk_score must be finite and match labels length")
        if y.any() and (~y).any():
            out["score_pr_auc"] = float(average_precision_score(y, score))
            out["score_roc_auc"] = float(roc_auc_score(y, score))
        else:
            out["score_pr_auc"] = float("nan")
            out["score_roc_auc"] = float("nan")
    return out


def bootstrap_window_metrics(
    labels: np.ndarray,
    active: np.ndarray,
    n_boot: int = 200,
    block_size: int = 10,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Moving-block bootstrap percentile intervals for window-level metrics."""
    y = np.asarray(labels, dtype=bool).reshape(-1)
    p = np.asarray(active, dtype=bool).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("labels and active must be non-empty and have the same shape")
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [], "fpr": []}
    for _ in range(n_boot):
        idx = moving_block_indices(len(y), len(y), block_size, rng)
        m = confusion_metrics(y[idx], p[idx])
        for key in values:
            val = m[key]
            if np.isfinite(val):
                values[key].append(float(val))
    out: dict[str, dict[str, float]] = {}
    for key, vals in values.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "estimate": float(confusion_metrics(y, p)[key]),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "boot_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        }
    return out
