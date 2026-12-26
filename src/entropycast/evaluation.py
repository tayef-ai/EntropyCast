"""End-to-end, leak-free experiment pipeline for EntropyCast.

Chronology and separation of duties:

* training split: fit scaler and model parameters;
* validation split: early stopping / learning-rate schedule only;
* calibration split: channel residual scales, conformal threshold, and CUSUM
  baseline/threshold;
* test split: touched once for reporting labelled forecasting and detection
  metrics.  Test labels are never passed into any fitting or calibration step.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from .calibration import (
    ResidualCalibrator,
    block_conformal_threshold,
)
from .config import ConfigError, ExperimentConfig, SourceConfig
from .data import (
    ChannelScaler,
    DataFileResolver,
    SequenceSet,
    build_segment_windows,
    make_sequences,
    pool_sequences,
)
from .detection import (
    CUSUMDetector,
    alarm_active_mask,
    calibrate_cusum,
)
from .metrics import (
    bootstrap_window_metrics,
    evaluate_detection,
    regression_metrics,
)
from .models import (
    RidgeForecaster,
    TrainSettings,
    build_forecaster,
    set_global_seed,
    resolve_device,
)

MAIN_VARIANT = "cusum_gated_adaptive"
MULTIVARIATE_LABEL = "joint_multivariate"

DETECTION_AGGREGATE_METRICS = [
    "precision", "recall", "f1", "fpr", "accuracy", "mcc",
    "episode_recall", "detected_attack_episodes", "attack_episodes",
    "delay_windows_mean", "delay_seconds_mean", "false_alarms_per_hour",
    "false_alarm_episodes", "alarm_triggers", "true_alarm_triggers",
    "score_pr_auc", "score_roc_auc",
    "f1_ci_low", "f1_ci_high", "precision_ci_low", "precision_ci_high",
    "recall_ci_low", "recall_ci_high", "fpr_ci_low", "fpr_ci_high",
]
FORECAST_AGGREGATE_METRICS = ["mae", "rmse", "r2", "nmae"]


@dataclass
class SplitData:
    raw: SequenceSet
    norm: SequenceSet


@dataclass
class ExperimentData:
    splits: dict[str, SplitData]
    scaler: ChannelScaler
    window_seconds: float
    channels: list[str]
    window_tables: dict[str, list[pd.DataFrame]]


def window_seconds(window: str) -> float:
    return float(pd.Timedelta(window).total_seconds())


def _transform_sequences(seq: SequenceSet, scaler: ChannelScaler) -> SequenceSet:
    return SequenceSet(
        X=scaler.transform(seq.X),
        Y=scaler.transform(seq.Y),
        target_index=seq.target_index.copy(),
        labels=seq.labels.copy(),
        attack_types=seq.attack_types.copy(),
        timestamps=seq.timestamps.copy(),
        seq_len=seq.seq_len,
        horizon=seq.horizon,
    )


def build_experiment_data(
    config: ExperimentConfig,
    data_roots: Sequence[str | os.PathLike[str]],
    verbose: bool = True,
) -> ExperimentData:
    """Read configured flow files and build chronologically separated splits."""
    dataset = config.dataset
    if len(dataset.test) != 1:
        raise ConfigError(
            "dataset.test must contain exactly one segment: sequential CUSUM evaluation "
            "requires one contiguous test stream. Put separate streams in separate runs."
        )
    resolver = DataFileResolver(data_roots)
    seq_len = config.model.seq_len
    horizon = config.model.horizon
    raw_by_split: dict[str, SequenceSet] = {}
    window_tables: dict[str, list[pd.DataFrame]] = {}
    train_windows: list[np.ndarray] = []

    for split in ("train", "validation", "calibration", "test"):
        sets: list[SequenceSet] = []
        tables: list[pd.DataFrame] = []
        for segment in getattr(dataset, split):
            if verbose:
                names = [s.path for s in segment.sources]
                print(f"[data] building {split} segment from {names}", flush=True)
            table = build_segment_windows(segment, dataset, resolver)
            features = table[dataset.channels].to_numpy(dtype=np.float64)
            seq = make_sequences(features, table, seq_len=seq_len, horizon=horizon)
            sets.append(seq)
            tables.append(table)
            if split == "train":
                train_windows.append(features)
            if verbose:
                print(
                    f"[data]   windows={len(table)}, usable_sequences={len(seq)}, "
                    f"attack_windows={int(table['is_attack'].sum())}, "
                    f"time={table['timestamp'].iloc[0]}..{table['timestamp'].iloc[-1]}",
                    flush=True,
                )
        raw_by_split[split] = sets[0] if len(sets) == 1 else pool_sequences(sets)
        window_tables[split] = tables

    scaler = ChannelScaler.fit(train_windows, dataset.channels)
    splits = {
        split: SplitData(raw=raw, norm=_transform_sequences(raw, scaler))
        for split, raw in raw_by_split.items()
    }
    return ExperimentData(
        splits=splits,
        scaler=scaler,
        window_seconds=window_seconds(dataset.window),
        channels=list(dataset.channels),
        window_tables=window_tables,
    )


def _build_forecaster(config: ExperimentConfig, name: str, seed: int):
    if name == "ridge":
        kwargs = dict(config.model.ridge or {})
        alpha = float(kwargs.pop("alpha", config.model.ridge_alpha))
        if kwargs:
            raise ConfigError(f"Unknown ridge options: {sorted(kwargs)}")
        return RidgeForecaster(alpha=alpha)
    settings = TrainSettings(
        epochs=config.model.epochs,
        batch_size=config.model.batch_size,
        patience=config.model.patience,
        learning_rate=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
        device=config.model.device,
        seed=seed,
    )
    kwargs = dict(getattr(config.model, name) or {}) if name in {"hybrid", "lstm", "transformer"} else {}
    return build_forecaster(
        name=name,
        seq_len=config.model.seq_len,
        horizon=config.model.horizon,
        n_features=len(config.dataset.channels),
        train_settings=settings,
        model_kwargs=kwargs,
    )


def _forecast_metric_rows(
    model_name: str,
    seed: int,
    raw: SequenceSet,
    y_pred: np.ndarray,
    channels: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scopes = {
        "all": np.ones(len(raw), dtype=bool),
        "benign": ~raw.labels[:, 0],
        "attack": raw.labels[:, 0],
    }
    for scope, mask in scopes.items():
        if not mask.any():
            continue
        for h in range(raw.horizon):
            channel_metrics: list[dict[str, float]] = []
            for c, channel in enumerate(channels):
                m = regression_metrics(raw.Y[mask, h, c], y_pred[mask, h, c])
                rows.append({
                    "model": model_name, "seed": seed, "target_horizon": h,
                    "scope": scope, "channel": channel, **m,
                })
                channel_metrics.append(m)
            macro = {}
            for key in ("mae", "rmse", "r2", "nmae"):
                vals = [m[key] for m in channel_metrics if np.isfinite(m[key])]
                macro[key] = float(np.mean(vals)) if vals else float("nan")
            macro["n"] = int(mask.sum())
            rows.append({
                "model": model_name, "seed": seed, "target_horizon": h,
                "scope": scope, "channel": "macro", **macro,
            })
    return rows


def _flatten_detection_row(
    metrics: dict[str, Any],
    model_name: str,
    seed: int,
    variant: str,
    channel_label: str,
    hold_windows: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": model_name, "seed": seed, "variant": variant, "channel": channel_label,
        "hold_windows": hold_windows,
    }
    if extra:
        row.update(extra)
    for key, value in metrics.items():
        if isinstance(value, list):
            continue
        row[key] = value
    return row


def _bootstrap_columns(
    labels: np.ndarray,
    alarm: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, float]:
    det_cfg = config.detector
    if det_cfg.bootstrap_samples <= 0:
        return {}
    active = alarm_active_mask(alarm, det_cfg.alarm_hold_windows)
    boot = bootstrap_window_metrics(
        labels,
        active,
        n_boot=det_cfg.bootstrap_samples,
        block_size=det_cfg.bootstrap_block_size,
        seed=det_cfg.calibration_seed,
    )
    flat: dict[str, float] = {}
    for metric_name in ("precision", "recall", "f1", "fpr"):
        if metric_name in boot:
            flat[f"{metric_name}_ci_low"] = boot[metric_name]["ci_low"]
            flat[f"{metric_name}_ci_high"] = boot[metric_name]["ci_high"]
    return flat


def _attack_type_columns(
    seq: SequenceSet,
    alarm: np.ndarray,
    hold_windows: int,
) -> dict[str, float]:
    """Per-attack-family window recall on the operational alarm state."""
    active = alarm_active_mask(alarm, hold_windows)
    types = np.asarray(seq.attack_types[:, 0], dtype=object)
    out: dict[str, float] = {}
    for attack_type in sorted(set(types.tolist())):
        if str(attack_type).lower() == "benign":
            continue
        mask = types == attack_type
        safe = "".join(ch if ch.isalnum() else "_" for ch in str(attack_type)).strip("_").lower()
        out[f"window_recall_type_{safe}"] = float(active[mask].mean())
        out[f"windows_type_{safe}"] = int(mask.sum())
    return out


def _attribution_rows(
    attributions: list[Any],
    timestamps: pd.Series,
    channels: list[str],
    model_name: str,
    seed: int,
    variant: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for att in attributions:
        row: dict[str, Any] = {
            "model": model_name, "seed": seed, "variant": variant,
            "index": att.index, "timestamp": timestamps.iloc[att.index],
            "side": att.side, "top_channel": att.top_channel,
            "top_weight": att.top_weight, "mean_weight": att.mean_weight,
        }
        for c, channel in enumerate(channels):
            row[f"weight_{channel}"] = att.weights[c] if c < len(att.weights) else float("nan")
        rows.append(row)
    return rows


def _timestamp_ns(timestamps: Iterable[Any]) -> np.ndarray:
    return pd.to_datetime(pd.Series(list(timestamps))).astype("int64").to_numpy()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        info["cuda_device_name"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
        info["selected_device"] = resolve_device("auto")
    except Exception as exc:  # pragma: no cover - environment inspection only
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception:  # pragma: no cover
        pass
    return info


def _aggregate_detection(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = ["model", "variant", "channel"]
    metric_cols = [c for c in DETECTION_AGGREGATE_METRICS if c in df.columns]
    grouped = df.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _aggregate_forecast(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = ["model", "scope", "target_horizon", "channel"]
    metric_cols = [c for c in FORECAST_AGGREGATE_METRICS if c in df.columns]
    grouped = df.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _plot_examples(examples: dict[str, Any], output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    ts = pd.to_datetime(examples["timestamps"])
    labels = examples["labels"]
    from .metrics import binary_episodes

    episodes = binary_episodes(labels, max_gap=examples["episode_gap_windows"])
    window_td = pd.Timedelta(seconds=examples["window_seconds"])

    # Forecast example: one panel per entropy channel.
    channels = examples["channels"]
    n_channels = len(channels)
    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 2.2 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes]
    for c, (ax, channel) in enumerate(zip(axes, channels)):
        ax.plot(ts, examples["y_true_h0"][:, c], label="observed", color="black", linewidth=1.0)
        ax.plot(ts, examples["y_pred_h0"][:, c], label="forecast (h=1)", color="#1f77b4", linewidth=1.1, alpha=0.9)
        for start, end in episodes:
            ax.axvspan(ts.iloc[start], ts.iloc[min(end + 1, len(ts) - 1)] + window_td * 0.0,
                       color="red", alpha=0.12, linewidth=0)
        ax.set_ylabel(f"{channel}\n(bits)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].set_title(f"EntropyCast test split: observed vs one-step forecast ({examples['model']}, seed {examples['seed']}); red = attack")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    forecast_path = plots_dir / "forecast_example.png"
    fig.savefig(forecast_path, dpi=150)
    plt.close(fig)
    saved.append(str(forecast_path))

    # Detection example: score, fixed CUSUM, gated adaptive CUSUM.
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    ax = axes[0]
    ax.plot(ts, examples["scores"], color="#444444", linewidth=1.0, label="joint nonconformity score")
    for start, end in episodes:
        ax.axvspan(ts.iloc[start], ts.iloc[min(end + 1, len(ts) - 1)], color="red", alpha=0.12, linewidth=0)
    ax.set_ylabel("score")
    ax.set_title(f"Calibrated sequential detection on test split ({examples['model']}, seed {examples['seed']}); red = attack")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    for ax, variant, title in [
        (axes[1], "fixed", "Fixed two-sided CUSUM"),
        (axes[2], "adaptive", "Gated-adaptive two-sided CUSUM"),
    ]:
        ax.plot(ts, examples[f"stat_{variant}"], color="#1f77b4", linewidth=1.1, label="CUSUM statistic")
        ax.axhline(examples[f"threshold_{variant}"], color="#d62728", linestyle="--", linewidth=1.0,
                   label=f"threshold = {examples[f'threshold_{variant}']:.2f}")
        alarms = np.flatnonzero(examples[f"alarm_{variant}"])
        if alarms.size:
            ax.scatter(ts.iloc[alarms], examples[f"stat_{variant}"][alarms], color="#d62728", s=18,
                       zorder=3, label="alarm trigger")
        for start, end in episodes:
            ax.axvspan(ts.iloc[start], ts.iloc[min(end + 1, len(ts) - 1)], color="red", alpha=0.12, linewidth=0)
        ax.set_ylabel("statistic")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    detection_path = plots_dir / "detection_example.png"
    fig.savefig(detection_path, dpi=150)
    plt.close(fig)
    saved.append(str(detection_path))
    return saved


def run_experiment(
    config: ExperimentConfig,
    data_roots: Sequence[str | os.PathLike[str]],
    output_dir: str | os.PathLike[str],
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    include_univariate: bool = True,
    make_plots: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all forecasting and detection variants and write reproducible artifacts."""
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = output_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(models) if models is not None else list(config.model.names)
    seed_list = [int(s) for s in seeds] if seeds is not None else [int(s) for s in config.model.seeds]
    if not model_names:
        raise ConfigError("At least one model name is required")
    if not seed_list:
        raise ConfigError("At least one seed is required")

    env = environment_info()
    if verbose:
        print(f"[env] device={env.get('selected_device')} cuda={env.get('cuda_available')} "
              f"torch={env.get('torch')}", flush=True)
    data = build_experiment_data(config, data_roots, verbose=verbose)
    channels = data.channels
    train, val = data.splits["train"], data.splits["validation"]
    cal, test = data.splits["calibration"], data.splits["test"]
    window_s = data.window_seconds
    det_cfg = config.detector

    detection_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    attribution_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    plot_example: dict[str, Any] | None = None
    preferred_plot_model = "hybrid" if "hybrid" in model_names else model_names[0]

    cal_timestamps = pd.Series(pd.to_datetime(cal.raw.timestamps))
    test_timestamps = pd.Series(pd.to_datetime(test.raw.timestamps))
    test_labels = test.raw.labels[:, 0]

    for model_name in model_names:
        for seed in seed_list:
            fit_start = time.perf_counter()
            set_global_seed(seed)
            model = _build_forecaster(config, model_name, seed)
            model.fit(train.norm.X, train.norm.Y, val.norm.X, val.norm.Y)
            fit_seconds = time.perf_counter() - fit_start

            pred_start = time.perf_counter()
            cal_pred_norm = model.predict(cal.norm.X)
            test_pred_norm = model.predict(test.norm.X)
            pred_seconds = time.perf_counter() - pred_start

            cal_pred = data.scaler.inverse_transform(cal_pred_norm)
            test_pred = data.scaler.inverse_transform(test_pred_norm)
            cal_residuals = cal.raw.Y - cal_pred
            test_residuals = test.raw.Y - test_pred

            calibrator = ResidualCalibrator.fit(
                cal_residuals,
                channels=channels,
                channel_quantile=det_cfg.channel_quantile,
                block_size=det_cfg.calibration_block_size,
            )
            cal_scores = calibrator.score_at(cal_residuals, horizon=0)
            cal_channel_scores = calibrator.channel_scores_at(cal_residuals, horizon=0)
            test_scores = calibrator.score_at(test_residuals, horizon=0)
            test_channel_scores = calibrator.channel_scores_at(test_residuals, horizon=0)

            forecast_rows.extend(
                _forecast_metric_rows(model_name, seed, test.raw, test_pred, channels)
            )

            variant_metrics: dict[str, dict[str, float]] = {}
            variant_arrays: dict[str, np.ndarray] = {}
            variant_thresholds: dict[str, float] = {}
            variant_stats: dict[str, np.ndarray] = {}

            # 1) Single-threshold block-conformal baseline (no sequential test).
            conf_rng = np.random.default_rng(det_cfg.calibration_seed + seed)
            conf_threshold = block_conformal_threshold(
                cal_scores,
                alpha=det_cfg.conformal_alpha,
                block_size=det_cfg.calibration_block_size,
                rng=conf_rng,
            )
            conf_alarm = test_scores > conf_threshold
            conf_metrics = evaluate_detection(
                test_labels, conf_alarm, timestamps=test_timestamps, window_seconds=window_s,
                risk_score=test_scores, hold_windows=det_cfg.alarm_hold_windows,
                episode_gap_windows=det_cfg.episode_gap_windows,
                alarm_merge_gap_windows=det_cfg.alarm_merge_gap_windows,
            )
            conf_boot = _bootstrap_columns(test_labels, conf_alarm, config)
            conf_metrics.update(conf_boot)
            variant_metrics["conformal_threshold"] = conf_metrics
            variant_arrays["alarm_conformal"] = conf_alarm
            variant_thresholds["conformal_threshold"] = conf_threshold
            detection_rows.append(_flatten_detection_row(
                conf_metrics, model_name, seed, "conformal_threshold", MULTIVARIATE_LABEL,
                det_cfg.alarm_hold_windows,
                {
                    "threshold": conf_threshold, "cal_location": float("nan"),
                    "cal_scale": float("nan"), "cusum_calibration_method": "block_conformal",
                    "fit_seconds": fit_seconds, "predict_seconds": pred_seconds,
                    "best_epoch": getattr(model, "best_epoch_", None),
                    "calibrator_q_h0_mean": float(calibrator.q_[0].mean()),
                },
            ))

            # 2) Two-sided CUSUM with fixed benign baseline.
            cusum_cal = calibrate_cusum(
                cal_scores,
                window_seconds=window_s,
                kappa=det_cfg.cusum_kappa,
                target_false_alarms_per_hour=det_cfg.target_false_alarms_per_hour,
                calibration_sim_length=det_cfg.calibration_sim_length,
                calibration_sim_streams=det_cfg.calibration_sim_streams,
                block_size=det_cfg.calibration_block_size,
                seed=det_cfg.calibration_seed + seed,
                threshold_override=det_cfg.cusum_threshold_override,
            )
            fixed_detector = CUSUMDetector(
                cusum_cal, channels=channels, adaptive=False,
                attribution_windows=det_cfg.attribution_windows,
            )
            fixed_result = fixed_detector.run(test_scores, test_channel_scores)
            fixed_metrics = evaluate_detection(
                test_labels, fixed_result.alarm, timestamps=test_timestamps, window_seconds=window_s,
                risk_score=test_scores, hold_windows=det_cfg.alarm_hold_windows,
                episode_gap_windows=det_cfg.episode_gap_windows,
                alarm_merge_gap_windows=det_cfg.alarm_merge_gap_windows,
            )
            fixed_metrics.update(_bootstrap_columns(test_labels, fixed_result.alarm, config))
            variant_metrics["cusum_fixed"] = fixed_metrics
            variant_arrays["alarm_fixed"] = fixed_result.alarm
            variant_stats["fixed"] = fixed_result.statistic
            variant_thresholds["fixed"] = fixed_result.threshold
            cal_dict = cusum_cal.to_dict()
            detection_rows.append(_flatten_detection_row(
                fixed_metrics, model_name, seed, "cusum_fixed", MULTIVARIATE_LABEL,
                det_cfg.alarm_hold_windows,
                {
                    "threshold": fixed_result.threshold, "cal_location": cusum_cal.location_,
                    "cal_scale": cusum_cal.scale_, "cusum_calibration_method": cusum_cal.threshold_method_,
                    "fit_seconds": fit_seconds, "predict_seconds": pred_seconds,
                    "best_epoch": getattr(model, "best_epoch_", None),
                    "calibrator_q_h0_mean": float(calibrator.q_[0].mean()),
                    "calibration_stream_hours": cal_dict["calibration_stream_hours"],
                    "calibration_streams": cal_dict["calibration_streams"],
                    **_attack_type_columns(test.raw, fixed_result.alarm, det_cfg.alarm_hold_windows),
                },
            ))
            attribution_rows.extend(_attribution_rows(
                fixed_result.attributions, test_timestamps, channels, model_name, seed, "cusum_fixed",
            ))

            # 3) Proposed gated-adaptive two-sided CUSUM.
            adaptive_detector = CUSUMDetector(
                cusum_cal, channels=channels, adaptive=True,
                adaptive_gamma=det_cfg.adaptive_gamma,
                adaptive_gate_hold_windows=det_cfg.adaptive_gate_hold_windows,
                adaptive_state_fraction=det_cfg.adaptive_state_fraction,
                adaptive_min_scale_fraction=det_cfg.adaptive_min_scale_fraction,
                attribution_windows=det_cfg.attribution_windows,
            )
            adaptive_result = adaptive_detector.run(test_scores, test_channel_scores)
            adaptive_metrics = evaluate_detection(
                test_labels, adaptive_result.alarm, timestamps=test_timestamps, window_seconds=window_s,
                risk_score=test_scores, hold_windows=det_cfg.alarm_hold_windows,
                episode_gap_windows=det_cfg.episode_gap_windows,
                alarm_merge_gap_windows=det_cfg.alarm_merge_gap_windows,
            )
            adaptive_metrics.update(_bootstrap_columns(test_labels, adaptive_result.alarm, config))
            variant_metrics[MAIN_VARIANT] = adaptive_metrics
            variant_arrays["alarm_adaptive"] = adaptive_result.alarm
            variant_stats["adaptive"] = adaptive_result.statistic
            variant_thresholds["adaptive"] = adaptive_result.threshold
            detection_rows.append(_flatten_detection_row(
                adaptive_metrics, model_name, seed, MAIN_VARIANT, MULTIVARIATE_LABEL,
                det_cfg.alarm_hold_windows,
                {
                    "threshold": adaptive_result.threshold, "cal_location": cusum_cal.location_,
                    "cal_scale": cusum_cal.scale_, "cusum_calibration_method": cusum_cal.threshold_method_,
                    "fit_seconds": fit_seconds, "predict_seconds": pred_seconds,
                    "best_epoch": getattr(model, "best_epoch_", None),
                    "calibrator_q_h0_mean": float(calibrator.q_[0].mean()),
                    "calibration_stream_hours": cal_dict["calibration_stream_hours"],
                    "calibration_streams": cal_dict["calibration_streams"],
                    **_attack_type_columns(test.raw, adaptive_result.alarm, det_cfg.alarm_hold_windows),
                },
            ))
            attribution_rows.extend(_attribution_rows(
                adaptive_result.attributions, test_timestamps, channels, model_name, seed, MAIN_VARIANT,
            ))

            # 4) Channel ablations: same forecast residuals, single channel score.
            if include_univariate:
                for c, channel in enumerate(channels):
                    cal_ch = cal_channel_scores[:, c]
                    test_ch = test_channel_scores[:, c]
                    ch_cal = calibrate_cusum(
                        cal_ch, window_seconds=window_s, kappa=det_cfg.cusum_kappa,
                        target_false_alarms_per_hour=det_cfg.target_false_alarms_per_hour,
                        calibration_sim_length=det_cfg.calibration_sim_length,
                        calibration_sim_streams=det_cfg.calibration_sim_streams,
                        block_size=det_cfg.calibration_block_size,
                        seed=det_cfg.calibration_seed + seed,
                        threshold_override=det_cfg.cusum_threshold_override,
                    )
                    ch_detector = CUSUMDetector(
                        ch_cal, channels=[channel], adaptive=False,
                        attribution_windows=det_cfg.attribution_windows,
                    )
                    ch_result = ch_detector.run(test_ch, test_ch[:, None])
                    ch_metrics = evaluate_detection(
                        test_labels, ch_result.alarm, timestamps=test_timestamps, window_seconds=window_s,
                        risk_score=test_ch, hold_windows=det_cfg.alarm_hold_windows,
                        episode_gap_windows=det_cfg.episode_gap_windows,
                        alarm_merge_gap_windows=det_cfg.alarm_merge_gap_windows,
                    )
                    ch_metrics.update(_bootstrap_columns(test_labels, ch_result.alarm, config))
                    variant = f"cusum_univariate_{channel}"
                    variant_metrics[variant] = ch_metrics
                    detection_rows.append(_flatten_detection_row(
                        ch_metrics, model_name, seed, variant, channel,
                        det_cfg.alarm_hold_windows,
                        {
                            "threshold": ch_result.threshold, "cal_location": ch_cal.location_,
                            "cal_scale": ch_cal.scale_, "cusum_calibration_method": ch_cal.threshold_method_,
                            "fit_seconds": fit_seconds, "predict_seconds": pred_seconds,
                            "best_epoch": getattr(model, "best_epoch_", None),
                            "calibrator_q_h0_mean": float(calibrator.q_[0].mean()),
                            "calibration_stream_hours": cal_dict["calibration_stream_hours"],
                            "calibration_streams": cal_dict["calibration_streams"],
                        },
                    ))

            # Save compact per-run arrays for re-analysis and plots.
            array_path = arrays_dir / f"{model_name}_seed{seed}.npz"
            np.savez_compressed(
                array_path,
                timestamps_ns=_timestamp_ns(test_timestamps),
                labels=test_labels,
                y_true_h0=test.raw.Y[:, 0, :],
                y_pred_h0=test_pred[:, 0, :],
                residuals_h0=test_residuals[:, 0, :],
                scores=test_scores,
                channel_scores=test_channel_scores,
                channel_names=np.asarray(channels),
                q=calibrator.q_,
                alarm_conformal=conf_alarm,
                alarm_fixed=fixed_result.alarm,
                statistic_fixed=fixed_result.statistic,
                upper_fixed=fixed_result.upper,
                lower_fixed=fixed_result.lower,
                threshold_fixed=float(fixed_result.threshold),
                alarm_adaptive=adaptive_result.alarm,
                statistic_adaptive=adaptive_result.statistic,
                upper_adaptive=adaptive_result.upper,
                lower_adaptive=adaptive_result.lower,
                threshold_adaptive=float(adaptive_result.threshold),
                reference_location_adaptive=adaptive_result.reference_location,
                reference_scale_adaptive=adaptive_result.reference_scale,
                gate_open_adaptive=adaptive_result.gate_open,
            )

            run_rows.append({
                "model": model_name, "seed": seed, "fit_seconds": fit_seconds,
                "predict_seconds": pred_seconds, "best_epoch": getattr(model, "best_epoch_", None),
                "best_val_loss": getattr(model, "best_val_loss_", None),
                "n_train": len(train.raw), "n_validation": len(val.raw),
                "n_calibration": len(cal.raw), "n_test": len(test.raw),
                "array_file": array_path.name,
            })

            if plot_example is None and model_name == preferred_plot_model and seed == seed_list[0]:
                plot_example = {
                    "model": model_name, "seed": seed,
                    "channels": channels,
                    "timestamps": test_timestamps,
                    "labels": test_labels,
                    "scores": test_scores,
                    "channel_scores": test_channel_scores,
                    "y_true_h0": test.raw.Y[:, 0, :],
                    "y_pred_h0": test_pred[:, 0, :],
                    "alarm_conformal": conf_alarm,
                    "threshold_conformal": conf_threshold,
                    "alarm_fixed": fixed_result.alarm,
                    "stat_fixed": fixed_result.statistic,
                    "threshold_fixed": fixed_result.threshold,
                    "alarm_adaptive": adaptive_result.alarm,
                    "stat_adaptive": adaptive_result.statistic,
                    "threshold_adaptive": adaptive_result.threshold,
                    "gate_open_adaptive": adaptive_result.gate_open,
                    "window_seconds": window_s,
                    "episode_gap_windows": det_cfg.episode_gap_windows,
                    "attack_episodes": adaptive_metrics.get("attack_episodes"),
                }

            if verbose:
                print(
                    f"[run] model={model_name} seed={seed} fit={fit_seconds:.1f}s "
                    f"adaptive: F1={adaptive_metrics.get('f1', float('nan')):.3f} "
                    f"FPR={adaptive_metrics.get('fpr', float('nan')):.4f} "
                    f"episode_recall={adaptive_metrics.get('episode_recall', float('nan')):.2f} "
                    f"FA/h={adaptive_metrics.get('false_alarms_per_hour', float('nan')):.2f} "
                    f"delay={adaptive_metrics.get('delay_seconds_mean', float('nan')):.0f}s",
                    flush=True,
                )

    detection_df = pd.DataFrame(detection_rows)
    forecast_df = pd.DataFrame(forecast_rows)
    attribution_df = pd.DataFrame(attribution_rows)
    runs_df = pd.DataFrame(run_rows)
    det_agg = _aggregate_detection(detection_df)
    fc_agg = _aggregate_forecast(forecast_df)

    detection_df.to_csv(output_dir / "detection_metrics.csv", index=False)
    forecast_df.to_csv(output_dir / "forecast_metrics.csv", index=False)
    attribution_df.to_csv(output_dir / "attribution_alarms.csv", index=False)
    runs_df.to_csv(output_dir / "runs.csv", index=False)
    det_agg.to_csv(output_dir / "detection_seed_aggregate.csv", index=False)
    fc_agg.to_csv(output_dir / "forecast_seed_aggregate.csv", index=False)

    plots: list[str] = []
    if make_plots and plot_example is not None:
        plots = _plot_examples(plot_example, output_dir)

    with (output_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)
    with (output_dir / "environment.json").open("w", encoding="utf-8") as fh:
        json.dump(_json_safe(env), fh, indent=2)

    def _split_summary(split_name: str) -> dict[str, Any]:
        seq = data.splits[split_name].raw
        ts = pd.to_datetime(seq.timestamps)
        return {
            "n_sequences": len(seq),
            "seq_len": seq.seq_len,
            "horizon": seq.horizon,
            "first_target_timestamp": ts[0].isoformat() if len(ts) else None,
            "last_target_timestamp": ts[-1].isoformat() if len(ts) else None,
            "attack_target_windows": int(seq.labels[:, 0].sum()) if len(seq) else 0,
            "attack_episodes": None,
        }

    split_summary = {name: _split_summary(name) for name in ("train", "validation", "calibration", "test")}
    from .metrics import binary_episodes

    split_summary["test"]["attack_episodes"] = len(
        binary_episodes(test_labels, max_gap=det_cfg.episode_gap_windows)
    )
    elapsed = time.perf_counter() - started
    summary: dict[str, Any] = {
        "config": config.to_dict(),
        "environment": env,
        "data_roots": [str(Path(r).expanduser().resolve()) for r in data_roots],
        "models": model_names,
        "seeds": seed_list,
        "main_variant": MAIN_VARIANT,
        "window_seconds": window_s,
        "split_summary": split_summary,
        "elapsed_seconds": elapsed,
        "artifacts": {
            "detection_metrics": "detection_metrics.csv",
            "forecast_metrics": "forecast_metrics.csv",
            "detection_seed_aggregate": "detection_seed_aggregate.csv",
            "forecast_seed_aggregate": "forecast_seed_aggregate.csv",
            "attribution_alarms": "attribution_alarms.csv",
            "runs": "runs.csv",
            "plots": [Path(p).name for p in plots],
        },
        "detection_seed_aggregate": det_agg.to_dict(orient="records"),
        "forecast_seed_aggregate": fc_agg.to_dict(orient="records"),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(_json_safe(summary), fh, indent=2)
    if verbose:
        print(f"[done] artifacts written to {output_dir} in {elapsed:.1f}s", flush=True)
    return summary
