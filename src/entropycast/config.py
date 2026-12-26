"""Typed configuration objects and YAML loading for EntropyCast experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

VALID_CHANNELS = ("src_ip", "dst_ip", "src_port", "dst_port", "src_dst_pair")
SPLIT_NAMES = ("train", "validation", "calibration", "test")


class ConfigError(ValueError):
    """Raised when an experiment configuration is malformed."""


@dataclass
class SourceConfig:
    path: str
    start: str | None = None
    end: str | None = None


@dataclass
class SegmentConfig:
    sources: list[SourceConfig]


@dataclass
class DatasetConfig:
    name: str
    window: str = "10s"
    channels: list[str] = field(default_factory=lambda: list(VALID_CHANNELS))
    max_forward_fill: int = 6
    train: list[SegmentConfig] = field(default_factory=list)
    validation: list[SegmentConfig] = field(default_factory=list)
    calibration: list[SegmentConfig] = field(default_factory=list)
    test: list[SegmentConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("dataset.name must be non-empty")
        unknown = [c for c in self.channels if c not in VALID_CHANNELS]
        if unknown:
            raise ConfigError(f"Unknown entropy channels: {unknown}. Valid: {list(VALID_CHANNELS)}")
        if not self.channels:
            raise ConfigError("dataset.channels must not be empty")
        if len(set(self.channels)) != len(self.channels):
            raise ConfigError("dataset.channels must not contain duplicates")
        if self.max_forward_fill < 0:
            raise ConfigError("dataset.max_forward_fill must be non-negative")
        for split in SPLIT_NAMES:
            if not getattr(self, split):
                raise ConfigError(f"dataset.{split} must contain at least one segment")


@dataclass
class ModelConfig:
    seq_len: int = 10
    horizon: int = 3
    names: list[str] = field(default_factory=lambda: ["persistence", "ridge", "hybrid"])
    seeds: list[int] = field(default_factory=lambda: [42])
    epochs: int = 30
    batch_size: int = 64
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    device: str = "auto"
    ridge_alpha: float = 1.0
    ridge: dict[str, Any] = field(default_factory=dict)
    hybrid: dict[str, Any] = field(default_factory=dict)
    lstm: dict[str, Any] = field(default_factory=dict)
    transformer: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ConfigError("model.seq_len must be >= 2")
        if self.horizon != 1 and self.horizon < 1:
            raise ConfigError("model.horizon must be >= 1")
        if not self.names:
            raise ConfigError("model.names must not be empty")
        valid = {"persistence", "ridge", "lstm", "transformer", "hybrid"}
        unknown = sorted(set(self.names) - valid)
        if unknown:
            raise ConfigError(f"Unknown model names: {unknown}. Valid: {sorted(valid)}")
        if not self.seeds:
            raise ConfigError("model.seeds must not be empty")


@dataclass
class DetectorConfig:
    # Detection uses the first forecast horizon. Multi-horizon forecasts are
    # still evaluated as a forecasting task and used in future extensions.
    conformal_alpha: float = 0.01
    channel_quantile: float = 0.95
    calibration_block_size: int = 10
    cusum_kappa: float = 0.5
    target_false_alarms_per_hour: float | None = 0.5
    # Each simulated calibration stream is one hour at the default 10 s window
    # (360 steps).  Block-bootstrap streams estimate the CUSUM threshold.
    calibration_sim_length: int = 360
    calibration_sim_streams: int = 200
    calibration_seed: int = 2025
    cusum_threshold_override: float | None = None
    adaptive_gamma: float = 0.02
    adaptive_gate_hold_windows: int = 20
    adaptive_state_fraction: float = 0.25
    adaptive_min_scale_fraction: float = 0.1
    alarm_hold_windows: int = 5
    episode_gap_windows: int = 2
    alarm_merge_gap_windows: int = 5
    attribution_windows: int = 5
    bootstrap_samples: int = 200
    bootstrap_block_size: int = 10

    def __post_init__(self) -> None:
        if not 0.0 < self.conformal_alpha < 1.0:
            raise ConfigError("detector.conformal_alpha must be in (0, 1)")
        if not 0.0 < self.channel_quantile <= 1.0:
            raise ConfigError("detector.channel_quantile must be in (0, 1]")
        if not 0.0 <= self.adaptive_gamma <= 1.0:
            raise ConfigError("detector.adaptive_gamma must be in [0, 1]")
        if self.adaptive_min_scale_fraction < 0:
            raise ConfigError("detector.adaptive_min_scale_fraction must be >= 0")
        if not 0.0 <= self.adaptive_state_fraction <= 1.0:
            raise ConfigError("detector.adaptive_state_fraction must be in [0, 1]")
        if self.bootstrap_samples < 0:
            raise ConfigError("detector.bootstrap_samples must be >= 0")
        for name in (
            "calibration_block_size", "calibration_sim_length", "calibration_sim_streams",
            "adaptive_gate_hold_windows", "alarm_hold_windows", "alarm_merge_gap_windows",
            "attribution_windows",
        ):
            if getattr(self, name) < 1:
                raise ConfigError(f"detector.{name} must be >= 1")
        if self.episode_gap_windows < 0:
            raise ConfigError("detector.episode_gap_windows must be >= 0")
        if self.calibration_sim_streams < 20:
            raise ConfigError("detector.calibration_sim_streams must be >= 20")
        if self.cusum_kappa <= 0:
            raise ConfigError("detector.cusum_kappa must be positive")
        if self.target_false_alarms_per_hour is not None and self.target_false_alarms_per_hour <= 0:
            raise ConfigError("detector.target_false_alarms_per_hour must be positive or null")
        if self.cusum_threshold_override is not None and self.cusum_threshold_override <= 0:
            raise ConfigError("detector.cusum_threshold_override must be positive")


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    data_root: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_mapping(obj: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    return obj


def _parse_sources(raw: Any, where: str) -> list[SourceConfig]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{where} must be a non-empty list")
    out: list[SourceConfig] = []
    for i, item in enumerate(raw):
        item = _require_mapping(item, f"{where}[{i}]")
        path = item.get("path")
        if not path:
            raise ConfigError(f"{where}[{i}].path is required")
        start = item.get("start")
        end = item.get("end")
        out.append(SourceConfig(path=str(path), start=None if start is None else str(start),
                                end=None if end is None else str(end)))
    return out


def _parse_segments(raw: Any, where: str) -> list[SegmentConfig]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{where} must be a non-empty list of segments")
    out: list[SegmentConfig] = []
    for i, item in enumerate(raw):
        item = _require_mapping(item, f"{where}[{i}]")
        if "sources" not in item:
            raise ConfigError(f"{where}[{i}] must contain 'sources'")
        out.append(SegmentConfig(sources=_parse_sources(item["sources"], f"{where}[{i}].sources")))
    return out


def _known_kwargs(cls: type, raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"Unknown keys in {where}: {unknown}. Allowed: {sorted(allowed)}")
    return dict(raw)


def _parse_dataset(raw: Any) -> DatasetConfig:
    raw = _require_mapping(raw, "dataset")
    if "name" not in raw:
        raise ConfigError("dataset.name is required")
    kwargs = _known_kwargs(DatasetConfig, {k: v for k, v in raw.items() if k not in SPLIT_NAMES}, "dataset")
    for split in SPLIT_NAMES:
        if split not in raw:
            raise ConfigError(f"dataset.{split} is required")
        kwargs[split] = _parse_segments(raw[split], f"dataset.{split}")
    return DatasetConfig(**kwargs)


def config_from_dict(raw: Mapping[str, Any]) -> ExperimentConfig:
    raw = _require_mapping(raw, "config")
    allowed = {"dataset", "model", "detector", "data_root", "description"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"Unknown top-level keys: {unknown}. Allowed: {sorted(allowed)}")
    if "dataset" not in raw:
        raise ConfigError("config.dataset is required")
    dataset = _parse_dataset(raw["dataset"])

    model_raw = _require_mapping(raw.get("model", {}), "model")
    model_kwargs = _known_kwargs(ModelConfig, model_raw, "model")

    detector_raw = _require_mapping(raw.get("detector", {}), "detector")
    detector_kwargs = _known_kwargs(DetectorConfig, detector_raw, "detector")

    data_root = raw.get("data_root")
    return ExperimentConfig(
        dataset=dataset,
        model=ModelConfig(**model_kwargs),
        detector=DetectorConfig(**detector_kwargs),
        data_root=None if data_root is None else str(data_root),
        description=str(raw.get("description", "")),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raise ConfigError(f"Empty configuration file: {path}")
    return config_from_dict(raw)


def parse_seeds(value: str | Iterable[int]) -> list[int]:
    """Parse a CLI seed argument such as '42,43,44'."""
    if isinstance(value, str):
        seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    else:
        seeds = [int(v) for v in value]
    if not seeds:
        raise ConfigError("At least one seed is required")
    return seeds
