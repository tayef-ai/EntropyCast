"""Shared synthetic data fixtures for the test suite (no network or GPU needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from entropycast.config import config_from_dict


def write_synthetic_flows(
    path: Path,
    start: str = "2017-07-07 08:00:00",
    end: str = "2017-07-07 08:10:00",
    window: str = "5s",
    attack_ranges: tuple[tuple[str, str], ...] = (("2017-07-07 08:08:00", "2017-07-07 08:08:35"),),
    seed: int = 123,
) -> Path:
    """Write timestamped flows with realistic metadata and strong attack shifts."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    window_td = pd.Timedelta(window)
    attack_td = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in attack_ranges]

    normal_src = [f"10.0.0.{i}" for i in range(1, 31)]
    normal_dst = [f"192.168.1.{i}" for i in range(1, 16)]
    src_probs = 1.0 / np.arange(1, len(normal_src) + 1)
    src_probs = src_probs / src_probs.sum()
    dst_probs = np.linspace(1.0, 0.3, len(normal_dst))
    dst_probs = dst_probs / dst_probs.sum()
    common_ports = np.array([80, 443, 22, 53, 8080, 3389])
    port_probs = np.array([0.35, 0.25, 0.1, 0.1, 0.1, 0.1])

    rows: list[tuple[object, ...]] = []
    t = start_ts
    while t < end_ts:
        attacking = any(a <= t < b for a, b in attack_td)
        if attacking:
            n = 80
            src = rng.choice(["203.0.113.5", "203.0.113.6"], size=n)
            dst = rng.choice(["192.168.1.10", "192.168.1.11"], size=n)
            sport = rng.choice([44444, 44445], size=n)
            dport = rng.choice([80, 8080], size=n)
            label = "DDoS_LOIT"
        else:
            n = 35
            src = rng.choice(normal_src, size=n, p=src_probs)
            dst = rng.choice(normal_dst, size=n, p=dst_probs)
            sport = rng.integers(1024, 65536, size=n)
            dport = rng.choice(common_ports, size=n, p=port_probs)
            label = "Benign"
        offsets = rng.uniform(0.0, window_td.total_seconds(), size=n)
        for i in range(n):
            ts = t + pd.to_timedelta(float(offsets[i]), unit="s")
            rows.append((ts, src[i], int(sport[i]), dst[i], int(dport[i]), label))
        t += window_td

    df = pd.DataFrame(rows, columns=["timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def synthetic_config_dict(filename: str = "synthetic.csv") -> dict:
    return {
        "description": "tiny synthetic smoke test",
        "dataset": {
            "name": "synthetic-ddos",
            "window": "5s",
            "channels": ["src_ip", "dst_ip", "src_port", "dst_port", "src_dst_pair"],
            "max_forward_fill": 2,
            "train": [{"sources": [{"path": filename, "start": "2017-07-07 08:00:00", "end": "2017-07-07 08:02:30"}]}],
            "validation": [{"sources": [{"path": filename, "start": "2017-07-07 08:03:00", "end": "2017-07-07 08:04:00"}]}],
            "calibration": [{"sources": [{"path": filename, "start": "2017-07-07 08:04:30", "end": "2017-07-07 08:06:00"}]}],
            "test": [{"sources": [{"path": filename, "start": "2017-07-07 08:06:30", "end": "2017-07-07 08:10:00"}]}],
        },
        "model": {
            "seq_len": 3,
            "horizon": 2,
            "names": ["persistence", "ridge", "hybrid"],
            "seeds": [7],
            "epochs": 2,
            "batch_size": 16,
            "patience": 2,
            "learning_rate": 0.01,
            "device": "cpu",
            "ridge_alpha": 1.0,
            "hybrid": {
                "conv_filters": 4, "kernel_size": 3, "lstm_units": 8, "d_model": 8,
                "num_heads": 2, "dense_units": [8], "dropout": 0.0,
            },
        },
        "detector": {
            "conformal_alpha": 0.05,
            "channel_quantile": 0.95,
            "calibration_block_size": 3,
            "cusum_kappa": 0.5,
            "target_false_alarms_per_hour": 1.0,
            "calibration_sim_length": 40,
            "calibration_sim_streams": 40,
            "calibration_seed": 11,
            "adaptive_gamma": 0.05,
            "adaptive_gate_hold_windows": 4,
            "adaptive_state_fraction": 0.25,
            "adaptive_min_scale_fraction": 0.1,
            "alarm_hold_windows": 3,
            "episode_gap_windows": 1,
            "alarm_merge_gap_windows": 2,
            "attribution_windows": 3,
            "bootstrap_samples": 25,
            "bootstrap_block_size": 3,
        },
    }


@pytest.fixture
def synthetic_flows(tmp_path: Path) -> Path:
    return write_synthetic_flows(tmp_path / "synthetic.csv")


@pytest.fixture
def synthetic_config(synthetic_flows: Path):
    return config_from_dict(synthetic_config_dict(synthetic_flows.name))
