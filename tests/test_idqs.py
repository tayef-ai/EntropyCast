from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from entropycast.config import SegmentConfig, SourceConfig, config_from_dict
from entropycast.data import DataFileResolver
from entropycast.idqs import (
    IDQS_FEATURES,
    IDQS_QOS,
    IDQSSettings,
    RTPQoS,
    build_idqs_segment_table,
    pairwise_discrepancy_scores,
    run_idqs_comparison,
)


def test_idqs_segment_table_apportions_flow_counters_and_labels(tmp_path: Path):
    path = tmp_path / "flows.csv"
    pd.DataFrame({
        "timestamp": [
            "2017-07-07 08:00:00", "2017-07-07 08:00:02", "2017-07-07 08:00:12",
        ],
        "duration": [20.0, 0.0, 5.0],
        "packets_count": [20, 2, 5],
        "total_payload_bytes": [2000.0, 200.0, 500.0],
        "label": ["Benign", "Benign", "DDoS_LOIT"],
    }).to_csv(path, index=False)
    segment = SegmentConfig(sources=[SourceConfig(
        path=path.name, start="2017-07-07 08:00:00", end="2017-07-07 08:00:20",
    )])
    table = build_idqs_segment_table(
        segment, "10s", DataFileResolver([tmp_path]), max_forward_fill=2
    )
    assert len(table) == 2
    assert list(table.index) == list(pd.to_datetime([
        "2017-07-07 08:00:00", "2017-07-07 08:00:10",
    ]))
    first, second = table.iloc[0], table.iloc[1]
    # The 20 s flow contributes half its packets/bytes to each overlapped slot.
    assert first["flows_started"] == 2
    assert first["packets_window"] == pytest.approx(12.0)
    assert first["bytes_window"] == pytest.approx(1200.0)
    assert first["flows_per_second"] == pytest.approx(0.2)
    assert first["packets_per_second"] == pytest.approx(1.2)
    assert first["bytes_per_packet"] == pytest.approx(100.0)
    assert first["flow_duration"] == pytest.approx(10.0)
    assert first["qos_throughput_bps"] == pytest.approx(120.0)
    assert not bool(first["is_attack"])
    assert second["flows_started"] == 1
    assert second["packets_window"] == pytest.approx(15.0)
    assert second["bytes_window"] == pytest.approx(1500.0)
    assert second["bytes_per_packet"] == pytest.approx(100.0)
    assert second["flow_duration"] == pytest.approx(5.0)
    assert second["qos_throughput_bps"] == pytest.approx(150.0)
    assert bool(second["is_attack"])
    assert second["attack_type"] == "DDoS_LOIT"
    assert set(IDQS_FEATURES).issubset(table.columns)
    assert IDQS_QOS in table.columns


def test_rtpqos_forecast_is_causal_and_comparator_uses_recent_pairs():
    torch.manual_seed(0)
    model = RTPQoS(hidden_sizes=(8, 4, 2))
    x = torch.rand(30, len(IDQS_FEATURES))
    q = torch.rand(30)
    q_hat, _, _ = model.forward_series(x, q, tau=5)
    x2, q2 = x.clone(), q.clone()
    x2[20:] = torch.rand_like(x2[20:])
    q2[20:] = torch.rand_like(q2[20:])
    q_hat2, _, _ = model.forward_series(x2, q2, tau=5)
    # Forecasts issued at slots <= 19 cannot depend on slots >= 20.
    torch.testing.assert_close(q_hat[:20], q_hat2[:20], rtol=0, atol=1e-7)
    assert not torch.allclose(q_hat[20:], q_hat2[20:])

    residual = np.array([np.nan] * 5 + [0.1, -0.2, 0.05, 0.3, -0.1, 0.02])
    scores = pairwise_discrepancy_scores(residual, tau=5, pair_window=3)
    assert np.isnan(scores[:5]).all()
    np.testing.assert_allclose(
        scores[5:], [0.1, 0.2, 0.2, 0.3, 0.3, 0.3], rtol=0, atol=1e-12
    )


def _write_idqs_synthetic_flows(
    path: Path,
    attack_start: str = "2017-07-07 08:17:00",
    attack_end: str = "2017-07-07 08:18:00",
    relabel_test_benign: bool = False,
) -> Path:
    rng = np.random.default_rng(123)
    start = pd.Timestamp("2017-07-07 08:00:00")
    end = pd.Timestamp("2017-07-07 08:20:00")
    attack_start_ts = pd.Timestamp(attack_start)
    attack_end_ts = pd.Timestamp(attack_end)
    rows: list[tuple[object, ...]] = []
    t = start
    while t < end:
        attacking = attack_start_ts <= t < attack_end_ts
        n = 30 if attacking else 5
        for _ in range(n):
            offset = float(rng.uniform(0.0, 1.0))
            ts = t + pd.to_timedelta(offset, unit="s")
            if relabel_test_benign and ts >= pd.Timestamp("2017-07-07 08:12:30"):
                label = "Benign"
            else:
                label = "DDoS_LOIT" if attacking else "Benign"
            packets = int(rng.integers(8, 14) if attacking else rng.integers(2, 6))
            rows.append((
                ts, "10.0.0.1", 1234, "192.168.1.1", 80, label,
                float(rng.uniform(0.5, 3.0)), packets, float(packets * rng.uniform(80, 120)),
            ))
        t += pd.Timedelta(seconds=1)
    frame = pd.DataFrame(rows, columns=[
        "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "label",
        "duration", "packets_count", "total_payload_bytes",
    ])
    frame.to_csv(path, index=False)
    return path


def _idqs_synthetic_config(filename: str) -> dict:
    return {
        "description": "tiny IDQS comparator smoke test",
        "dataset": {
            "name": "synthetic-idqs",
            "window": "5s",
            "channels": ["src_ip", "dst_ip", "src_port", "dst_port", "src_dst_pair"],
            "max_forward_fill": 2,
            "train": [{"sources": [{"path": filename, "start": "2017-07-07 08:00:00", "end": "2017-07-07 08:05:00"}]}],
            "validation": [{"sources": [{"path": filename, "start": "2017-07-07 08:05:30", "end": "2017-07-07 08:08:00"}]}],
            "calibration": [{"sources": [{"path": filename, "start": "2017-07-07 08:08:30", "end": "2017-07-07 08:12:00"}]}],
            "test": [{"sources": [{"path": filename, "start": "2017-07-07 08:12:30", "end": "2017-07-07 08:20:00"}]}],
        },
        "model": {
            "seq_len": 3,
            "horizon": 2,
            "names": ["persistence"],
            "seeds": [7],
            "epochs": 2,
            "batch_size": 16,
            "patience": 2,
            "learning_rate": 0.01,
            "device": "cpu",
        },
        "detector": {
            "conformal_alpha": 0.05,
            "calibration_block_size": 3,
            "cusum_kappa": 0.5,
            "target_false_alarms_per_hour": 1.0,
            "calibration_sim_length": 40,
            "calibration_sim_streams": 20,
            "calibration_seed": 11,
            "adaptive_gamma": 0.05,
            "adaptive_gate_hold_windows": 4,
            "adaptive_state_fraction": 0.25,
            "adaptive_min_scale_fraction": 0.1,
            "alarm_hold_windows": 3,
            "episode_gap_windows": 1,
            "alarm_merge_gap_windows": 2,
            "attribution_windows": 3,
            "bootstrap_samples": 10,
            "bootstrap_block_size": 3,
        },
    }


def test_run_idqs_comparison_writes_artifacts_and_ignores_test_labels(tmp_path: Path):
    flow_path = _write_idqs_synthetic_flows(tmp_path / "idqs.csv")
    config = config_from_dict(_idqs_synthetic_config(flow_path.name))
    settings = IDQSSettings(
        tau=2, pair_window=2, hidden_sizes=(4, 4, 2), epochs=2, patience=2,
        learning_rate=0.01,
    )
    out = tmp_path / "out"
    summary = run_idqs_comparison(
        config, data_roots=[tmp_path], output_dir=out, seeds=[7],
        settings=settings, verbose=False,
    )
    for name in [
        "idqs_comparison.json", "idqs_detection_metrics.csv",
        "idqs_forecast_metrics.csv", "idqs_runs.csv", "arrays/idqs_seed7.npz",
    ]:
        path = out / name
        assert path.exists() and path.stat().st_size > 0, name

    payload = json.loads((out / "idqs_comparison.json").read_text(encoding="utf-8"))
    assert payload["method"] == "IDQS"
    assert payload["reference"]["doi"] == "10.1016/j.knosys.2026.115995"
    assert payload["protocol"]["test_targets"] == 86  # 90 windows - seq_len 3 - horizon 2 + 1
    assert payload["protocol"]["test_attack_windows"] > 0
    assert any("PDM" in note for note in payload["adaptation_notes"])
    assert set(payload["detection_aggregate"]) == {
        "conformal_threshold", "cusum_fixed", "cusum_gated_adaptive",
    }
    det = pd.read_csv(out / "idqs_detection_metrics.csv")
    assert len(det) == 3
    assert set(det["model"]) == {"idqs_rtpqos"}
    fc = pd.read_csv(out / "idqs_forecast_metrics.csv")
    assert {"validation", "calibration", "test"}.issubset(set(fc["split"]))
    assert {"mae", "rmse", "r2", "nsmape"}.issubset(fc.columns)

    arrays = np.load(out / "arrays" / "idqs_seed7.npz", allow_pickle=False)
    assert arrays["calibration_scores"].shape == (38,)  # 42 windows - 3 - 2 + 1
    assert arrays["test_scores"].shape == (86,)
    assert np.isfinite(arrays["test_scores"]).all()
    assert arrays["test_labels"].sum() > 0

    # Relabel every test flow as benign: features, scores and alarms must be identical.
    relabeled_path = _write_idqs_synthetic_flows(
        tmp_path / "idqs_relabeled.csv", relabel_test_benign=True
    )
    config2 = config_from_dict(_idqs_synthetic_config(relabeled_path.name))
    out2 = tmp_path / "out_relabeled"
    run_idqs_comparison(
        config2, data_roots=[tmp_path], output_dir=out2, seeds=[7],
        settings=settings, verbose=False,
    )
    arrays2 = np.load(out2 / "arrays" / "idqs_seed7.npz", allow_pickle=False)
    np.testing.assert_allclose(arrays2["test_scores"], arrays["test_scores"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        arrays2["calibration_scores"], arrays["calibration_scores"], rtol=0, atol=1e-12
    )
    assert arrays2["test_labels"].sum() == 0
    payload2 = json.loads((out2 / "idqs_comparison.json").read_text(encoding="utf-8"))
    assert payload2["protocol"]["test_attack_windows"] == 0
    assert summary["protocol"]["test_attack_windows"] > 0
