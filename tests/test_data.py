from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from entropycast.data import (
    ChannelScaler,
    DataError,
    DataFileResolver,
    SequenceSet,
    build_segment_windows,
    compute_window_table,
    load_flows,
    make_sequences,
    pool_sequences,
    shannon_entropy,
    subset_sequence_channels,
)
from entropycast.config import DatasetConfig, SegmentConfig, SourceConfig


def test_shannon_entropy_known_values():
    assert shannon_entropy(pd.Series(["a", "b", "c", "d"])) == pytest.approx(2.0)
    assert shannon_entropy(pd.Series(["a", "a", "a"])) == pytest.approx(0.0)
    assert np.isnan(shannon_entropy(pd.Series([None, None], dtype="object")))
    # Binary distribution (3/4, 1/4): H = 0.811278...
    assert shannon_entropy(pd.Series(["a", "a", "a", "b"])) == pytest.approx(0.811278, rel=1e-5)


def test_load_flows_preserves_labels_and_aligns_columns(tmp_path):
    path = tmp_path / "flows.csv"
    pd.DataFrame({
        "Flow Timestamp": ["2017-07-07 08:00:00", "2017-07-07 08:00:01", "bad"],
        "Source IP": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
        "Destination IP": ["192.168.1.1", "192.168.1.2", "192.168.1.3"],
        "Source Port": ["1234", "1235", "1236"],
        "Destination Port": ["80", "443", "22"],
        "Label": ["BENIGN", "DDoS_LOIT", "Benign"],
    }).to_csv(path, index=False)
    flows = load_flows(path)
    assert list(flows.columns) == ["timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "is_attack", "attack_type"]
    assert len(flows) == 2  # invalid timestamp dropped
    assert flows["is_attack"].tolist() == [False, True]
    assert flows["attack_type"].tolist() == ["benign", "DDoS_LOIT"]


def test_load_flows_rejects_metadata_poor_file(tmp_path):
    path = tmp_path / "no_metadata.csv"
    pd.DataFrame({
        "Destination Port": [80], "Flow Duration": [12], "Label": ["Benign"],
    }).to_csv(path, index=False)
    with pytest.raises(DataError, match="missing required columns"):
        load_flows(path)


def test_window_table_regular_grid_forward_fill_and_attack_flags():
    flows = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2017-07-07 08:00:00", "2017-07-07 08:00:01", "2017-07-07 08:00:02",
            "2017-07-07 08:00:31",
        ]),
        "src_ip": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.8"],
        "dst_ip": ["192.168.1.1"] * 4,
        "src_port": [1, 2, 3, 5],
        "dst_port": [80, 80, 443, 22],
        "is_attack": [False, False, True, False],
        "attack_type": ["benign", "benign", "DDoS_LOIT", "benign"],
    })
    table = compute_window_table(
        flows, window="10s", channels=["src_ip", "dst_ip", "src_port", "dst_port", "src_dst_pair"],
        grid_start="2017-07-07 08:00:00", grid_end="2017-07-07 08:00:40", max_forward_fill=1,
    )
    assert len(table) == 4
    # Window 08:00:10..20 is empty and is forward-filled from 08:00:00.
    assert not table.loc[1, "observed"]
    assert table.loc[1, "flow_count"] == 0
    assert table.loc[1, "imputed"]
    assert table.loc[1, "src_ip"] == pytest.approx(table.loc[0, "src_ip"])
    assert not table.loc[1, "is_attack"]
    # 08:00:20..30 is empty beyond the ffill limit: NaN, not imputed.
    assert np.isnan(table.loc[2, "src_ip"])
    assert not table.loc[2, "imputed"]
    # Window 08:00:30..40 has a single benign flow and is observed.
    assert table.loc[3, "flow_count"] == 1
    assert table.loc[3, "observed"]
    assert not table.loc[3, "is_attack"]
    assert table.loc[3, "src_ip"] == pytest.approx(0.0)
    # Attack window at 08:00:00 flagged; benign at 08:00:10.
    assert bool(table.loc[0, "is_attack"])
    assert table.loc[0, "attack_type"] == "DDoS_LOIT"
    assert table.loc[0, "attack_fraction"] == pytest.approx(1 / 3)
    # Constant destination IP => zero entropy.
    assert table.loc[0, "dst_ip"] == pytest.approx(0.0)
    # Two distinct source IPs with counts (2,1): H = 0.9182958 bits.
    assert table.loc[0, "src_ip"] == pytest.approx(0.9182958, rel=1e-5)


def test_make_sequences_alignment_and_no_future_information():
    n_windows = 8
    features = np.arange(n_windows * 2, dtype=float).reshape(n_windows, 2)
    table = pd.DataFrame({
        "timestamp": pd.date_range("2017-07-07 08:00:00", periods=n_windows, freq="10s"),
        "is_attack": [False] * 5 + [True] * 2 + [False],
        "attack_type": ["benign"] * 5 + ["DDoS"] * 2 + ["benign"],
    })
    seq = make_sequences(features, table, seq_len=3, horizon=2)
    assert len(seq) == n_windows - 3 - 2 + 1
    for i in range(len(seq)):
        np.testing.assert_allclose(seq.X[i], features[i:i + 3])
        np.testing.assert_allclose(seq.Y[i], features[i + 3:i + 5])
    assert seq.target_index.tolist() == list(range(3, 7))
    assert seq.labels[2].tolist() == [True, True]
    assert seq.timestamps[0] == pd.Timestamp("2017-07-07 08:00:30")

    # Changing a future value cannot alter any past input window.
    changed = features.copy()
    changed[-1] += 1000.0
    seq2 = make_sequences(changed, table, seq_len=3, horizon=2)
    np.testing.assert_allclose(seq.X[0], seq2.X[0])
    np.testing.assert_allclose(seq.X[1], seq2.X[1])


def test_make_sequences_drops_non_finite_windows_and_reports_errors():
    features = np.arange(20, dtype=float).reshape(10, 2)
    features[5, 0] = np.nan
    table = pd.DataFrame({
        "timestamp": pd.date_range("2017-07-07 08:00:00", periods=10, freq="10s"),
        "is_attack": [False] * 10,
        "attack_type": ["benign"] * 10,
    })
    seq = make_sequences(features, table, seq_len=2, horizon=2)
    # Any sequence whose input or target includes window 5 is dropped.
    for idx in range(len(seq)):
        assert 5 not in range(seq.target_index[idx] - 2, seq.target_index[idx] + 2)
    with pytest.raises(DataError):
        make_sequences(np.full((10, 1), np.nan), table, seq_len=2, horizon=2)


def test_channel_scaler_roundtrip_and_no_test_fit():
    train = np.array([[[1.0, 10.0], [2.0, 20.0]], [[3.0, 30.0], [4.0, 40.0]]])
    scaler = ChannelScaler.fit([train], ["a", "b"])
    np.testing.assert_allclose(scaler.mean_, [2.5, 25.0])
    test = np.array([[[100.0, -100.0]]])
    transformed = scaler.transform(test)
    assert transformed[0, 0, 0] > 10  # test outliers do not change the training scaler
    np.testing.assert_allclose(scaler.inverse_transform(transformed), test)


def test_file_resolver_searches_nested_roots_and_pools_sequences(tmp_path):
    nested = tmp_path / "dataset" / "deep" / "flows.csv"
    nested.parent.mkdir(parents=True)
    nested.write_text("x")
    resolver = DataFileResolver([tmp_path / "missing", tmp_path])
    assert resolver.resolve("flows.csv") == nested.resolve()

    features = np.arange(30, dtype=float).reshape(15, 2)
    table = pd.DataFrame({
        "timestamp": pd.date_range("2017-07-07 08:00:00", periods=15, freq="10s"),
        "is_attack": [False] * 15,
        "attack_type": ["benign"] * 15,
    })
    a = make_sequences(features, table, 2, 2)
    b = make_sequences(features + 100, table, 2, 2)
    pooled = pool_sequences([a, b])
    assert len(pooled) == len(a) + len(b)
    sub = subset_sequence_channels(pooled, [1])
    assert sub.X.shape[1:] == (2, 1)
    assert sub.Y.shape[1:] == (2, 1)


def test_build_segment_windows_uses_declared_grid(tmp_path):
    from conftest import write_synthetic_flows

    path = write_synthetic_flows(
        tmp_path / "synthetic.csv",
        attack_ranges=(("2017-07-07 08:08:00", "2017-07-07 08:08:35"),),
    )
    dataset = DatasetConfig(
        name="synthetic", window="5s", channels=["src_ip", "dst_ip"],
        train=[SegmentConfig(sources=[SourceConfig(path=path.name, start="2017-07-07 08:00:00", end="2017-07-07 08:02:30")])],
        validation=[SegmentConfig(sources=[SourceConfig(path=path.name, start="2017-07-07 08:03:00", end="2017-07-07 08:04:00")])],
        calibration=[SegmentConfig(sources=[SourceConfig(path=path.name, start="2017-07-07 08:04:30", end="2017-07-07 08:06:00")])],
        test=[SegmentConfig(sources=[SourceConfig(path=path.name, start="2017-07-07 08:06:30", end="2017-07-07 08:10:00")])],
    )
    resolver = DataFileResolver([tmp_path])
    table = build_segment_windows(dataset.train[0], dataset, resolver)
    assert len(table) == 30  # 150 s / 5 s
    assert not table["is_attack"].any()
    test_table = build_segment_windows(dataset.test[0], dataset, resolver)
    assert len(test_table) == 42
    assert test_table["is_attack"].sum() == 7  # 35 s / 5 s
    assert test_table["flow_count"].min() > 0
