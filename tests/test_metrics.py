from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from entropycast.metrics import (
    binary_episodes,
    bootstrap_window_metrics,
    confusion_metrics,
    evaluate_detection,
    regression_metrics,
)


def test_regression_metrics_exact_values():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 5.0])
    m = regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(0.25)
    assert m["rmse"] == pytest.approx(0.5)
    assert m["r2"] == pytest.approx(0.8)
    assert m["nmae"] == pytest.approx(0.25 / np.std(y_true))


def test_binary_episodes_merges_gaps():
    mask = np.array([False, True, True, False, True, False, False, True, True], dtype=bool)
    assert binary_episodes(mask, max_gap=0) == [(1, 2), (4, 4), (7, 8)]
    assert binary_episodes(mask, max_gap=1) == [(1, 4), (7, 8)]
    assert binary_episodes(mask, max_gap=3) == [(1, 8)]
    assert binary_episodes(np.zeros(5, dtype=bool)) == []


def test_confusion_metrics_known_values():
    labels = np.array([0, 0, 1, 1, 1, 0], dtype=bool)
    active = np.array([1, 0, 1, 0, 1, 1], dtype=bool)
    m = confusion_metrics(labels, active)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert m["fpr"] == pytest.approx(2 / 3)


def test_evaluate_detection_episode_recall_delay_and_false_alarms_per_hour():
    n = 720  # two hours of 10 s windows
    labels = np.zeros(n, dtype=bool)
    labels[100:120] = True  # first attack, 20 windows = 200 s
    labels[400:430] = True  # second attack
    alarm = np.zeros(n, dtype=bool)
    alarm[104] = True  # delay 4 windows = 40 s in the first episode
    alarm[400] = True  # delay 0 in the second episode
    alarm[50] = True   # false alarm trigger
    alarm[52] = True   # same false-alarm cluster (gap <= 5)
    alarm[600] = True  # separate false alarm episode
    ts = pd.date_range("2017-07-07 08:00:00", periods=n, freq="10s")
    risk = labels.astype(float) * 5 + 0.1  # perfectly separable
    m = evaluate_detection(
        labels, alarm, timestamps=ts, window_seconds=10.0, risk_score=risk,
        hold_windows=5, episode_gap_windows=2, alarm_merge_gap_windows=5,
    )
    assert m["attack_episodes"] == 2
    assert m["detected_attack_episodes"] == 2
    assert m["episode_recall"] == 1.0
    assert m["delay_windows_mean"] == pytest.approx(2.0)
    assert m["delay_windows_median"] == pytest.approx(2.0)
    assert m["delay_seconds_mean"] == pytest.approx(20.0)
    assert m["delays_windows"] == [4, 0]
    assert m["false_alarm_episodes"] == 2  # [50,52] cluster plus 600
    assert m["duration_hours"] == pytest.approx(2.0)
    assert m["false_alarms_per_hour"] == pytest.approx(1.0)
    assert m["alarm_triggers"] == 5
    assert m["true_alarm_triggers"] == 2
    assert m["false_alarm_triggers"] == 3
    assert m["score_pr_auc"] == pytest.approx(1.0)
    assert m["score_roc_auc"] == pytest.approx(1.0)
    # Operational alarm state holds 5 windows from each trigger.
    # Triggers at 104 and 400 each hold for 5 windows inside attack episodes.
    assert m["tp"] == 10
    assert m["fp"] == 12  # 7 windows in false cluster [50..56] + 5 at [600..604]
    assert 0.0 <= m["precision"] <= 1.0 and 0.0 <= m["recall"] <= 1.0


def test_evaluate_detection_no_attacks_gives_nan_recall_and_auc():
    labels = np.zeros(30, dtype=bool)
    alarm = np.zeros(30, dtype=bool)
    alarm[5] = True
    m = evaluate_detection(labels, alarm, window_seconds=10.0, hold_windows=2, risk_score=np.arange(30.0))
    assert np.isnan(m["episode_recall"])
    assert np.isnan(m["score_pr_auc"])
    assert m["false_alarm_episodes"] == 1
    assert np.isfinite(m["fpr"])


def test_bootstrap_window_metrics_percentile_bounds():
    labels = np.zeros(120, dtype=bool)
    labels[40:60] = True
    active = np.zeros(120, dtype=bool)
    active[45:55] = True
    active[5] = True
    out = bootstrap_window_metrics(labels, active, n_boot=50, block_size=5, seed=1)
    for key in ("precision", "recall", "f1", "fpr"):
        assert key in out
        assert 0.0 <= out[key]["ci_low"] <= out[key]["ci_high"] <= 1.0
        assert out[key]["estimate"] == pytest.approx(confusion_metrics(labels, active)[key])
