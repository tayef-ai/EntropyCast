from __future__ import annotations

import numpy as np
import pytest

from entropycast.calibration import (
    ResidualCalibrator,
    block_conformal_threshold,
    conformal_rank_threshold,
    moving_block_indices,
    moving_block_sample,
)
from entropycast.detection import (
    CUSUMDetector,
    alarm_active_mask,
    calibrate_cusum,
    robust_center_scale,
    simulate_cusum_maxima,
)


def test_moving_block_sample_shape_and_dependence():
    values = np.arange(100, dtype=float)
    rng = np.random.default_rng(0)
    idx = moving_block_indices(100, 37, 10, rng)
    assert len(idx) == 37
    assert idx.min() >= 0 and idx.max() < 100
    # A block of consecutive values (with wrap-around) should appear.
    diffs = np.diff(idx) % 100
    assert (diffs == 1).mean() > 0.6
    sample = moving_block_sample(values, 37, 10, rng)
    assert sample.shape == (37,)


def test_residual_calibrator_scales_channels_and_takes_joint_max():
    rng = np.random.default_rng(0)
    residuals = rng.normal(size=(500, 3, 2))
    residuals[:, :, 1] *= 100.0
    cal = ResidualCalibrator.fit(
        residuals, channels=["small", "large"], channel_quantile=0.9, block_size=10,
    )
    assert cal.q_.shape == (3, 2)
    assert cal.q_[0, 1] > 50 * cal.q_[0, 0]
    normalized = cal.normalized_residuals(residuals)
    assert normalized.shape == residuals.shape
    scores = cal.scores(residuals)
    assert scores.shape == (500, 3)
    np.testing.assert_allclose(scores, normalized.max(axis=2))
    channel_scores = cal.channel_scores_at(residuals, horizon=0)
    assert channel_scores.shape == (500, 2)
    np.testing.assert_allclose(channel_scores.max(axis=1), scores[:, 0])
    # rescaling by local residual should normalize channels onto comparable scales
    assert abs(np.median(normalized[:, 0, 0]) - np.median(normalized[:, 0, 1])) < 0.3
    with pytest.raises(ValueError):
        cal.scores(residuals[:, :2, :])


def test_conformal_thresholds_and_small_sample_infinity():
    scores = np.arange(1, 21, dtype=float)
    thr = conformal_rank_threshold(scores, alpha=0.1)
    assert thr == pytest.approx(19.0)  # rank ceil(21*0.9)=19 => 19th smallest = 19
    assert np.isinf(conformal_rank_threshold(scores[:5], alpha=0.01))
    rng = np.random.default_rng(3)
    block_thr = block_conformal_threshold(scores, alpha=0.1, block_size=4, rng=rng, n_boot=50)
    assert 15.0 < block_thr <= 20.0


def test_robust_center_scale_and_cusum_calibration_reproducibility():
    rng = np.random.default_rng(0)
    cal_scores = rng.gamma(shape=9.0, scale=0.1, size=360)
    loc, scale = robust_center_scale(cal_scores)
    assert 0.7 < loc < 1.1 and scale > 0
    k1 = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.5,
        calibration_sim_length=60, calibration_sim_streams=50, block_size=10, seed=42,
    )
    k2 = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.5,
        calibration_sim_length=60, calibration_sim_streams=50, block_size=10, seed=42,
    )
    assert k1.threshold_ == k2.threshold_
    assert k1.threshold_ > 0
    assert k1.location_ == pytest.approx(loc)
    assert k1.scale_ == pytest.approx(scale)
    assert k1.threshold_method_ == "block_bootstrap_poisson"
    # A stricter false-alarm target requires a higher threshold.
    strict = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.05,
        calibration_sim_length=60, calibration_sim_streams=50, block_size=10, seed=42,
    )
    assert strict.threshold_ >= k1.threshold_
    override = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.5,
        threshold_override=3.0,
    )
    assert override.threshold_ == 3.0 and override.threshold_method_ == "override"


def test_simulate_cusum_maxima_shapes_and_positive():
    rng = np.random.default_rng(0)
    scores = rng.normal(1.0, 0.1, size=100)
    maxima = simulate_cusum_maxima(scores, 1.0, 0.1, 0.5, 50, 30, 10, rng)
    assert maxima.shape == (30,)
    assert (maxima >= 0).all()
    assert maxima.max() > 0


def test_cusum_detector_detects_sustained_high_side_and_attributes_channel():
    rng = np.random.default_rng(0)
    cal_scores = rng.normal(1.0, 0.05, size=400)
    cal = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.1,
        calibration_sim_length=100, calibration_sim_streams=100, block_size=10, seed=5,
    )
    benign = rng.normal(1.0, 0.05, size=80)
    attack = np.full(20, 8.0)
    scores = np.concatenate([benign, attack, benign])
    channel_scores = np.column_stack([
        np.concatenate([benign, rng.normal(1.0, 0.1, 20), benign]),
        np.concatenate([benign, np.full(20, 9.0), benign]),
    ])
    detector = CUSUMDetector(cal, channels=["src_ip", "dst_ip"], adaptive=False)
    result = detector.run(scores, channel_scores)
    assert result.threshold == cal.threshold_
    assert result.alarm.any()
    first = int(np.flatnonzero(result.alarm)[0])
    assert 80 <= first < 100  # detected during the attack
    # Reset after an alarm means the next statistic cannot jump above threshold immediately.
    assert result.statistic[first] > cal.threshold_
    assert result.upper[first] > cal.threshold_
    assert result.attributions[0].top_channel == "src_ip" or result.attributions[0].top_channel == "dst_ip"
    # Weight attribution should select the strongly shifted channel.
    att = [a for a in result.attributions if 80 <= a.index < 100]
    assert att and att[0].top_channel == "dst_ip"


def test_cusum_detector_lower_side_triggers_on_sustained_low_scores():
    cal = calibrate_cusum(
        np.full(200, 1.0) + np.linspace(-0.01, 0.01, 200),
        window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=1.0,
        calibration_sim_length=60, calibration_sim_streams=40, block_size=5, seed=1,
    )
    # Use a larger override so benign noise does not trigger, while the
    # sustained low-score arm still crosses the threshold during the attack.
    cal.threshold_ = 5.0
    scores = np.concatenate([np.ones(10), np.full(15, 0.1), np.ones(10)])
    result = CUSUMDetector(cal).run(scores)
    assert result.alarm.any()
    idx = int(np.flatnonzero(result.alarm)[0])
    assert 10 <= idx < 25
    assert result.lower[idx] >= result.upper[idx]


def test_gated_adaptive_detector_adapts_when_quiet_and_freezes_around_attack():
    rng = np.random.default_rng(0)
    cal_scores = rng.normal(1.0, 0.05, size=300)
    cal = calibrate_cusum(
        cal_scores, window_seconds=10.0, kappa=0.5, target_false_alarms_per_hour=0.05,
        calibration_sim_length=80, calibration_sim_streams=80, block_size=10, seed=9,
    )
    cal.threshold_ *= 2.0  # make a clean controlled test
    quiet = np.linspace(1.0, 1.6, 60)
    high = np.full(30, 9.0)
    scores = np.concatenate([quiet, high, np.full(40, 1.0)])
    channel_scores = np.column_stack([scores, scores])
    detector = CUSUMDetector(
        cal, channels=["a", "b"], adaptive=True, adaptive_gamma=0.2,
        adaptive_gate_hold_windows=5, adaptive_state_fraction=0.25,
    )
    result = detector.run(scores, channel_scores)
    assert result.adaptive
    # No adaptation during the initial hold period, then adaptation during the quiet drift.
    assert result.reference_location[0] == pytest.approx(cal.location_)
    assert result.reference_location[59] > result.reference_location[10]
    assert result.gate_open[3] == False  # hold not yet satisfied
    assert result.gate_open[5:60].any()
    # During the high-score attack the gate must be closed and the baseline frozen.
    assert not result.gate_open[60:90].any()
    assert result.reference_location[85] == pytest.approx(result.reference_location[59])
    assert result.alarm.any()
    # Once quiet returns after the attack, the gate must not open instantly.
    assert not result.gate_open[90:94].any()
    # Scale is clipped to a positive floor.
    assert (result.reference_scale > 0).all()


def test_fixed_detector_never_adapts():
    cal = calibrate_cusum(
        np.full(100, 1.0) + np.linspace(0, 0.05, 100), window_seconds=10.0, kappa=0.5,
        target_false_alarms_per_hour=0.1, calibration_sim_length=50,
        calibration_sim_streams=30, block_size=5, seed=2,
    )
    result = CUSUMDetector(cal, adaptive=False).run(np.linspace(1.0, 3.0, 80))
    assert np.allclose(result.reference_location, cal.location_)
    assert np.allclose(result.reference_scale, cal.scale_)
    assert not result.gate_open.any()


def test_alarm_active_mask_forward_hold():
    alarm = np.zeros(10, dtype=bool)
    alarm[[2, 7]] = True
    active = alarm_active_mask(alarm, hold_windows=3)
    assert active.tolist() == [False, False, True, True, True, False, False, True, True, True]
    with pytest.raises(ValueError):
        alarm_active_mask(alarm, hold_windows=0)
