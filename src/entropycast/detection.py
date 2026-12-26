"""Sequential two-sided CUSUM detection with hard-threshold calibration.

The detector consumes only the benign-calibrated nonconformity score of the
one-step-ahead forecast.  Its decision threshold is calibrated by simulating
CUSUM streams from block-bootstrapped calibration scores, targeting a chosen
false-alarm rate per hour.  An optional gated variant adapts the score baseline
during quiet periods; the gate closes around alarms and elevated statistics so
that an attack cannot be absorbed into the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calibration import moving_block_sample


def robust_center_scale(scores: np.ndarray, floor: float = 1e-6) -> tuple[float, float]:
    """Median and MAD-based scale of a score series."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be finite and non-empty")
    loc = float(np.median(values))
    mad = float(np.median(np.abs(values - loc)))
    scale = 1.4826 * mad
    if scale <= floor:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale <= floor:
        scale = floor
    return loc, float(scale)


@dataclass
class CUSUMCalibration:
    location_: float
    scale_: float
    threshold_: float
    kappa_: float
    target_false_alarms_per_hour_: float | None
    window_seconds_: float
    calibration_stream_hours_: float
    calibration_streams_: int
    threshold_method_: str
    calibration_maxima_: np.ndarray | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "location": self.location_,
            "scale": self.scale_,
            "threshold": self.threshold_,
            "kappa": self.kappa_,
            "target_false_alarms_per_hour": self.target_false_alarms_per_hour_,
            "window_seconds": self.window_seconds_,
            "calibration_stream_hours": self.calibration_stream_hours_,
            "calibration_streams": self.calibration_streams_,
            "threshold_method": self.threshold_method_,
        }
        if self.calibration_maxima_ is not None:
            out["calibration_maxima_p50"] = float(np.median(self.calibration_maxima_))
            out["calibration_maxima_p95"] = float(np.quantile(self.calibration_maxima_, 0.95))
        return out


def simulate_cusum_maxima(
    scores: np.ndarray,
    location: float,
    scale: float,
    kappa: float,
    sim_length: int,
    n_streams: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Maximum two-sided CUSUM statistic in each block-bootstrapped stream.

    The streams are generated in parallel across ``n_streams`` rows.  The
    statistic is not reset during a simulated stream, so the maximum equals the
    first-passage level; the threshold is the quantile of those maxima chosen so
    that the Poisson expected number of first passages per hour matches the
    configured false-alarm rate.
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if sim_length < 1 or n_streams < 1:
        raise ValueError("sim_length and n_streams must be positive")
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    streams = np.stack(
        [moving_block_sample(values, sim_length, block_size, rng) for _ in range(n_streams)],
        axis=0,
    )
    up = np.zeros(n_streams, dtype=np.float64)
    low = np.zeros(n_streams, dtype=np.float64)
    maxima = np.zeros(n_streams, dtype=np.float64)
    upper_ref = location + kappa * scale
    lower_ref = location - kappa * scale
    for t in range(sim_length):
        s = streams[:, t]
        up = np.maximum(0.0, up + (s - upper_ref))
        low = np.maximum(0.0, low + (lower_ref - s))
        maxima = np.maximum(maxima, np.maximum(up, low))
    return maxima


def calibrate_cusum(
    scores: np.ndarray,
    window_seconds: float,
    kappa: float,
    target_false_alarms_per_hour: float | None = 0.5,
    calibration_sim_length: int = 360,
    calibration_sim_streams: int = 200,
    block_size: int = 10,
    seed: int = 2025,
    threshold_override: float | None = None,
) -> CUSUMCalibration:
    """Fit the benign score baseline and CUSUM decision threshold."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    loc, scale = robust_center_scale(values)
    stream_hours = float(calibration_sim_length) * float(window_seconds) / 3600.0

    if threshold_override is not None:
        if threshold_override <= 0:
            raise ValueError("threshold_override must be positive")
        return CUSUMCalibration(
            location_=loc,
            scale_=scale,
            threshold_=float(threshold_override),
            kappa_=float(kappa),
            target_false_alarms_per_hour_=target_false_alarms_per_hour,
            window_seconds_=float(window_seconds),
            calibration_stream_hours_=stream_hours,
            calibration_streams_=0,
            threshold_method_="override",
        )

    if target_false_alarms_per_hour is None or target_false_alarms_per_hour <= 0:
        raise ValueError(
            "target_false_alarms_per_hour must be positive unless threshold_override is provided"
        )
    if calibration_sim_streams < 20:
        raise ValueError("calibration_sim_streams must be at least 20 for a stable threshold")

    rng = np.random.default_rng(seed)
    maxima = simulate_cusum_maxima(
        values,
        loc,
        scale,
        kappa,
        sim_length=calibration_sim_length,
        n_streams=calibration_sim_streams,
        block_size=block_size,
        rng=rng,
    )
    # Expected number of first passages in one simulated stream under a Poisson
    # alarm process with the target rate; convert to at-least-one probability.
    expected = float(target_false_alarms_per_hour) * stream_hours
    p_alarm = float(-np.expm1(-expected))
    p_alarm = min(max(p_alarm, 1.0 / calibration_sim_streams), 1.0 - 1e-9)
    threshold = float(np.quantile(maxima, 1.0 - p_alarm, method="higher"))
    return CUSUMCalibration(
        location_=loc,
        scale_=scale,
        threshold_=threshold,
        kappa_=float(kappa),
        target_false_alarms_per_hour_=float(target_false_alarms_per_hour),
        window_seconds_=float(window_seconds),
        calibration_stream_hours_=stream_hours,
        calibration_streams_=int(calibration_sim_streams),
        threshold_method_="block_bootstrap_poisson",
        calibration_maxima_=maxima,
    )


@dataclass
class AlarmAttribution:
    index: int
    side: str
    top_channel: str | None
    top_weight: float
    mean_weight: float
    weights: list[float] = field(default_factory=list)


@dataclass
class DetectionResult:
    alarm: np.ndarray
    statistic: np.ndarray
    raw_statistic: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    threshold: float
    reference_location: np.ndarray
    reference_scale: np.ndarray
    attributions: list[AlarmAttribution]
    adaptive: bool
    gate_open: np.ndarray


class CUSUMDetector:
    """Two-sided CUSUM on the one-step multivariate nonconformity score."""

    def __init__(
        self,
        calibration: CUSUMCalibration,
        channels: list[str] | tuple[str, ...] = (),
        adaptive: bool = False,
        adaptive_gamma: float = 0.02,
        adaptive_gate_hold_windows: int = 20,
        adaptive_state_fraction: float = 0.25,
        adaptive_min_scale_fraction: float = 0.1,
        attribution_windows: int = 5,
    ) -> None:
        if not 0.0 <= adaptive_gamma <= 1.0:
            raise ValueError("adaptive_gamma must be in [0, 1]")
        if adaptive_gate_hold_windows < 0:
            raise ValueError("adaptive_gate_hold_windows must be non-negative")
        if not 0.0 <= adaptive_state_fraction <= 1.0:
            raise ValueError("adaptive_state_fraction must be in [0, 1]")
        if adaptive_min_scale_fraction < 0:
            raise ValueError("adaptive_min_scale_fraction must be non-negative")
        if attribution_windows < 1:
            raise ValueError("attribution_windows must be positive")
        self.calibration = calibration
        self.channels = list(channels)
        self.adaptive = bool(adaptive)
        self.adaptive_gamma = float(adaptive_gamma)
        self.adaptive_gate_hold_windows = int(adaptive_gate_hold_windows)
        self.adaptive_state_fraction = float(adaptive_state_fraction)
        self.adaptive_min_scale_fraction = float(adaptive_min_scale_fraction)
        self.attribution_windows = int(attribution_windows)

    def _attribute(
        self,
        t: int,
        side: str,
        channel_scores: np.ndarray | None,
    ) -> AlarmAttribution:
        if channel_scores is None or not self.channels:
            return AlarmAttribution(index=t, side=side, top_channel=None, top_weight=0.0, mean_weight=0.0)
        start = max(0, t - self.attribution_windows + 1)
        weights = np.asarray(channel_scores[start:t + 1], dtype=np.float64).mean(axis=0)
        top = int(np.argmax(weights))
        return AlarmAttribution(
            index=int(t),
            side=side,
            top_channel=self.channels[top],
            top_weight=float(weights[top]),
            mean_weight=float(weights.mean()),
            weights=[float(w) for w in weights],
        )

    def run(
        self,
        scores: np.ndarray,
        channel_scores: np.ndarray | None = None,
    ) -> DetectionResult:
        """Run the detector sequentially over a score series.

        ``scores`` has shape (N,) and is the horizon-0 joint nonconformity
        score.  ``channel_scores`` optionally has shape (N, C) and supplies the
        normalised channel residuals used only for post-alarm attribution.
        """
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        if s.size == 0 or not np.isfinite(s).all():
            raise ValueError("scores must be finite and non-empty")
        if channel_scores is not None:
            channel_scores = np.asarray(channel_scores, dtype=np.float64)
            if channel_scores.shape != (len(s), len(self.channels)):
                raise ValueError("channel_scores must have shape (len(scores), len(channels))")

        cal = self.calibration
        upper_ref = cal.location_ + cal.kappa_ * cal.scale_
        lower_ref = cal.location_ - cal.kappa_ * cal.scale_
        up = 0.0
        low = 0.0
        threshold = float(cal.threshold_)
        location = float(cal.location_)
        variance = float(cal.scale_) ** 2
        initial_scale = float(cal.scale_)
        min_scale = self.adaptive_min_scale_fraction * initial_scale
        gate_limit = self.adaptive_state_fraction * threshold
        quiet_steps = 0

        alarm = np.zeros(len(s), dtype=bool)
        statistic = np.zeros(len(s), dtype=np.float64)
        raw_statistic = np.zeros(len(s), dtype=np.float64)
        upper_path = np.zeros(len(s), dtype=np.float64)
        lower_path = np.zeros(len(s), dtype=np.float64)
        location_path = np.full(len(s), location, dtype=np.float64)
        scale_path = np.full(len(s), initial_scale, dtype=np.float64)
        gate_open = np.zeros(len(s), dtype=bool)
        attributions: list[AlarmAttribution] = []

        for t in range(len(s)):
            value = float(s[t])
            upper_ref = location + cal.kappa_ * float(np.sqrt(variance))
            lower_ref = location - cal.kappa_ * float(np.sqrt(variance))
            up = max(0.0, up + (value - upper_ref))
            low = max(0.0, low + (lower_ref - value))
            state = max(up, low)
            raw_statistic[t] = state
            upper_path[t] = up
            lower_path[t] = low

            if state > threshold:
                side = "high" if up >= low else "low"
                alarm[t] = True
                attributions.append(self._attribute(t, side, channel_scores))
                statistic[t] = state
                # The alarm resets both one-sided statistics.  The reference
                # baseline is not updated on an alarm.
                up = 0.0
                low = 0.0
                quiet_steps = 0
            else:
                statistic[t] = state
                if self.adaptive:
                    if state <= gate_limit:
                        quiet_steps += 1
                    else:
                        quiet_steps = 0
                    if quiet_steps >= self.adaptive_gate_hold_windows and self.adaptive_gate_hold_windows > 0:
                        gate_open[t] = True
                        gamma = self.adaptive_gamma
                        new_location = (1.0 - gamma) * location + gamma * value
                        new_variance = (1.0 - gamma) * variance + gamma * (value - new_location) ** 2
                        if new_variance < min_scale ** 2:
                            new_variance = min_scale ** 2
                        location = new_location
                        variance = new_variance

            location_path[t] = location
            scale_path[t] = float(np.sqrt(variance))

        return DetectionResult(
            alarm=alarm,
            statistic=statistic,
            raw_statistic=raw_statistic,
            upper=upper_path,
            lower=lower_path,
            threshold=threshold,
            reference_location=location_path,
            reference_scale=scale_path,
            attributions=attributions,
            adaptive=self.adaptive,
            gate_open=gate_open,
        )


def alarm_active_mask(alarm: np.ndarray, hold_windows: int = 5) -> np.ndarray:
    """Each alarm trigger keeps the operational alarm state active for ``hold`` windows."""
    alarm = np.asarray(alarm, dtype=bool)
    if hold_windows < 1:
        raise ValueError("hold_windows must be >= 1")
    active = np.zeros(len(alarm), dtype=bool)
    last_trigger = -10**9
    for t, flag in enumerate(alarm):
        if flag:
            last_trigger = t
        if t - last_trigger < hold_windows:
            active[t] = True
    return active
