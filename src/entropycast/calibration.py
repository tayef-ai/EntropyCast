"""Benign-block calibration of multivariate forecast residuals and CUSUM alarms.

Every quantity that controls detection (channel scales, nonconformity
thresholds, CUSUM baseline and decision threshold) is fitted on the calibration
split only.  Attack labels are never passed to this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _validate_residuals(residuals: np.ndarray) -> np.ndarray:
    arr = np.asarray(residuals, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("residuals must have shape (samples, horizon, channels)")
    if arr.shape[0] == 0:
        raise ValueError("residuals must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError("residuals contain non-finite values")
    return arr


def moving_block_indices(
    n: int,
    length: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Indices for one moving-block bootstrap sample with possible wrap-around.

    Blocks start uniformly in ``[0, n)`` and wrap cyclically, which avoids
    discarding the ends of a short calibration series.
    """
    if n < 1 or length < 1 or block_size < 1:
        raise ValueError("n, length and block_size must be positive")
    block_size = int(min(block_size, n))
    n_blocks = int(np.ceil(length / block_size))
    starts = rng.integers(0, n, size=n_blocks)
    offsets = np.arange(block_size)[None, :]
    idx = (starts[:, None] + offsets).reshape(-1) % n
    return idx[:length]


def moving_block_sample(
    values: np.ndarray,
    length: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    idx = moving_block_indices(len(values), length, block_size, rng)
    return np.asarray(values)[idx]


@dataclass
class ResidualCalibrator:
    """Per-horizon, per-channel residual scaling and joint nonconformity score.

    ``q_[h, c]`` is a high quantile of absolute calibration residuals.  The
    normalised residual for channel ``c`` is ``|r| / q_[h, c]``; the joint score
    is the maximum over channels.  Dividing by a per-channel quantile prevents
    high-entropy channels (for example destination IP) from dominating the
    maximum simply because their raw residual scale is larger.
    """

    q_: np.ndarray
    block_size: int = 10
    channel_quantile: float = 0.95
    min_scale: float = 1e-6
    channels: tuple[str, ...] = ()
    horizon: int = 0

    @classmethod
    def fit(
        cls,
        residuals: np.ndarray,
        channels: list[str] | tuple[str, ...] = (),
        channel_quantile: float = 0.95,
        block_size: int = 10,
        min_scale: float = 1e-6,
    ) -> "ResidualCalibrator":
        arr = _validate_residuals(residuals)
        if not 0.0 < channel_quantile <= 1.0:
            raise ValueError("channel_quantile must be in (0, 1]")
        q = np.quantile(np.abs(arr), channel_quantile, axis=0)
        q = np.maximum(q, min_scale)
        return cls(
            q_=q,
            block_size=int(block_size),
            channel_quantile=float(channel_quantile),
            min_scale=float(min_scale),
            channels=tuple(channels),
            horizon=int(arr.shape[1]),
        )

    def normalized_residuals(self, residuals: np.ndarray) -> np.ndarray:
        arr = _validate_residuals(residuals)
        if arr.shape[1:] != self.q_.shape:
            raise ValueError(
                f"Residual shape {arr.shape[1:]} does not match calibrated shape {self.q_.shape}"
            )
        return np.abs(arr) / self.q_[None, :, :]

    def scores(self, residuals: np.ndarray) -> np.ndarray:
        """Joint nonconformity score per sample and horizon, shape (N, H)."""
        return self.normalized_residuals(residuals).max(axis=2)

    def channel_scores_at(self, residuals: np.ndarray, horizon: int = 0) -> np.ndarray:
        """Normalised absolute residuals at one horizon, shape (N, C)."""
        return self.normalized_residuals(residuals)[:, horizon, :]

    def score_at(self, residuals: np.ndarray, horizon: int = 0) -> np.ndarray:
        return self.channel_scores_at(residuals, horizon=horizon).max(axis=1)


def conformal_rank_threshold(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal threshold for i.i.d. scores.

    Returns ``+inf`` when the calibration set is too small to certify the
    requested ``1 - alpha`` level.  This is provided as an i.i.d. reference;
    the sequential detector uses block-bootstrap thresholds instead because
    forecast residuals are serially dependent.
    """
    values = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    n = len(values)
    if n == 0:
        raise ValueError("scores must be non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(values[rank - 1])


def block_conformal_threshold(
    scores: np.ndarray,
    alpha: float,
    block_size: int = 10,
    rng: np.random.Generator | None = None,
    n_boot: int = 100,
) -> float:
    """Block-bootstrap conformal threshold for serially dependent scores.

    The calibration series is repeatedly resampled with a moving-block
    bootstrap to the same length, the ``1 - alpha`` empirical quantile is taken
    in each replicate, and the replicates are averaged.  This keeps local
    temporal dependence that an i.i.d. split-conformal quantile ignores and
    reduces the Monte Carlo noise of a single resample.
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("scores must be non-empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = np.random.default_rng(0) if rng is None else rng
    thresholds = []
    for _ in range(n_boot):
        sample = moving_block_sample(values, len(values), block_size, rng)
        thresholds.append(float(np.quantile(sample, 1.0 - alpha, method="higher")))
    return float(np.mean(thresholds))
