"""Signal smoothing filters for jitter-free, low-latency finger tracking."""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

from config import SMOOTHING_BETA, SMOOTHING_D_CUTOFF, SMOOTHING_MIN_CUTOFF


class LowPassFilter:
    """First-order exponential low-pass filter."""

    def __init__(self, initial_value: Optional[float] = None) -> None:
        self._hat_x: Optional[float] = initial_value

    @property
    def last_value(self) -> Optional[float]:
        """Return the most recent filtered value."""
        return self._hat_x

    def filter(self, value: float, alpha: float) -> float:
        """Apply one smoothing step with smoothing factor ``alpha`` in (0, 1]."""
        if self._hat_x is None:
            self._hat_x = value
        else:
            alpha = max(0.0, min(1.0, alpha))
            self._hat_x = alpha * value + (1.0 - alpha) * self._hat_x
        return self._hat_x

    def reset(self) -> None:
        """Clear filter state."""
        self._hat_x = None


class OneEuroFilter:
    """Adaptive One-Euro Filter for low-jitter, low-latency 1D signal tracking.

    Reference:
        Géry Casiez, Nicolas Roussel, Daniel Vogel (CHI 2012),
        "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems".
    """

    def __init__(
        self,
        min_cutoff: float = SMOOTHING_MIN_CUTOFF,
        beta: float = SMOOTHING_BETA,
        d_cutoff: float = SMOOTHING_D_CUTOFF,
    ) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0:
            raise ValueError("min_cutoff and d_cutoff must be positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")

        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_filter = LowPassFilter()
        self._dx_filter = LowPassFilter()
        self._last_time: Optional[float] = None

    @staticmethod
    def _smoothing_factor(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value: float, timestamp: Optional[float] = None) -> float:
        """Filter a new scalar sample at ``timestamp`` (seconds)."""
        now = time.perf_counter() if timestamp is None else float(timestamp)

        if self._last_time is None or self._x_filter.last_value is None:
            self._last_time = now
            self._dx_filter.filter(0.0, 1.0)
            return self._x_filter.filter(value, 1.0)

        dt = now - self._last_time
        if dt <= 1e-6:
            return self._x_filter.last_value
        self._last_time = now

        # Estimate derivative and smooth it
        dx = (value - self._x_filter.last_value) / dt
        alpha_d = self._smoothing_factor(dt, self.d_cutoff)
        ed_x = self._dx_filter.filter(dx, alpha_d)

        # Adapt cutoff frequency based on signal velocity
        cutoff = self.min_cutoff + self.beta * abs(ed_x)
        alpha = self._smoothing_factor(dt, cutoff)
        return self._x_filter.filter(value, alpha)

    def reset(self) -> None:
        """Reset internal state (e.g., after hand tracking loss)."""
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class PointSmoother:
    """2D coordinate smoother built on paired One-Euro filters."""

    def __init__(
        self,
        min_cutoff: float = SMOOTHING_MIN_CUTOFF,
        beta: float = SMOOTHING_BETA,
        d_cutoff: float = SMOOTHING_D_CUTOFF,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def update(
        self,
        point: Tuple[float, float],
        timestamp: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Smooth a 2D point ``(x, y)``."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        sx = self._fx.filter(float(point[0]), now)
        sy = self._fy.filter(float(point[1]), now)
        return (sx, sy)

    def reset(self) -> None:
        """Reset both axis filters."""
        self._fx.reset()
        self._fy.reset()


class ExponentialMovingAverage:
    """Lightweight EMA smoother for telemetry values such as FPS."""

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self._value: Optional[float] = None

    @property
    def value(self) -> float:
        """Return current smoothed estimate, or 0.0 if uninitialized."""
        return 0.0 if self._value is None else self._value

    def update(self, sample: float) -> float:
        """Incorporate a new measurement and return the smoothed value."""
        if self._value is None:
            self._value = float(sample)
        else:
            self._value = self.alpha * float(sample) + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        """Reset the average."""
        self._value = None
