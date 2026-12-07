"""Coordinate conversion and geometric math utilities."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

Point2D = Tuple[float, float]
Point3D = Tuple[float, float, float]


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive range ``[low, high]``."""
    return max(low, min(high, value))


def normalized_to_pixel(
    norm_x: float,
    norm_y: float,
    width: int,
    height: int,
    *,
    clamp_to_bounds: bool = True,
) -> Tuple[int, int]:
    """Convert MediaPipe normalized coordinates ``[0, 1]`` into integer pixel coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid target dimensions: {width}x{height}")

    if clamp_to_bounds:
        norm_x = clamp(norm_x, 0.0, 1.0)
        norm_y = clamp(norm_y, 0.0, 1.0)

    px = int(round(norm_x * (width - 1)))
    py = int(round(norm_y * (height - 1)))
    return (px, py)


def normalized_to_canvas_float(
    norm_x: float,
    norm_y: float,
    width: int,
    height: int,
    *,
    clamp_to_bounds: bool = True,
) -> Point2D:
    """Convert normalized coordinates ``[0, 1]`` into sub-pixel canvas coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid canvas dimensions: {width}x{height}")

    if clamp_to_bounds:
        norm_x = clamp(norm_x, 0.0, 1.0)
        norm_y = clamp(norm_y, 0.0, 1.0)

    return (norm_x * (width - 1), norm_y * (height - 1))


def map_point(
    point: Point2D,
    src_size: Tuple[int, int],
    dst_size: Tuple[int, int],
    *,
    clamp_to_bounds: bool = True,
) -> Point2D:
    """Map a 2D point from source image dimensions to destination dimensions."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"Invalid dimensions: src={src_size}, dst={dst_size}")

    nx = point[0] / max(1, src_w - 1)
    ny = point[1] / max(1, src_h - 1)
    return normalized_to_canvas_float(nx, ny, dst_w, dst_h, clamp_to_bounds=clamp_to_bounds)


def distance_2d(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Return 2D Euclidean distance between ``p1`` and ``p2``."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def distance_3d(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Return 3D Euclidean distance between ``p1`` and ``p2``."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dz = p1[2] - p2[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def midpoint_2d(p1: Sequence[float], p2: Sequence[float]) -> Point2D:
    """Return the 2D midpoint between two points."""
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)


def angle_degrees_2d(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Return the interior angle in degrees at vertex ``b`` formed by segments ``ba`` and ``bc``."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    mag1 = math.hypot(v1x, v1y)
    mag2 = math.hypot(v2x, v2y)
    if mag1 < 1e-8 or mag2 < 1e-8:
        return 0.0
    cos_theta = clamp((v1x * v2x + v1y * v2y) / (mag1 * mag2), -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


def point_in_rect(point: Point2D, rect: Tuple[float, float, float, float]) -> bool:
    """Return True if ``point`` lies inside ``(x, y, width, height)``."""
    x, y, w, h = rect
    return x <= point[0] <= x + w and y <= point[1] <= y + h
