"""Persistent air-drawing canvas engine with smooth strokes, undo/redo, and PNG export."""

from __future__ import annotations

import math
import threading
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Deque, Optional, Tuple, Union

import cv2
import numpy as np

from config import (
    DEFAULT_BRUSH_COLOR,
    DEFAULT_BRUSH_SIZE,
    DEFAULT_CANVAS_HEIGHT,
    DEFAULT_CANVAS_WIDTH,
    ERASER_SIZE_MULTIPLIER,
    MAX_BRUSH_SIZE,
    MAX_UNDO_HISTORY,
    MIN_BRUSH_SIZE,
    MIN_STROKE_POINT_DISTANCE,
)
from utils.coordinates import Point2D, clamp, distance_2d, midpoint_2d


class DrawingTool(Enum):
    """Available drawing tools."""

    BRUSH = "Brush"
    ERASER = "Eraser"


class DrawingEngine:
    """Thread-safe persistent drawing engine backed by a premultiplied BGRA NumPy canvas.

    Storing strokes in premultiplied BGRA format enables:
    - Hardware-fast anti-aliased strokes via OpenCV ``LINE_AA`` without dark halos.
    - True alpha erasing back to transparency over live video.
    - Instant compositing onto webcam feeds, solid backgrounds, or transparent PNGs.
    """

    def __init__(
        self,
        width: int = DEFAULT_CANVAS_WIDTH,
        height: int = DEFAULT_CANVAS_HEIGHT,
        brush_color_rgb: Tuple[int, int, int] = DEFAULT_BRUSH_COLOR,
        brush_size: int = DEFAULT_BRUSH_SIZE,
        max_undo_history: int = MAX_UNDO_HISTORY,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Canvas dimensions must be positive, got {width}x{height}.")

        self._lock = threading.RLock()
        self._width = int(width)
        self._height = int(height)
        self._canvas: np.ndarray = np.zeros((self._height, self._width, 4), dtype=np.uint8)

        self._brush_color_rgb: Tuple[int, int, int] = self._validate_rgb(brush_color_rgb)
        self._brush_size: int = int(clamp(brush_size, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE))
        self._tool: DrawingTool = DrawingTool.BRUSH

        self._max_history = max(1, int(max_undo_history))
        self._undo_stack: Deque[np.ndarray] = deque(maxlen=self._max_history)
        self._redo_stack: Deque[np.ndarray] = deque(maxlen=self._max_history)

        # Active stroke state for quadratic Bezier smoothing
        self._stroke_active: bool = False
        self._last_point: Optional[Point2D] = None
        self._last_midpoint: Optional[Point2D] = None
        self._stroke_dirty: bool = False

    @staticmethod
    def _validate_rgb(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
        if len(rgb) != 3:
            raise ValueError("RGB color must be a 3-tuple.")
        return (
            int(clamp(rgb[0], 0, 255)),
            int(clamp(rgb[1], 0, 255)),
            int(clamp(rgb[2], 0, 255)),
        )

    @property
    def size(self) -> Tuple[int, int]:
        """Return canvas ``(width, height)``."""
        with self._lock:
            return (self._width, self._height)

    @property
    def brush_color_rgb(self) -> Tuple[int, int, int]:
        """Return current brush color as ``(R, G, B)``."""
        with self._lock:
            return self._brush_color_rgb

    @property
    def brush_color_bgr(self) -> Tuple[int, int, int]:
        """Return current brush color as ``(B, G, R)``."""
        with self._lock:
            r, g, b = self._brush_color_rgb
            return (b, g, r)

    @property
    def brush_size(self) -> int:
        """Return current brush thickness in pixels."""
        with self._lock:
            return self._brush_size

    @property
    def effective_thickness(self) -> int:
        """Return active tool stroke thickness (eraser scales wider than brush)."""
        with self._lock:
            if self._tool == DrawingTool.ERASER:
                return max(
                    MIN_BRUSH_SIZE * 2,
                    int(round(self._brush_size * ERASER_SIZE_MULTIPLIER)),
                )
            return self._brush_size

    @property
    def tool(self) -> DrawingTool:
        """Return active ``DrawingTool``."""
        with self._lock:
            return self._tool

    @property
    def can_undo(self) -> bool:
        """Return True if at least one undo snapshot is available."""
        with self._lock:
            return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        """Return True if at least one redo snapshot is available."""
        with self._lock:
            return len(self._redo_stack) > 0

    @property
    def is_stroke_active(self) -> bool:
        """Return True if a stroke is currently in progress."""
        with self._lock:
            return self._stroke_active

    @property
    def is_empty(self) -> bool:
        """Return True if the canvas has no visible ink."""
        with self._lock:
            return not bool(np.any(self._canvas[:, :, 3]))

    def set_color(self, rgb: Tuple[int, int, int]) -> None:
        """Set active brush RGB color and automatically switch back to Brush tool."""
        with self._lock:
            self._brush_color_rgb = self._validate_rgb(rgb)
            self._tool = DrawingTool.BRUSH

    def set_brush_size(self, size: int) -> None:
        """Set brush stroke diameter clamped to configured bounds."""
        with self._lock:
            self._brush_size = int(clamp(size, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE))

    def set_tool(self, tool: DrawingTool) -> None:
        """Select Brush or Eraser tool."""
        with self._lock:
            if tool != self._tool:
                self.end_stroke()
                self._tool = tool

    def resize(self, width: int, height: int) -> None:
        """Resize the persistent canvas while preserving existing artwork."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid canvas size: {width}x{height}")

        with self._lock:
            if width == self._width and height == self._height:
                return
            self.end_stroke()
            self._canvas = cv2.resize(
                self._canvas,
                (int(width), int(height)),
                interpolation=cv2.INTER_AREA if width < self._width else cv2.INTER_LINEAR,
            )
            self._width = int(width)
            self._height = int(height)
            # Clear mismatched-dimension history snapshots to avoid shape errors
            self._undo_stack.clear()
            self._redo_stack.clear()

    def _push_undo_snapshot(self) -> None:
        self._undo_stack.append(self._canvas.copy())
        self._redo_stack.clear()

    def _active_bgra_color(self) -> Tuple[int, int, int, int]:
        if self._tool == DrawingTool.ERASER:
            return (0, 0, 0, 0)
        r, g, b = self._brush_color_rgb
        return (b, g, r, 255)

    def _draw_segment(self, p1: Point2D, p2: Point2D) -> None:
        color = self._active_bgra_color()
        thickness = self.effective_thickness
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(self._canvas, pt1, pt2, color, thickness=thickness, lineType=cv2.LINE_AA)

    def _draw_quadratic_curve(self, start: Point2D, control: Point2D, end: Point2D) -> None:
        """Tessellate and rasterize a smooth quadratic Bezier segment."""
        chord_len = distance_2d(start, control) + distance_2d(control, end)
        steps = max(2, min(24, int(math.ceil(chord_len / 3.0))))
        color = self._active_bgra_color()
        thickness = self.effective_thickness

        prev = start
        for i in range(1, steps + 1):
            t = i / steps
            inv = 1.0 - t
            x = inv * inv * start[0] + 2.0 * inv * t * control[0] + t * t * end[0]
            y = inv * inv * start[1] + 2.0 * inv * t * control[1] + t * t * end[1]
            curr = (x, y)
            cv2.line(
                self._canvas,
                (int(round(prev[0])), int(round(prev[1]))),
                (int(round(curr[0])), int(round(curr[1]))),
                color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
            prev = curr

    def add_point(self, point: Point2D) -> None:
        """Append a canvas-space point to the active stroke, starting one if needed."""
        with self._lock:
            px = clamp(float(point[0]), 0.0, float(self._width - 1))
            py = clamp(float(point[1]), 0.0, float(self._height - 1))
            pt = (px, py)

            if not self._stroke_active:
                self._push_undo_snapshot()
                self._stroke_active = True
                self._last_point = pt
                self._last_midpoint = pt
                self._stroke_dirty = True
                # Stamp initial circular dab so single taps appear immediately
                radius = max(1, self.effective_thickness // 2)
                cv2.circle(
                    self._canvas,
                    (int(round(px)), int(round(py))),
                    radius,
                    self._active_bgra_color(),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                return

            assert self._last_point is not None and self._last_midpoint is not None
            if distance_2d(self._last_point, pt) < MIN_STROKE_POINT_DISTANCE:
                return

            new_mid = midpoint_2d(self._last_point, pt)
            self._draw_quadratic_curve(self._last_midpoint, self._last_point, new_mid)
            self._last_point = pt
            self._last_midpoint = new_mid
            self._stroke_dirty = True

    def end_stroke(self) -> None:
        """Finish the current stroke cleanly so the next point begins a fresh stroke."""
        with self._lock:
            if self._stroke_active and self._last_point is not None and self._last_midpoint is not None:
                if distance_2d(self._last_midpoint, self._last_point) >= 1.0:
                    self._draw_segment(self._last_midpoint, self._last_point)
            self._stroke_active = False
            self._last_point = None
            self._last_midpoint = None
            self._stroke_dirty = False

    def clear(self) -> bool:
        """Clear the entire drawing canvas, preserving undo history.

        Returns:
            True if the canvas had content that was cleared, False if already empty.
        """
        with self._lock:
            self.end_stroke()
            if self.is_empty:
                return False
            self._push_undo_snapshot()
            self._canvas.fill(0)
            return True

    def undo(self) -> bool:
        """Revert to the previous canvas state."""
        with self._lock:
            self.end_stroke()
            if not self._undo_stack:
                return False
            self._redo_stack.append(self._canvas.copy())
            self._canvas = self._undo_stack.pop()
            return True

    def redo(self) -> bool:
        """Re-apply a previously undone canvas state."""
        with self._lock:
            self.end_stroke()
            if not self._redo_stack:
                return False
            self._undo_stack.append(self._canvas.copy())
            self._canvas = self._redo_stack.pop()
            return True

    def get_canvas_copy(self) -> np.ndarray:
        """Return a thread-safe copy of the raw premultiplied BGRA canvas."""
        with self._lock:
            return self._canvas.copy()

    def composite_over(
        self,
        background_bgr: np.ndarray,
        *,
        canvas_opacity: float = 1.0,
    ) -> np.ndarray:
        """Alpha-composite the persistent drawing canvas over ``background_bgr``.

        Uses fast vectorized premultiplied-alpha blending. If ``background_bgr``
        differs in dimensions from the canvas, the canvas is scaled on the fly.
        """
        opacity = clamp(float(canvas_opacity), 0.0, 1.0)
        bg_h, bg_w = background_bgr.shape[:2]

        with self._lock:
            canvas = self._canvas
            if canvas.shape[0] != bg_h or canvas.shape[1] != bg_w:
                canvas = cv2.resize(canvas, (bg_w, bg_h), interpolation=cv2.INTER_LINEAR)

            alpha = canvas[:, :, 3]
            if opacity <= 0.0 or not np.any(alpha):
                return background_bgr.copy()

            # Compute only over pixels with non-zero alpha for higher FPS
            mask = alpha > 0
            out = background_bgr.copy()

            fg_bgr = canvas[:, :, :3][mask].astype(np.float32)
            bg_pixels = background_bgr[mask].astype(np.float32)
            a_norm = (alpha[mask].astype(np.float32) / 255.0)[:, np.newaxis] * opacity

            if opacity < 1.0:
                fg_bgr = fg_bgr * opacity

            blended = np.clip(fg_bgr + bg_pixels * (1.0 - a_norm), 0.0, 255.0).astype(np.uint8)
            out[mask] = blended
            return out

    def render_on_solid(self, background_bgr: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """Render the canvas onto a solid BGR background image."""
        with self._lock:
            bg = np.empty((self._height, self._width, 3), dtype=np.uint8)
            bg[:, :] = background_bgr
            return self.composite_over(bg)

    def _to_straight_bgra(self) -> np.ndarray:
        """Convert internal premultiplied BGRA into straight-alpha BGRA for PNG export."""
        with self._lock:
            straight = self._canvas.copy()
            alpha = straight[:, :, 3]
            mask = (alpha > 0) & (alpha < 255)
            if np.any(mask):
                a_f = alpha[mask].astype(np.float32)[:, np.newaxis] / 255.0
                straight[:, :, :3][mask] = np.clip(
                    straight[:, :, :3][mask].astype(np.float32) / a_f,
                    0.0,
                    255.0,
                ).astype(np.uint8)
            return straight

    def save_png(
        self,
        filepath: Union[str, Path],
        *,
        background: Union[str, np.ndarray] = "white",
    ) -> Path:
        """Save the current drawing to a PNG file.

        Args:
            filepath: Output file path (``.png`` suffix appended if omitted).
            background: ``"transparent"``, ``"white"``, ``"dark"``, or a BGR NumPy frame.

        Returns:
            The resolved ``Path`` of the saved PNG file.
        """
        path = Path(filepath)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self.end_stroke()
            if isinstance(background, np.ndarray):
                image = self.composite_over(background)
            elif background == "transparent":
                image = self._to_straight_bgra()
            elif background == "dark":
                image = self.render_on_solid((24, 20, 18))
            elif background == "white":
                image = self.render_on_solid((255, 255, 255))
            else:
                raise ValueError(f"Unsupported background mode: {background!r}")

        success = cv2.imwrite(str(path), image)
        if not success:
            raise OSError(f"Failed to write PNG file to {path}")
        return path
