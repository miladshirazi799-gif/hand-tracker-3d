"""Unit tests for DrawingEngine strokes, eraser, undo/redo, compositing, and PNG export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.drawing_engine import DrawingEngine, DrawingTool
from utils.coordinates import angle_degrees_2d, normalized_to_pixel
from utils.smoothing import PointSmoother


def test_stroke_draws_expected_color_and_persists() -> None:
    engine = DrawingEngine(width=320, height=240, brush_color_rgb=(255, 0, 128), brush_size=10)
    assert engine.is_empty

    engine.add_point((40, 120))
    engine.add_point((120, 120))
    engine.add_point((200, 120))
    engine.end_stroke()

    assert not engine.is_empty
    canvas = engine.get_canvas_copy()
    # Center of horizontal line should be opaque BGR=(128, 0, 255), A=255
    b, g, r, a = canvas[120, 120]
    assert int(a) == 255
    assert int(r) == 255
    assert int(g) == 0
    assert int(b) == 128


def test_eraser_clears_drawn_pixels_back_to_transparent() -> None:
    engine = DrawingEngine(width=200, height=200, brush_color_rgb=(0, 200, 255), brush_size=12)
    engine.add_point((50, 100))
    engine.add_point((150, 100))
    engine.end_stroke()

    assert engine.get_canvas_copy()[100, 100, 3] == 255

    engine.set_tool(DrawingTool.ERASER)
    engine.add_point((80, 100))
    engine.add_point((120, 100))
    engine.end_stroke()

    # Center erased region is transparent while endpoints remain drawn
    canvas = engine.get_canvas_copy()
    assert canvas[100, 100, 3] == 0
    assert canvas[100, 52, 3] == 255


def test_undo_redo_and_clear_workflow() -> None:
    engine = DrawingEngine(width=200, height=200, brush_color_rgb=(16, 185, 129), brush_size=8)
    assert not engine.can_undo
    assert not engine.can_redo

    # Stroke 1
    engine.add_point((20, 20))
    engine.add_point((80, 20))
    engine.end_stroke()
    snap_after_s1 = engine.get_canvas_copy()

    # Stroke 2
    engine.set_color((244, 63, 94))
    engine.add_point((20, 100))
    engine.add_point((80, 100))
    engine.end_stroke()
    snap_after_s2 = engine.get_canvas_copy()

    assert engine.can_undo
    assert engine.undo() is True
    assert np.array_equal(engine.get_canvas_copy(), snap_after_s1)
    assert engine.can_redo

    assert engine.redo() is True
    assert np.array_equal(engine.get_canvas_copy(), snap_after_s2)

    # Clear canvas should also be undoable
    assert engine.clear() is True
    assert engine.is_empty
    assert engine.clear() is False  # Already empty -> no-op

    assert engine.undo() is True
    assert np.array_equal(engine.get_canvas_copy(), snap_after_s2)


def test_composite_over_background_and_png_export(tmp_path: Path) -> None:
    engine = DrawingEngine(width=160, height=120, brush_color_rgb=(0, 255, 0), brush_size=10)
    engine.add_point((30, 60))
    engine.add_point((130, 60))
    engine.end_stroke()

    bg = np.full((120, 160, 3), 50, dtype=np.uint8)
    comp = engine.composite_over(bg)
    assert comp.shape == (120, 160, 3)
    # Untouched pixel stays background
    assert tuple(int(c) for c in comp[5, 5]) == (50, 50, 50)
    # Drawn pixel shows pure green (BGR = 0, 255, 0)
    assert tuple(int(c) for c in comp[60, 80]) == (0, 255, 0)

    white_path = engine.save_png(tmp_path / "drawing_white.png", background="white")
    trans_path = engine.save_png(tmp_path / "drawing_transparent", background="transparent")

    assert white_path.exists()
    assert trans_path.exists() and trans_path.suffix == ".png"

    loaded_white = cv2.imread(str(white_path), cv2.IMREAD_UNCHANGED)
    loaded_trans = cv2.imread(str(trans_path), cv2.IMREAD_UNCHANGED)

    assert loaded_white is not None and loaded_white.shape == (120, 160, 3)
    assert loaded_trans is not None and loaded_trans.shape == (120, 160, 4)
    assert loaded_trans[5, 5, 3] == 0
    assert loaded_trans[60, 80, 3] == 255


def test_resize_preserves_ink() -> None:
    engine = DrawingEngine(width=100, height=100, brush_color_rgb=(255, 255, 255), brush_size=12)
    engine.add_point((50, 50))
    engine.end_stroke()

    engine.resize(200, 200)
    assert engine.size == (200, 200)
    assert not engine.is_empty
    assert engine.get_canvas_copy()[100, 100, 3] > 200


def test_point_smoother_reduces_high_frequency_jitter() -> None:
    smoother = PointSmoother(min_cutoff=1.2, beta=0.02)
    # Oscillating +/- 6px jitter around (100, 100)
    raw_xs = [100.0 + (6.0 if i % 2 == 0 else -6.0) for i in range(20)]
    filtered_xs = [smoother.update((x, 100.0), timestamp=i * 0.033)[0] for i, x in enumerate(raw_xs)]

    raw_std = float(np.std(raw_xs[5:]))
    filtered_std = float(np.std(filtered_xs[5:]))
    assert filtered_std < raw_std * 0.5


def test_coordinate_helpers() -> None:
    assert normalized_to_pixel(0.0, 0.0, 640, 480) == (0, 0)
    assert normalized_to_pixel(1.0, 1.0, 640, 480) == (639, 479)
    assert normalized_to_pixel(1.5, -0.2, 640, 480) == (639, 0)
    assert pytest.approx(angle_degrees_2d((0, 1), (0, 0), (1, 0)), abs=1e-5) == 90.0
