"""Unit tests for hand gesture recognition, debouncing, and handedness invariance."""

from __future__ import annotations

from typing import List, Tuple

import pytest

from core.gesture_recognition import GestureRecognizer, GestureType
from core.hand_detection import HandLandmarkIndex, TrackedHand


def _build_hand(
    *,
    thumb_up: bool = False,
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    pinch: bool = False,
    handedness: str = "Right",
    mirror_x: bool = False,
) -> TrackedHand:
    """Synthesize a geometrically realistic 21-landmark hand pose."""
    # Base wrist at (0.50, 0.80)
    pts: List[Tuple[float, float, float]] = [(0.50, 0.80, 0.0)] * 21

    # Palm MCP joints (scale wrist -> middle_mcp = 0.25)
    pts[HandLandmarkIndex.WRIST] = (0.50, 0.80, 0.0)
    pts[HandLandmarkIndex.THUMB_CMC] = (0.43, 0.74, 0.0)
    pts[HandLandmarkIndex.THUMB_MCP] = (0.38, 0.66, 0.0)

    pts[HandLandmarkIndex.INDEX_FINGER_MCP] = (0.44, 0.56, 0.0)
    pts[HandLandmarkIndex.MIDDLE_FINGER_MCP] = (0.50, 0.55, 0.0)
    pts[HandLandmarkIndex.RING_FINGER_MCP] = (0.56, 0.57, 0.0)
    pts[HandLandmarkIndex.PINKY_MCP] = (0.61, 0.60, 0.0)

    def _set_finger(
        mcp_idx: HandLandmarkIndex,
        pip_idx: HandLandmarkIndex,
        dip_idx: HandLandmarkIndex,
        tip_idx: HandLandmarkIndex,
        extended: bool,
    ) -> None:
        mx, my, _ = pts[mcp_idx]
        if extended:
            pts[pip_idx] = (mx, my - 0.09, 0.0)
            pts[dip_idx] = (mx, my - 0.16, 0.0)
            pts[tip_idx] = (mx, my - 0.23, 0.0)
        else:
            # Curled back into palm
            pts[pip_idx] = (mx, my - 0.05, 0.0)
            pts[dip_idx] = (mx, my + 0.01, 0.0)
            pts[tip_idx] = (mx, my + 0.06, 0.0)

    _set_finger(
        HandLandmarkIndex.INDEX_FINGER_MCP,
        HandLandmarkIndex.INDEX_FINGER_PIP,
        HandLandmarkIndex.INDEX_FINGER_DIP,
        HandLandmarkIndex.INDEX_FINGER_TIP,
        index_up,
    )
    _set_finger(
        HandLandmarkIndex.MIDDLE_FINGER_MCP,
        HandLandmarkIndex.MIDDLE_FINGER_PIP,
        HandLandmarkIndex.MIDDLE_FINGER_DIP,
        HandLandmarkIndex.MIDDLE_FINGER_TIP,
        middle_up,
    )
    _set_finger(
        HandLandmarkIndex.RING_FINGER_MCP,
        HandLandmarkIndex.RING_FINGER_PIP,
        HandLandmarkIndex.RING_FINGER_DIP,
        HandLandmarkIndex.RING_FINGER_TIP,
        ring_up,
    )
    _set_finger(
        HandLandmarkIndex.PINKY_MCP,
        HandLandmarkIndex.PINKY_PIP,
        HandLandmarkIndex.PINKY_DIP,
        HandLandmarkIndex.PINKY_TIP,
        pinky_up,
    )

    if thumb_up:
        pts[HandLandmarkIndex.THUMB_IP] = (0.31, 0.60, 0.0)
        pts[HandLandmarkIndex.THUMB_TIP] = (0.25, 0.54, 0.0)
    else:
        pts[HandLandmarkIndex.THUMB_IP] = (0.43, 0.62, 0.0)
        pts[HandLandmarkIndex.THUMB_TIP] = (0.48, 0.62, 0.0)

    if pinch:
        # Thumb and index tips meet forward of the knuckles
        pts[HandLandmarkIndex.THUMB_IP] = (0.39, 0.55, 0.0)
        pts[HandLandmarkIndex.THUMB_TIP] = (0.43, 0.46, 0.0)
        pts[HandLandmarkIndex.INDEX_FINGER_PIP] = (0.45, 0.49, 0.0)
        pts[HandLandmarkIndex.INDEX_FINGER_DIP] = (0.45, 0.46, 0.0)
        pts[HandLandmarkIndex.INDEX_FINGER_TIP] = (0.44, 0.45, 0.0)

    if mirror_x:
        pts = [(1.0 - x, y, z) for (x, y, z) in pts]

    px = tuple((int(x * 1280), int(y * 720)) for (x, y, _) in pts)
    return TrackedHand(
        landmarks_norm=tuple(pts),
        landmarks_px=px,
        handedness=handedness,
        score=0.98,
    )


def _feed_frames(
    recognizer: GestureRecognizer,
    hand: TrackedHand,
    count: int = 4,
    start_time: float = 1.0,
    dt: float = 0.033,
):
    result = None
    for i in range(count):
        result = recognizer.recognize(hand, timestamp_s=start_time + i * dt)
    return result


@pytest.mark.parametrize("handedness,mirror_x", [("Right", False), ("Left", True)])
def test_index_only_recognizes_draw(handedness: str, mirror_x: bool) -> None:
    recognizer = GestureRecognizer(stability_frames=2)
    hand = _build_hand(index_up=True, handedness=handedness, mirror_x=mirror_x)

    res = _feed_frames(recognizer, hand, count=3)
    assert res.gesture == GestureType.DRAW
    assert res.finger_states is not None
    assert res.finger_states.index is True
    assert res.finger_states.middle is False
    assert res.handedness == handedness


@pytest.mark.parametrize("handedness,mirror_x", [("Right", False), ("Left", True)])
def test_index_and_middle_recognizes_select(handedness: str, mirror_x: bool) -> None:
    recognizer = GestureRecognizer(stability_frames=2)
    hand = _build_hand(index_up=True, middle_up=True, handedness=handedness, mirror_x=mirror_x)

    res = _feed_frames(recognizer, hand, count=3)
    assert res.gesture == GestureType.SELECT
    assert res.finger_states is not None
    assert res.finger_states.index is True
    assert res.finger_states.middle is True
    assert res.finger_states.ring is False


@pytest.mark.parametrize("handedness,mirror_x", [("Right", False), ("Left", True)])
def test_closed_fist_recognizes_stop_not_pinch(handedness: str, mirror_x: bool) -> None:
    recognizer = GestureRecognizer(stability_frames=2)
    hand = _build_hand(handedness=handedness, mirror_x=mirror_x)

    res = _feed_frames(recognizer, hand, count=3)
    assert res.gesture == GestureType.STOP
    assert res.is_pinching is False
    assert res.pinch_triggered is False


@pytest.mark.parametrize("handedness,mirror_x", [("Right", False), ("Left", True)])
def test_thumb_index_pinch_recognizes_and_triggers_once(handedness: str, mirror_x: bool) -> None:
    recognizer = GestureRecognizer(stability_frames=3, pinch_cooldown_s=0.4)
    select_hand = _build_hand(
        index_up=True,
        middle_up=True,
        handedness=handedness,
        mirror_x=mirror_x,
    )
    pinch_hand = _build_hand(
        middle_up=True,
        ring_up=True,
        pinky_up=True,
        pinch=True,
        handedness=handedness,
        mirror_x=mirror_x,
    )

    # Start in selection mode
    _feed_frames(recognizer, select_hand, count=4, start_time=1.0)

    # Enter pinch: takes 2 frames to stabilize (min(2, stability_frames))
    r1 = recognizer.recognize(pinch_hand, timestamp_s=2.00)
    r2 = recognizer.recognize(pinch_hand, timestamp_s=2.03)
    r3 = recognizer.recognize(pinch_hand, timestamp_s=2.06)

    assert r1.gesture == GestureType.SELECT
    assert r1.pinch_triggered is False
    assert r2.gesture == GestureType.PINCH
    assert r2.pinch_triggered is True
    assert r3.gesture == GestureType.PINCH
    assert r3.pinch_triggered is False  # Rising edge fires once per pinch


def test_open_palm_is_idle() -> None:
    recognizer = GestureRecognizer(stability_frames=2)
    palm = _build_hand(
        thumb_up=True,
        index_up=True,
        middle_up=True,
        ring_up=True,
        pinky_up=True,
    )
    res = _feed_frames(recognizer, palm, count=3)
    assert res.gesture == GestureType.IDLE


def test_single_noisy_frame_is_debounced() -> None:
    recognizer = GestureRecognizer(stability_frames=3)
    draw_hand = _build_hand(index_up=True)
    select_hand = _build_hand(index_up=True, middle_up=True)

    res = _feed_frames(recognizer, draw_hand, count=4, start_time=1.0)
    assert res.gesture == GestureType.DRAW

    # One glitch frame should not break DRAW mode
    glitch = recognizer.recognize(select_hand, timestamp_s=1.20)
    assert glitch.gesture == GestureType.DRAW

    # Returning to DRAW immediately stays DRAW
    recovered = recognizer.recognize(draw_hand, timestamp_s=1.23)
    assert recovered.gesture == GestureType.DRAW


def test_none_hand_resets_state() -> None:
    recognizer = GestureRecognizer(stability_frames=2)
    draw_hand = _build_hand(index_up=True)
    _feed_frames(recognizer, draw_hand, count=3)

    res = recognizer.recognize(None)
    assert res.gesture == GestureType.NONE
    assert res.cursor_norm is None
    assert res.finger_states is None
