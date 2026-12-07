"""Hand gesture recognition with temporal debouncing and pinch hysteresis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from config import (
    GESTURE_STABILITY_FRAMES,
    PINCH_COOLDOWN_SECONDS,
    PINCH_RELEASE_RATIO,
    PINCH_THRESHOLD_RATIO,
    THUMB_EXTENDED_RATIO,
)
from core.hand_detection import HandLandmarkIndex, TrackedHand
from utils.coordinates import angle_degrees_2d, distance_2d, midpoint_2d


class GestureType(Enum):
    """High-level air-drawing interaction gestures."""

    NONE = "No Hand"
    DRAW = "Draw"
    SELECT = "Selection Mode"
    STOP = "Stop (Fist)"
    PINCH = "Pinch Select"
    IDLE = "Idle"


@dataclass(frozen=True)
class FingerStates:
    """Boolean extension state for each of the five fingers."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def extended_count(self) -> int:
        """Total number of extended fingers."""
        return int(self.thumb) + int(self.index) + int(self.middle) + int(self.ring) + int(self.pinky)

    @property
    def non_thumb_extended_count(self) -> int:
        """Count of extended fingers excluding the thumb."""
        return int(self.index) + int(self.middle) + int(self.ring) + int(self.pinky)


@dataclass(frozen=True)
class GestureResult:
    """Structured gesture classification output for a single frame."""

    gesture: GestureType
    raw_gesture: GestureType
    finger_states: Optional[FingerStates]
    pinch_distance_ratio: float
    is_pinching: bool
    pinch_triggered: bool
    cursor_norm: Optional[Tuple[float, float]]
    handedness: Optional[str]


class GestureRecognizer:
    """Classifies hand poses into drawing and UI control gestures.

    Uses scale- and rotation-resilient geometric checks so recognition works
    consistently for both left and right hands at varying camera distances.
    """

    def __init__(
        self,
        pinch_threshold_ratio: float = PINCH_THRESHOLD_RATIO,
        pinch_release_ratio: float = PINCH_RELEASE_RATIO,
        stability_frames: int = GESTURE_STABILITY_FRAMES,
        pinch_cooldown_s: float = PINCH_COOLDOWN_SECONDS,
    ) -> None:
        self.pinch_threshold_ratio = pinch_threshold_ratio
        self.pinch_release_ratio = max(pinch_release_ratio, pinch_threshold_ratio)
        self.stability_frames = max(1, stability_frames)
        self.pinch_cooldown_s = max(0.0, pinch_cooldown_s)

        self._stable_gesture: GestureType = GestureType.NONE
        self._candidate_gesture: GestureType = GestureType.NONE
        self._candidate_frames: int = 0
        self._pinch_hysteresis_active: bool = False
        self._was_stable_pinch: bool = False
        self._last_pinch_trigger_time: float = -1e9

    def reset(self) -> None:
        """Reset temporal debouncing and pinch state (e.g., on hand tracking loss)."""
        self._stable_gesture = GestureType.NONE
        self._candidate_gesture = GestureType.NONE
        self._candidate_frames = 0
        self._pinch_hysteresis_active = False
        self._was_stable_pinch = False

    @staticmethod
    def analyze_fingers(hand: TrackedHand) -> FingerStates:
        """Determine extension state of all five fingers from 21 hand landmarks."""
        lm = hand.landmarks_norm
        wrist = lm[HandLandmarkIndex.WRIST]
        scale = hand.hand_scale_norm

        def _is_finger_extended(
            mcp_idx: HandLandmarkIndex,
            pip_idx: HandLandmarkIndex,
            tip_idx: HandLandmarkIndex,
        ) -> bool:
            mcp = lm[mcp_idx]
            pip = lm[pip_idx]
            tip = lm[tip_idx]
            tip_dist = distance_2d(wrist, tip)
            pip_dist = distance_2d(wrist, pip)
            joint_angle = angle_degrees_2d(mcp, pip, tip)
            return tip_dist > pip_dist * 1.10 and joint_angle >= 132.0

        # Handedness-independent thumb extension check
        thumb_cmc = lm[HandLandmarkIndex.THUMB_CMC]
        thumb_mcp = lm[HandLandmarkIndex.THUMB_MCP]
        thumb_ip = lm[HandLandmarkIndex.THUMB_IP]
        thumb_tip = lm[HandLandmarkIndex.THUMB_TIP]
        index_mcp = lm[HandLandmarkIndex.INDEX_FINGER_MCP]
        pinky_mcp = lm[HandLandmarkIndex.PINKY_MCP]

        thumb_to_pinky = distance_2d(thumb_tip, pinky_mcp)
        thumb_ip_to_pinky = distance_2d(thumb_ip, pinky_mcp)
        thumb_to_index_mcp = distance_2d(thumb_tip, index_mcp)
        thumb_angle = angle_degrees_2d(thumb_cmc, thumb_mcp, thumb_tip)

        thumb_extended = (
            thumb_to_pinky > thumb_ip_to_pinky * 1.05
            and thumb_to_index_mcp > scale * THUMB_EXTENDED_RATIO
            and thumb_angle >= 125.0
        )

        index_extended = _is_finger_extended(
            HandLandmarkIndex.INDEX_FINGER_MCP,
            HandLandmarkIndex.INDEX_FINGER_PIP,
            HandLandmarkIndex.INDEX_FINGER_TIP,
        )
        middle_extended = _is_finger_extended(
            HandLandmarkIndex.MIDDLE_FINGER_MCP,
            HandLandmarkIndex.MIDDLE_FINGER_PIP,
            HandLandmarkIndex.MIDDLE_FINGER_TIP,
        )
        ring_extended = _is_finger_extended(
            HandLandmarkIndex.RING_FINGER_MCP,
            HandLandmarkIndex.RING_FINGER_PIP,
            HandLandmarkIndex.RING_FINGER_TIP,
        )
        pinky_extended = _is_finger_extended(
            HandLandmarkIndex.PINKY_MCP,
            HandLandmarkIndex.PINKY_PIP,
            HandLandmarkIndex.PINKY_TIP,
        )

        return FingerStates(
            thumb=thumb_extended,
            index=index_extended,
            middle=middle_extended,
            ring=ring_extended,
            pinky=pinky_extended,
        )

    def _is_tight_fist(self, hand: TrackedHand, fingers: FingerStates) -> bool:
        """Check if the hand is tightly closed into a fist (distinguishing from pinch)."""
        if fingers.non_thumb_extended_count > 0:
            return False

        lm = hand.landmarks_norm
        wrist = lm[HandLandmarkIndex.WRIST]
        index_mcp = lm[HandLandmarkIndex.INDEX_FINGER_MCP]
        index_pip = lm[HandLandmarkIndex.INDEX_FINGER_PIP]
        index_tip = lm[HandLandmarkIndex.INDEX_FINGER_TIP]

        # In a true fist, the index fingertip folds back toward the palm/knuckles
        tip_to_wrist = distance_2d(wrist, index_tip)
        pip_to_wrist = distance_2d(wrist, index_pip)
        mcp_to_wrist = distance_2d(wrist, index_mcp)
        index_folded = tip_to_wrist <= max(pip_to_wrist * 1.05, mcp_to_wrist * 1.18)

        return index_folded and not fingers.thumb

    def _classify_raw(
        self,
        hand: TrackedHand,
        fingers: FingerStates,
        pinch_ratio: float,
    ) -> Tuple[GestureType, bool]:
        """Classify a single frame's raw gesture before temporal debouncing."""
        # 1. Closed fist check first when index is tightly curled into the palm
        if self._is_tight_fist(hand, fingers):
            return (GestureType.STOP, False)

        # 2. Thumb + Index pinch (with hysteresis)
        pinch_active = (
            pinch_ratio < self.pinch_release_ratio
            if self._pinch_hysteresis_active
            else pinch_ratio < self.pinch_threshold_ratio
        )
        if pinch_active:
            return (GestureType.PINCH, True)

        # 3. Index + Middle fingers raised -> Selection mode (cursor hover, no drawing)
        if fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
            return (GestureType.SELECT, False)

        # 4. Index finger only -> Draw on canvas
        if fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
            return (GestureType.DRAW, False)

        # 5. All four non-thumb fingers curled -> Stop drawing (fist)
        if fingers.non_thumb_extended_count == 0:
            return (GestureType.STOP, False)

        # 6. Any other open/relaxed pose -> Idle (does not draw)
        return (GestureType.IDLE, False)

    def recognize(
        self,
        hand: Optional[TrackedHand],
        timestamp_s: Optional[float] = None,
    ) -> GestureResult:
        """Recognize the current gesture from a tracked hand.

        Args:
            hand: Detected ``TrackedHand``, or ``None`` when no hand is present.
            timestamp_s: Optional monotonic timestamp in seconds for pinch cooldown.

        Returns:
            ``GestureResult`` with stabilized gesture, raw gesture, and cursor anchor.
        """
        if hand is None:
            self.reset()
            return GestureResult(
                gesture=GestureType.NONE,
                raw_gesture=GestureType.NONE,
                finger_states=None,
                pinch_distance_ratio=float("inf"),
                is_pinching=False,
                pinch_triggered=False,
                cursor_norm=None,
                handedness=None,
            )

        now = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        fingers = self.analyze_fingers(hand)
        pinch_ratio = distance_2d(hand.thumb_tip_norm, hand.index_tip_norm) / hand.hand_scale_norm

        raw_gesture, is_pinching = self._classify_raw(hand, fingers, pinch_ratio)
        self._pinch_hysteresis_active = is_pinching

        # Debounce gesture transitions for clean, flicker-free UX.
        # Allow STOP and PINCH to respond slightly faster for snappy control.
        required_frames = (
            min(2, self.stability_frames)
            if raw_gesture in (GestureType.STOP, GestureType.PINCH)
            else self.stability_frames
        )

        if raw_gesture == self._stable_gesture:
            self._candidate_gesture = raw_gesture
            self._candidate_frames = 0
        elif raw_gesture == self._candidate_gesture:
            self._candidate_frames += 1
            if self._candidate_frames >= required_frames:
                self._stable_gesture = raw_gesture
                self._candidate_frames = 0
        else:
            self._candidate_gesture = raw_gesture
            self._candidate_frames = 1
            if required_frames <= 1:
                self._stable_gesture = raw_gesture
                self._candidate_frames = 0

        # Detect clean rising edge on stabilized PINCH for tool selection
        stable_pinch = self._stable_gesture == GestureType.PINCH
        pinch_triggered = False
        if stable_pinch and not self._was_stable_pinch:
            if (now - self._last_pinch_trigger_time) >= self.pinch_cooldown_s:
                pinch_triggered = True
                self._last_pinch_trigger_time = now

        self._was_stable_pinch = stable_pinch

        # Use midpoint of thumb & index during pinch, and index tip otherwise
        if stable_pinch:
            cursor_norm = midpoint_2d(hand.thumb_tip_norm, hand.index_tip_norm)
        else:
            cursor_norm = hand.index_tip_norm

        return GestureResult(
            gesture=self._stable_gesture,
            raw_gesture=raw_gesture,
            finger_states=fingers,
            pinch_distance_ratio=pinch_ratio,
            is_pinching=stable_pinch,
            pinch_triggered=pinch_triggered,
            cursor_norm=cursor_norm,
            handedness=hand.handedness,
        )
