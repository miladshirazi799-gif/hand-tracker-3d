"""Real-time 21-landmark hand detection and overlay rendering via MediaPipe Tasks."""

from __future__ import annotations

import logging
import time
import urllib.request
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from config import (
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_MODEL_URL,
    HAND_LOSS_GRACE_FRAMES,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)
from utils.coordinates import distance_2d, normalized_to_pixel

logger = logging.getLogger(__name__)


class HandLandmarkIndex(IntEnum):
    """Canonical indices for MediaPipe's 21 hand landmarks."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Anatomical bone connections between the 21 hand landmarks
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm arch
    (5, 9), (9, 13), (13, 17),
)


@dataclass(frozen=True)
class TrackedHand:
    """Represents a single detected hand with all 21 landmarks."""

    landmarks_norm: Tuple[Tuple[float, float, float], ...]
    landmarks_px: Tuple[Tuple[int, int], ...]
    handedness: str
    score: float

    def landmark_norm(self, index: HandLandmarkIndex) -> Tuple[float, float, float]:
        """Return normalized ``(x, y, z)`` coordinates for a landmark."""
        return self.landmarks_norm[int(index)]

    def landmark_px(self, index: HandLandmarkIndex) -> Tuple[int, int]:
        """Return pixel ``(x, y)`` coordinates for a landmark."""
        return self.landmarks_px[int(index)]

    @property
    def index_tip_norm(self) -> Tuple[float, float]:
        """Return normalized ``(x, y)`` of the index fingertip."""
        lm = self.landmarks_norm[HandLandmarkIndex.INDEX_FINGER_TIP]
        return (lm[0], lm[1])

    @property
    def index_tip_px(self) -> Tuple[int, int]:
        """Return pixel ``(x, y)`` of the index fingertip."""
        return self.landmarks_px[HandLandmarkIndex.INDEX_FINGER_TIP]

    @property
    def thumb_tip_norm(self) -> Tuple[float, float]:
        """Return normalized ``(x, y)`` of the thumb tip."""
        lm = self.landmarks_norm[HandLandmarkIndex.THUMB_TIP]
        return (lm[0], lm[1])

    @property
    def thumb_tip_px(self) -> Tuple[int, int]:
        """Return pixel ``(x, y)`` of the thumb tip."""
        return self.landmarks_px[HandLandmarkIndex.THUMB_TIP]

    @property
    def middle_tip_norm(self) -> Tuple[float, float]:
        """Return normalized ``(x, y)`` of the middle fingertip."""
        lm = self.landmarks_norm[HandLandmarkIndex.MIDDLE_FINGER_TIP]
        return (lm[0], lm[1])

    @property
    def wrist_px(self) -> Tuple[int, int]:
        """Return pixel ``(x, y)`` of the wrist landmark."""
        return self.landmarks_px[HandLandmarkIndex.WRIST]

    @property
    def hand_scale_norm(self) -> float:
        """Estimate distance-invariant hand scale (wrist to middle MCP)."""
        wrist = self.landmarks_norm[HandLandmarkIndex.WRIST]
        mid_mcp = self.landmarks_norm[HandLandmarkIndex.MIDDLE_FINGER_MCP]
        return max(distance_2d(wrist, mid_mcp), 1e-5)


@dataclass(frozen=True)
class HandDetectionResult:
    """Output of a single hand detection frame."""

    hands: Tuple[TrackedHand, ...]
    primary_hand: Optional[TrackedHand]
    is_tracked: bool
    is_grace_period: bool
    lost_frames: int


class HandDetector:
    """Real-time hand landmarker using MediaPipe Tasks ``HandLandmarker``."""

    def __init__(
        self,
        model_path: Path = HAND_LANDMARKER_MODEL_PATH,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        loss_grace_frames: int = HAND_LOSS_GRACE_FRAMES,
        running_mode: vision.RunningMode = vision.RunningMode.VIDEO,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_num_hands = max_num_hands
        self.loss_grace_frames = max(0, loss_grace_frames)
        self.running_mode = running_mode

        self._ensure_model_available()

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

        self._last_timestamp_ms: int = 0
        self._lost_frames: int = 0
        self._last_primary_hand: Optional[TrackedHand] = None
        self._closed: bool = False

    def _ensure_model_available(self) -> None:
        """Download the official MediaPipe hand landmarker bundle if missing."""
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            return

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MediaPipe Hand Landmarker model to %s...", self.model_path)
        try:
            urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, self.model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download MediaPipe hand landmarker model from "
                f"{HAND_LANDMARKER_MODEL_URL}: {exc}"
            ) from exc

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: Optional[float] = None,
    ) -> HandDetectionResult:
        """Detect hands and extract all 21 landmarks from a BGR frame.

        Args:
            frame_bgr: Input OpenCV frame in BGR channel order.
            timestamp_s: Optional monotonic timestamp in seconds.

        Returns:
            ``HandDetectionResult`` containing all detected hands and tracking status.
        """
        if self._closed:
            raise RuntimeError("HandDetector has already been closed.")

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.running_mode == vision.RunningMode.VIDEO:
            now_ms = int((time.perf_counter() if timestamp_s is None else timestamp_s) * 1000.0)
            if now_ms <= self._last_timestamp_ms:
                now_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = now_ms
            raw_result = self._landmarker.detect_for_video(mp_image, now_ms)
        else:
            raw_result = self._landmarker.detect(mp_image)

        hands: List[TrackedHand] = []
        if raw_result.hand_landmarks:
            for idx, lm_list in enumerate(raw_result.hand_landmarks):
                norm_coords = tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in lm_list)
                px_coords = tuple(
                    normalized_to_pixel(lm.x, lm.y, width, height) for lm in lm_list
                )

                handedness_label = "Right"
                score = 1.0
                if raw_result.handedness and idx < len(raw_result.handedness):
                    categories = raw_result.handedness[idx]
                    if categories:
                        handedness_label = categories[0].category_name or "Right"
                        score = float(categories[0].score)

                hands.append(
                    TrackedHand(
                        landmarks_norm=norm_coords,
                        landmarks_px=px_coords,
                        handedness=handedness_label,
                        score=score,
                    )
                )

        if hands:
            primary = self._select_primary_hand(hands)
            self._lost_frames = 0
            self._last_primary_hand = primary
            return HandDetectionResult(
                hands=tuple(hands),
                primary_hand=primary,
                is_tracked=True,
                is_grace_period=False,
                lost_frames=0,
            )

        # Handle temporary detection drop gracefully
        self._lost_frames += 1
        in_grace = (
            self._last_primary_hand is not None
            and self._lost_frames <= self.loss_grace_frames
        )
        if not in_grace:
            self._last_primary_hand = None

        return HandDetectionResult(
            hands=(),
            primary_hand=None,
            is_tracked=False,
            is_grace_period=in_grace,
            lost_frames=self._lost_frames,
        )

    def _select_primary_hand(self, hands: Sequence[TrackedHand]) -> TrackedHand:
        """Select the dominant drawing hand consistently across frames."""
        if len(hands) == 1:
            return hands[0]

        # Maintain continuity with the previously tracked handedness if present
        if self._last_primary_hand is not None:
            for hand in hands:
                if hand.handedness == self._last_primary_hand.handedness:
                    return hand

        # Otherwise choose the largest / closest hand in camera view
        return max(hands, key=lambda h: (h.hand_scale_norm, h.score))

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        hands: Sequence[TrackedHand],
        *,
        accent_bgr: Tuple[int, int, int] = (255, 212, 0),
        show_labels: bool = True,
    ) -> np.ndarray:
        """Render a clean 21-landmark hand skeleton overlay onto ``frame_bgr`` in place."""
        if not hands:
            return frame_bgr

        overlay = frame_bgr.copy()
        bone_color = (226, 232, 240)
        joint_color = (56, 189, 248)
        tip_indices = {
            HandLandmarkIndex.THUMB_TIP,
            HandLandmarkIndex.INDEX_FINGER_TIP,
            HandLandmarkIndex.MIDDLE_FINGER_TIP,
            HandLandmarkIndex.RING_FINGER_TIP,
            HandLandmarkIndex.PINKY_TIP,
        }

        for hand in hands:
            pts = hand.landmarks_px

            # Draw skeletal connections
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(
                    overlay,
                    pts[start_idx],
                    pts[end_idx],
                    bone_color,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

            # Draw 21 landmark joints
            for i, pt in enumerate(pts):
                if i == HandLandmarkIndex.INDEX_FINGER_TIP:
                    cv2.circle(overlay, pt, 8, accent_bgr, -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
                elif i == HandLandmarkIndex.THUMB_TIP:
                    cv2.circle(overlay, pt, 6, (180, 140, 255), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt, 8, (255, 255, 255), 1, cv2.LINE_AA)
                elif i in tip_indices:
                    cv2.circle(overlay, pt, 5, (248, 250, 252), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt, 6, joint_color, 1, cv2.LINE_AA)
                else:
                    cv2.circle(overlay, pt, 4, joint_color, -1, cv2.LINE_AA)

            # Subtle handedness badge near wrist
            if show_labels:
                wx, wy = hand.wrist_px
                label = f"{hand.handedness} ({int(hand.score * 100)}%)"
                text_origin = (max(8, wx - 42), min(frame_bgr.shape[0] - 10, wy + 28))
                cv2.putText(
                    overlay,
                    label,
                    text_origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (15, 23, 42),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    overlay,
                    label,
                    text_origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (241, 245, 249),
                    1,
                    cv2.LINE_AA,
                )

        cv2.addWeighted(overlay, 0.82, frame_bgr, 0.18, 0.0, dst=frame_bgr)
        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if not self._closed:
            try:
                self._landmarker.close()
            except Exception as exc:
                logger.warning("Error closing MediaPipe HandLandmarker: %s", exc)
            finally:
                self._closed = True

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
