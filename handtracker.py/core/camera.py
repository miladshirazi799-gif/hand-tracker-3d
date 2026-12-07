"""Webcam capture and device management powered by OpenCV."""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_MIRROR_CAMERA,
    FPS_SMOOTHING_ALPHA,
    MAX_CAMERA_PROBE_INDEX,
)
from utils.smoothing import ExponentialMovingAverage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraDeviceInfo:
    """Metadata describing an accessible camera device."""

    index: int
    name: str
    width: int
    height: int

    @property
    def display_label(self) -> str:
        """Human-friendly label for UI dropdown menus."""
        return f"{self.name} ({self.width}x{self.height})"


class CameraError(RuntimeError):
    """Raised when a camera device cannot be opened or configured."""


class CameraManager:
    """Manages webcam initialization, frame acquisition, mirroring, and cleanup."""

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = DEFAULT_CAMERA_WIDTH,
        height: int = DEFAULT_CAMERA_HEIGHT,
        fps: int = DEFAULT_CAMERA_FPS,
        mirror: bool = DEFAULT_MIRROR_CAMERA,
    ) -> None:
        self.camera_index = camera_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._fps_ema = ExponentialMovingAverage(alpha=FPS_SMOOTHING_ALPHA)
        self._last_frame_time: Optional[float] = None
        self._actual_width: int = width
        self._actual_height: int = height
        self._actual_fps: float = float(fps)

    @property
    def is_opened(self) -> bool:
        """Return True if the capture device is currently open."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def actual_resolution(self) -> Tuple[int, int]:
        """Return the negotiated ``(width, height)`` of the active stream."""
        return (self._actual_width, self._actual_height)

    @property
    def current_fps(self) -> float:
        """Return the smoothed measured capture frame rate."""
        return self._fps_ema.value

    @staticmethod
    def _preferred_backend() -> int:
        if sys.platform.startswith("win"):
            return cv2.CAP_DSHOW
        return cv2.CAP_ANY

    def open(self) -> bool:
        """Open and configure the webcam stream.

        Returns:
            True if the camera opened successfully, False otherwise.
        """
        self.release()

        backend = self._preferred_backend()
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            logger.debug(
                "Preferred backend failed for camera %d; retrying with CAP_ANY.",
                self.camera_index,
            )
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            logger.warning("Unable to open camera index %d.", self.camera_index)
            return False

        # Minimize capture latency and negotiate high-FPS format where supported
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        except Exception:
            pass

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))

        self._cap = cap
        self._actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.requested_width
        self._actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.requested_height
        self._actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(self.requested_fps)
        self._last_frame_time = None
        self._fps_ema.reset()

        logger.info(
            "Camera %d opened at %dx%d (target %.0f FPS).",
            self.camera_index,
            self._actual_width,
            self._actual_height,
            self._actual_fps,
        )
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Read a single BGR frame from the webcam.

        Returns:
            Tuple of ``(success, frame_bgr, timestamp_seconds)``.
        """
        if not self.is_opened or self._cap is None:
            return (False, None, time.perf_counter())

        ok, frame = self._cap.read()
        now = time.perf_counter()
        if not ok or frame is None:
            return (False, None, now)

        if self.mirror:
            frame = cv2.flip(frame, 1)

        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 1e-6:
                self._fps_ema.update(1.0 / dt)
        self._last_frame_time = now

        h, w = frame.shape[:2]
        self._actual_width = w
        self._actual_height = h
        return (True, frame, now)

    def reconfigure(
        self,
        *,
        camera_index: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        mirror: Optional[bool] = None,
    ) -> bool:
        """Update camera parameters and reopen the stream if capture settings changed."""
        needs_reopen = False
        if camera_index is not None and camera_index != self.camera_index:
            self.camera_index = camera_index
            needs_reopen = True
        if width is not None and width != self.requested_width:
            self.requested_width = width
            needs_reopen = True
        if height is not None and height != self.requested_height:
            self.requested_height = height
            needs_reopen = True
        if fps is not None and fps != self.requested_fps:
            self.requested_fps = fps
            needs_reopen = True
        if mirror is not None:
            self.mirror = mirror

        if needs_reopen or not self.is_opened:
            return self.open()
        return True

    def release(self) -> None:
        """Release the underlying OpenCV VideoCapture resource safely."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.warning("Error while releasing camera: %s", exc)
            finally:
                self._cap = None
                self._last_frame_time = None
                self._fps_ema.reset()

    @classmethod
    def enumerate_cameras(
        cls,
        max_index: int = MAX_CAMERA_PROBE_INDEX,
    ) -> List[CameraDeviceInfo]:
        """Probe system camera indices and return metadata for working devices."""
        devices: List[CameraDeviceInfo] = []
        backend = cls._preferred_backend()

        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened() and backend != cv2.CAP_ANY:
                cap.release()
                cap = cv2.VideoCapture(idx)

            if cap.isOpened():
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or DEFAULT_CAMERA_WIDTH
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or DEFAULT_CAMERA_HEIGHT
                devices.append(
                    CameraDeviceInfo(
                        index=idx,
                        name=f"Camera {idx}",
                        width=width,
                        height=height,
                    )
                )
            cap.release()

        return devices

    def __enter__(self) -> "CameraManager":
        if not self.open():
            raise CameraError(f"Failed to open camera index {self.camera_index}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
