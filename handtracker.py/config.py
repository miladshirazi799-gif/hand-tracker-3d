"""Central configuration constants and defaults for the AI Hand Tracking & Air Drawing app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# Application metadata
APP_NAME: str = "AirCanvas Studio"
APP_SUBTITLE: str = "AI Hand Tracking & Air Drawing"
APP_VERSION: str = "1.0.0"

# Project directories & assets
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
HAND_LANDMARKER_MODEL_PATH: Path = ASSETS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Camera defaults
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_CAMERA_WIDTH: int = 1280
DEFAULT_CAMERA_HEIGHT: int = 720
DEFAULT_CAMERA_FPS: int = 60
DEFAULT_MIRROR_CAMERA: bool = True
MAX_CAMERA_PROBE_INDEX: int = 6

CAMERA_RESOLUTIONS: Tuple[Tuple[str, int, int], ...] = (
    ("1280 x 720 (HD)", 1280, 720),
    ("960 x 540 (qHD)", 960, 540),
    ("640 x 480 (VGA)", 640, 480),
    ("1920 x 1080 (Full HD)", 1920, 1080),
)

# MediaPipe Hand Tracking configuration
MAX_NUM_HANDS: int = 2
MIN_DETECTION_CONFIDENCE: float = 0.65
MIN_PRESENCE_CONFIDENCE: float = 0.60
MIN_TRACKING_CONFIDENCE: float = 0.60
HAND_LOSS_GRACE_FRAMES: int = 8  # Frames to tolerate brief tracking drops

# Finger smoothing (One-Euro Filter)
SMOOTHING_MIN_CUTOFF: float = 1.6  # Higher = more responsive, lower = smoother when slow
SMOOTHING_BETA: float = 0.035      # Speed coefficient reducing lag during fast motion
SMOOTHING_D_CUTOFF: float = 1.0    # Derivative cutoff frequency

# Gesture recognition thresholds
# Normalized by hand scale (wrist -> middle MCP distance) for distance invariance
PINCH_THRESHOLD_RATIO: float = 0.36
PINCH_RELEASE_RATIO: float = 0.48
THUMB_EXTENDED_RATIO: float = 0.55
FINGER_CURL_RATIO: float = 1.05
GESTURE_STABILITY_FRAMES: int = 3
PINCH_COOLDOWN_SECONDS: float = 0.45

# Drawing engine defaults
DEFAULT_CANVAS_WIDTH: int = 1280
DEFAULT_CANVAS_HEIGHT: int = 720
DEFAULT_BRUSH_SIZE: int = 8
MIN_BRUSH_SIZE: int = 2
MAX_BRUSH_SIZE: int = 48
ERASER_SIZE_MULTIPLIER: float = 2.6
MAX_UNDO_HISTORY: int = 30
MIN_STROKE_POINT_DISTANCE: float = 1.5  # Pixels; suppresses micro-jitter stamps


@dataclass(frozen=True)
class ColorSwatch:
    """Represents a named color preset in RGB format."""

    name: str
    rgb: Tuple[int, int, int]

    @property
    def bgr(self) -> Tuple[int, int, int]:
        """Return color as OpenCV BGR tuple."""
        return (self.rgb[2], self.rgb[1], self.rgb[0])

    @property
    def hex_code(self) -> str:
        """Return CSS hex string (#RRGGBB)."""
        return f"#{self.rgb[0]:02X}{self.rgb[1]:02X}{self.rgb[2]:02X}"


COLOR_PALETTE: Tuple[ColorSwatch, ...] = (
    ColorSwatch("Cyan", (0, 212, 255)),
    ColorSwatch("Electric Blue", (59, 130, 246)),
    ColorSwatch("Violet", (168, 85, 247)),
    ColorSwatch("Rose", (244, 63, 94)),
    ColorSwatch("Amber", (245, 158, 11)),
    ColorSwatch("Emerald", (16, 185, 129)),
    ColorSwatch("White", (248, 250, 252)),
    ColorSwatch("Charcoal", (24, 24, 27)),
)

DEFAULT_BRUSH_COLOR: Tuple[int, int, int] = COLOR_PALETTE[0].rgb

# UI configuration
WINDOW_MIN_WIDTH: int = 1080
WINDOW_MIN_HEIGHT: int = 680
DEFAULT_WINDOW_WIDTH: int = 1420
DEFAULT_WINDOW_HEIGHT: int = 860
AIR_HUD_HEIGHT_RATIO: float = 0.11  # Top interactive zone height fraction for air-pinch selection
FPS_SMOOTHING_ALPHA: float = 0.15
