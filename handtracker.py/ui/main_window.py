"""Main application window and threaded real-time camera/tracking worker."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from config import (
    AIR_HUD_HEIGHT_RATIO,
    APP_NAME,
    APP_VERSION,
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_MIRROR_CAMERA,
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    FPS_SMOOTHING_ALPHA,
    MAX_BRUSH_SIZE,
    MIN_BRUSH_SIZE,
    WINDOW_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
)
from core.camera import CameraDeviceInfo, CameraManager
from core.drawing_engine import DrawingEngine, DrawingTool
from core.gesture_recognition import GestureRecognizer, GestureType
from core.hand_detection import HandDetector
from ui.canvas_widget import AirHudItem, CanvasWidget
from ui.toolbar import DrawingToolbar
from utils.coordinates import Point2D, normalized_to_canvas_float
from utils.smoothing import ExponentialMovingAverage, PointSmoother

logger = logging.getLogger(__name__)


APP_STYLESHEET = """
QMainWindow, QWidget#RootContainer {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#TopStatusBar {
    background-color: #0F172A;
    border-bottom: 1px solid #1E293B;
}

QWidget#SidebarContainer, QScrollArea#SidebarScroll, QWidget#SidebarContent {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}

QLabel#AppTitle {
    font-size: 18px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.3px;
}

QLabel#AppSubtitle {
    font-size: 11px;
    color: #94A3B8;
    margin-bottom: 4px;
}

QFrame#ControlCard {
    background-color: #162033;
    border: 1px solid #263449;
    border-radius: 10px;
}

QLabel#CardHeading {
    font-size: 10px;
    font-weight: 700;
    color: #64748B;
    letter-spacing: 1.0px;
}

QLabel#AccentValue {
    color: #38BDF8;
    font-weight: 700;
    font-family: "Consolas", "Segoe UI", monospace;
}

QLabel#GestureKey {
    color: #E2E8F0;
    font-weight: 600;
    font-size: 11px;
}

QLabel#GestureDesc {
    color: #94A3B8;
    font-size: 11px;
}

QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 6px 10px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #27364F;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #0F172A;
}

QPushButton:disabled {
    color: #475569;
    background-color: #131C2E;
    border-color: #1E293B;
}

QPushButton#ModeButton:checked {
    background-color: #0E7490;
    border-color: #22D3EE;
    color: #FFFFFF;
}

QPushButton#PrimaryButton {
    background-color: #0284C7;
    border-color: #38BDF8;
    color: #FFFFFF;
}

QPushButton#PrimaryButton:hover {
    background-color: #0369A1;
}

QPushButton#DangerButton {
    background-color: #3B1823;
    border-color: #881337;
    color: #FDA4AF;
}

QPushButton#DangerButton:hover {
    background-color: #4C1D2C;
    border-color: #F43F5E;
}

QPushButton#PresetButton {
    padding: 2px 6px;
    font-size: 11px;
    border-radius: 5px;
}

QPushButton#CameraToggleButton[running="true"] {
    background-color: #3B1823;
    border-color: #9F1239;
    color: #FECDD3;
}

QPushButton#CameraToggleButton[running="false"] {
    background-color: #064E3B;
    border-color: #10B981;
    color: #D1FAE5;
}

QComboBox {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 5px 8px;
}

QComboBox:hover {
    border-color: #38BDF8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #E2E8F0;
    selection-background-color: #0284C7;
    border: 1px solid #334155;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #0F172A;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #38BDF8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #0284C7;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QCheckBox {
    spacing: 8px;
    color: #CBD5E1;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0F172A;
}

QCheckBox::indicator:checked {
    background-color: #0284C7;
    border-color: #38BDF8;
}

QLabel#StatusPill {
    padding: 4px 12px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 700;
}

QLabel#MetricPill {
    background-color: #162033;
    border: 1px solid #263449;
    color: #CBD5E1;
    padding: 4px 10px;
    border-radius: 8px;
    font-family: "Consolas", "Segoe UI", monospace;
    font-size: 12px;
    font-weight: 600;
}

QScrollBar:vertical {
    background: #0F172A;
    width: 7px;
    border-radius: 3px;
}

QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 3px;
    min-height: 24px;
}
"""


@dataclass
class FramePacket:
    """Thread-safe payload emitted from the camera pipeline to the GUI thread."""

    composite_bgr: Optional[np.ndarray]
    camera_bgr: Optional[np.ndarray]
    clean_canvas_bgr: Optional[np.ndarray]
    cursor_norm: Optional[Point2D]
    gesture: GestureType
    is_tracked: bool
    is_grace_period: bool
    handedness: Optional[str]
    fps: float
    latency_ms: float
    resolution: Tuple[int, int]
    pinch_triggered: bool


class CameraPipelineWorker(QThread):
    """Dedicated background worker running webcam capture, MediaPipe, and gesture processing."""

    frame_ready = Signal(object)       # FramePacket
    camera_status = Signal(bool, str)  # running, status_message
    pipeline_error = Signal(str)

    def __init__(
        self,
        drawing_engine: DrawingEngine,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = DEFAULT_CAMERA_WIDTH,
        height: int = DEFAULT_CAMERA_HEIGHT,
        fps: int = DEFAULT_CAMERA_FPS,
        mirror: bool = DEFAULT_MIRROR_CAMERA,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._drawing_engine = drawing_engine

        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = fps
        self._mirror = mirror

        self._config_lock = threading.Lock()
        self._show_landmarks: bool = True
        self._air_hud_enabled: bool = True
        self._view_mode: str = "overlay"
        self._stop_event = threading.Event()
        self._reconfigure_event = threading.Event()
        self._ui_busy = threading.Event()

        self._last_camera_frame_lock = threading.Lock()
        self._last_camera_frame: Optional[np.ndarray] = None

    def set_show_landmarks(self, enabled: bool) -> None:
        """Toggle 21-landmark skeleton rendering."""
        with self._config_lock:
            self._show_landmarks = bool(enabled)

    def set_air_hud_enabled(self, enabled: bool) -> None:
        """Toggle top Air-HUD drawing-suppression zone."""
        with self._config_lock:
            self._air_hud_enabled = bool(enabled)

    def set_view_mode(self, mode: str) -> None:
        """Update active view mode to avoid unnecessary image renders."""
        with self._config_lock:
            self._view_mode = mode

    def set_mirror(self, mirror: bool) -> None:
        """Toggle horizontal camera mirroring."""
        with self._config_lock:
            self._mirror = bool(mirror)
            self._reconfigure_event.set()

    def reconfigure_camera(self, camera_index: int, width: int, height: int) -> None:
        """Request camera device or resolution reconfiguration safely from the GUI thread."""
        with self._config_lock:
            self._camera_index = int(camera_index)
            self._width = int(width)
            self._height = int(height)
            self._reconfigure_event.set()

    def mark_ui_frame_consumed(self) -> None:
        """Allow the worker to emit the next rendered frame packet."""
        self._ui_busy.clear()

    def get_last_camera_frame(self) -> Optional[np.ndarray]:
        """Return a thread-safe copy of the most recent raw webcam frame."""
        with self._last_camera_frame_lock:
            return None if self._last_camera_frame is None else self._last_camera_frame.copy()

    def request_stop(self) -> None:
        """Signal the processing loop to terminate cleanly."""
        self._stop_event.set()

    def run(self) -> None:
        """Execute the real-time capture -> detect -> recognize -> draw loop."""
        camera: Optional[CameraManager] = None
        detector: Optional[HandDetector] = None
        recognizer = GestureRecognizer()
        smoother = PointSmoother()
        fps_ema = ExponentialMovingAverage(alpha=FPS_SMOOTHING_ALPHA)
        latency_ema = ExponentialMovingAverage(alpha=0.2)

        try:
            with self._config_lock:
                cam_idx, req_w, req_h, req_fps, mirror = (
                    self._camera_index,
                    self._width,
                    self._height,
                    self._fps,
                    self._mirror,
                )

            camera = CameraManager(
                camera_index=cam_idx,
                width=req_w,
                height=req_h,
                fps=req_fps,
                mirror=mirror,
            )

            if not camera.open():
                self.camera_status.emit(
                    False,
                    f"Unable to open camera {cam_idx}. Check camera connection or permissions.",
                )
                return

            detector = HandDetector()
            res_w, res_h = camera.actual_resolution
            self._drawing_engine.resize(res_w, res_h)
            self.camera_status.emit(True, f"Camera {cam_idx} active ({res_w}x{res_h})")

            last_loop_ts = time.perf_counter()
            consecutive_read_failures = 0

            while not self._stop_event.is_set():
                # Apply pending camera reconfiguration on the worker thread
                if self._reconfigure_event.is_set():
                    self._reconfigure_event.clear()
                    with self._config_lock:
                        cam_idx, req_w, req_h, mirror = (
                            self._camera_index,
                            self._width,
                            self._height,
                            self._mirror,
                        )
                    ok = camera.reconfigure(
                        camera_index=cam_idx,
                        width=req_w,
                        height=req_h,
                        mirror=mirror,
                    )
                    if not ok:
                        self.camera_status.emit(
                            False,
                            f"Failed to switch to camera {cam_idx} ({req_w}x{req_h}).",
                        )
                        return
                    res_w, res_h = camera.actual_resolution
                    self._drawing_engine.resize(res_w, res_h)
                    smoother.reset()
                    recognizer.reset()
                    self._drawing_engine.end_stroke()
                    self.camera_status.emit(True, f"Camera {cam_idx} active ({res_w}x{res_h})")

                ok, frame_bgr, frame_ts = camera.read()
                if not ok or frame_bgr is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 30:
                        self.camera_status.emit(False, "Camera stream disconnected.")
                        return
                    self.msleep(10)
                    continue
                consecutive_read_failures = 0

                t_proc_start = time.perf_counter()

                with self._last_camera_frame_lock:
                    self._last_camera_frame = frame_bgr

                # 1. MediaPipe 21-landmark hand tracking
                det_result = detector.detect(frame_bgr, timestamp_s=frame_ts)

                # 2. Gesture recognition & graceful temporary hand-loss handling
                if det_result.is_tracked and det_result.primary_hand is not None:
                    gesture_res = recognizer.recognize(det_result.primary_hand, timestamp_s=frame_ts)
                elif det_result.is_grace_period:
                    # Brief dropout: pause drawing stroke without resetting UI abruptly
                    self._drawing_engine.end_stroke()
                    gesture_res = recognizer.recognize(None, timestamp_s=frame_ts)
                else:
                    self._drawing_engine.end_stroke()
                    smoother.reset()
                    gesture_res = recognizer.recognize(None, timestamp_s=frame_ts)

                # 3. Smooth finger coordinates (One-Euro filter)
                smoothed_norm: Optional[Point2D] = None
                if gesture_res.cursor_norm is not None:
                    smoothed_norm = smoother.update(gesture_res.cursor_norm, timestamp=frame_ts)

                with self._config_lock:
                    show_landmarks = self._show_landmarks
                    air_hud_enabled = self._air_hud_enabled
                    view_mode = self._view_mode

                # 4. Update persistent drawing engine
                in_hud = (
                    air_hud_enabled
                    and smoothed_norm is not None
                    and smoothed_norm[1] <= AIR_HUD_HEIGHT_RATIO + 0.015
                )
                if gesture_res.gesture == GestureType.DRAW and smoothed_norm is not None and not in_hud:
                    canvas_w, canvas_h = self._drawing_engine.size
                    pt = normalized_to_canvas_float(
                        smoothed_norm[0],
                        smoothed_norm[1],
                        canvas_w,
                        canvas_h,
                    )
                    self._drawing_engine.add_point(pt)
                else:
                    self._drawing_engine.end_stroke()

                # Measure CV/drawing processing latency and effective stream FPS
                now = time.perf_counter()
                latency_ms = latency_ema.update((now - t_proc_start) * 1000.0)
                dt = now - last_loop_ts
                last_loop_ts = now
                fps = fps_ema.update(1.0 / dt) if 1e-6 < dt < 0.5 else fps_ema.value

                # 5. Drop display emission if GUI is still painting previous frame,
                #    except on pinch rising edges so clicks are never missed.
                if self._ui_busy.is_set() and not gesture_res.pinch_triggered:
                    continue

                display_cam = frame_bgr.copy()
                if show_landmarks and det_result.hands:
                    HandDetector.draw_landmarks(
                        display_cam,
                        det_result.hands,
                        accent_bgr=self._drawing_engine.brush_color_bgr,
                    )

                composite_bgr: Optional[np.ndarray] = None
                clean_canvas_bgr: Optional[np.ndarray] = None
                camera_out: Optional[np.ndarray] = None

                if view_mode == "overlay":
                    composite_bgr = self._drawing_engine.composite_over(display_cam)
                elif view_mode == "canvas":
                    clean_canvas_bgr = self._drawing_engine.render_on_solid((248, 250, 252))
                    camera_out = display_cam
                else:  # split
                    clean_canvas_bgr = self._drawing_engine.render_on_solid((248, 250, 252))
                    camera_out = display_cam

                packet = FramePacket(
                    composite_bgr=composite_bgr,
                    camera_bgr=camera_out,
                    clean_canvas_bgr=clean_canvas_bgr,
                    cursor_norm=smoothed_norm,
                    gesture=gesture_res.gesture,
                    is_tracked=det_result.is_tracked,
                    is_grace_period=det_result.is_grace_period,
                    handedness=gesture_res.handedness,
                    fps=fps,
                    latency_ms=latency_ms,
                    resolution=camera.actual_resolution,
                    pinch_triggered=gesture_res.pinch_triggered,
                )
                self._ui_busy.set()
                self.frame_ready.emit(packet)

        except Exception as exc:
            logger.exception("Unhandled exception in camera pipeline worker.")
            self.pipeline_error.emit(str(exc))
        finally:
            self._drawing_engine.end_stroke()
            if detector is not None:
                detector.close()
            if camera is not None:
                camera.release()
            self.camera_status.emit(False, "Camera stopped.")


class MainWindow(QMainWindow):
    """Primary desktop application window coordinating UI, drawing engine, and camera worker."""

    def __init__(self, *, auto_start_camera: bool = True) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — AI Hand Tracking & Air Drawing")
        self.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
        self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)

        self._drawing_engine = DrawingEngine(
            width=DEFAULT_CAMERA_WIDTH,
            height=DEFAULT_CAMERA_HEIGHT,
        )
        self._worker: Optional[CameraPipelineWorker] = None
        self._camera_index: int = DEFAULT_CAMERA_INDEX
        self._camera_width: int = DEFAULT_CAMERA_WIDTH
        self._camera_height: int = DEFAULT_CAMERA_HEIGHT
        self._mirror_camera: bool = DEFAULT_MIRROR_CAMERA
        self._show_landmarks: bool = True
        self._air_hud_enabled: bool = True
        self._view_mode: str = "overlay"
        self._camera_running: bool = False

        self._build_ui()
        self._connect_signals()
        self._setup_shortcuts()
        self._sync_canvas_tool_state()

        if auto_start_camera:
            self._scan_cameras(select_current=True)
            self.start_camera()
        else:
            self._toolbar.set_camera_running(False)
            self._canvas.set_placeholder(
                "Camera Paused",
                "Click 'Start Camera' or draw directly on the canvas with your mouse",
            )

    def _build_ui(self) -> None:
        self.setStyleSheet(APP_STYLESHEET)

        root = QWidget()
        root.setObjectName("RootContainer")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Top telemetry bar
        root_layout.addWidget(self._build_status_bar())

        # Main workspace: sidebar + interactive viewport
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._toolbar = DrawingToolbar()
        self._canvas = CanvasWidget()

        body.addWidget(self._toolbar)
        body.addWidget(self._canvas, 1)
        root_layout.addLayout(body, 1)

        self.setCentralWidget(root)

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopStatusBar")
        bar.setFixedHeight(48)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(10)

        self._tracking_pill = QLabel("● Camera Initializing")
        self._tracking_pill.setObjectName("StatusPill")
        self._set_pill_style(self._tracking_pill, "#334155", "#E2E8F0")

        self._gesture_pill = QLabel("Gesture: No Hand")
        self._gesture_pill.setObjectName("StatusPill")
        self._set_pill_style(self._gesture_pill, "#1E293B", "#94A3B8")

        layout.addWidget(self._tracking_pill)
        layout.addWidget(self._gesture_pill)
        layout.addStretch(1)

        self._resolution_pill = QLabel("1280×720")
        self._resolution_pill.setObjectName("MetricPill")

        self._latency_pill = QLabel("0.0 ms")
        self._latency_pill.setObjectName("MetricPill")

        self._fps_pill = QLabel("0.0 FPS")
        self._fps_pill.setObjectName("MetricPill")

        layout.addWidget(self._resolution_pill)
        layout.addWidget(self._latency_pill)
        layout.addWidget(self._fps_pill)
        return bar

    @staticmethod
    def _set_pill_style(label: QLabel, bg_hex: str, fg_hex: str) -> None:
        label.setStyleSheet(
            f"background-color: {bg_hex}; color: {fg_hex}; "
            f"padding: 4px 12px; border-radius: 12px; font-weight: 700; font-size: 12px;"
        )

    def _connect_signals(self) -> None:
        self._toolbar.color_changed.connect(self._on_color_changed)
        self._toolbar.brush_size_changed.connect(self._on_brush_size_changed)
        self._toolbar.tool_changed.connect(self._on_tool_changed)
        self._toolbar.undo_requested.connect(self._on_undo)
        self._toolbar.redo_requested.connect(self._on_redo)
        self._toolbar.clear_requested.connect(self._on_clear)
        self._toolbar.save_requested.connect(self._on_save_png)
        self._toolbar.view_mode_changed.connect(self._on_view_mode_changed)
        self._toolbar.landmarks_toggled.connect(self._on_landmarks_toggled)
        self._toolbar.air_hud_toggled.connect(self._on_air_hud_toggled)
        self._toolbar.mirror_toggled.connect(self._on_mirror_toggled)
        self._toolbar.camera_settings_changed.connect(self._on_camera_settings_changed)
        self._toolbar.camera_toggle_requested.connect(self._on_camera_toggle)
        self._toolbar.refresh_cameras_requested.connect(lambda: self._scan_cameras(select_current=True))

        self._canvas.mouse_stroke_point.connect(self._on_mouse_stroke_point)
        self._canvas.mouse_stroke_ended.connect(self._on_mouse_stroke_ended)

    def _setup_shortcuts(self) -> None:
        def _bind(seq: str, slot) -> None:
            action = QAction(self)
            action.setShortcut(QKeySequence(seq))
            action.triggered.connect(slot)
            self.addAction(action)

        _bind("Ctrl+Z", self._on_undo)
        _bind("Ctrl+Y", self._on_redo)
        _bind("Ctrl+Shift+Z", self._on_redo)
        _bind("Ctrl+S", lambda: self._on_save_png(self._toolbar.current_export_background()))
        _bind("B", lambda: self._select_tool(DrawingTool.BRUSH))
        _bind("E", lambda: self._select_tool(DrawingTool.ERASER))
        _bind("C", self._on_clear)
        _bind("L", self._toggle_landmarks_shortcut)
        _bind("Space", self._on_camera_toggle)

    # --- Camera lifecycle ---

    def _scan_cameras(self, *, select_current: bool = False) -> None:
        was_running = self._camera_running
        if was_running:
            self.stop_camera()

        devices: List[CameraDeviceInfo] = CameraManager.enumerate_cameras()
        if devices:
            valid_indices = [d.index for d in devices]
            if not select_current or self._camera_index not in valid_indices:
                self._camera_index = devices[0].index
        self._toolbar.set_camera_list(devices, selected_index=self._camera_index)

        if was_running and devices:
            self.start_camera()

    def start_camera(self) -> None:
        """Start the background camera and MediaPipe tracking worker."""
        if self._worker is not None and self._worker.isRunning():
            return

        self._canvas.set_placeholder(
            "Starting Camera...",
            f"Opening camera {self._camera_index} at {self._camera_width}×{self._camera_height}",
        )
        self._worker = CameraPipelineWorker(
            drawing_engine=self._drawing_engine,
            camera_index=self._camera_index,
            width=self._camera_width,
            height=self._camera_height,
            fps=DEFAULT_CAMERA_FPS,
            mirror=self._mirror_camera,
            parent=self,
        )
        self._worker.set_show_landmarks(self._show_landmarks)
        self._worker.set_air_hud_enabled(self._air_hud_enabled)
        self._worker.set_view_mode(self._view_mode)

        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.camera_status.connect(self._on_camera_status)
        self._worker.pipeline_error.connect(self._on_pipeline_error)
        self._worker.start()

    def stop_camera(self) -> None:
        """Stop the background worker cleanly and release camera/MediaPipe resources."""
        if self._worker is not None:
            self._worker.request_stop()
            self._worker.wait(3000)
            self._worker.deleteLater()
            self._worker = None

        self._camera_running = False
        self._toolbar.set_camera_running(False)
        self._set_pill_style(self._tracking_pill, "#334155", "#CBD5E1")
        self._tracking_pill.setText("● Camera Stopped")
        self._set_pill_style(self._gesture_pill, "#1E293B", "#94A3B8")
        self._gesture_pill.setText("Gesture: No Hand")
        self._fps_pill.setText("0.0 FPS")
        self._latency_pill.setText("0.0 ms")

        # Keep persistent canvas visible in Clean Canvas view even if camera stops
        self._refresh_static_canvas_preview()

    def _refresh_static_canvas_preview(self) -> None:
        """Render the current persistent drawing canvas when camera is paused."""
        if not self._camera_running:
            clean = self._drawing_engine.render_on_solid((248, 250, 252))
            if self._drawing_engine.is_empty and self._view_mode == "overlay":
                self._canvas.set_placeholder(
                    "Camera Paused",
                    "Press Space or click 'Start Camera' to resume air drawing",
                )
            else:
                self._canvas.update_frame(
                    composite_bgr=clean,
                    camera_bgr=None,
                    clean_canvas_bgr=clean,
                    cursor_norm=None,
                    gesture=GestureType.NONE,
                    hovered_hud_id=None,
                )

    # --- Pipeline signal slots ---

    def _on_frame_ready(self, packet: FramePacket) -> None:
        hovered_item: Optional[AirHudItem] = None
        if packet.cursor_norm is not None and self._air_hud_enabled:
            hovered_item = self._canvas.hit_test_air_hud(
                packet.cursor_norm[0],
                packet.cursor_norm[1],
            )
            if packet.pinch_triggered and hovered_item is not None:
                self._trigger_air_hud_action(hovered_item)

        self._canvas.update_frame(
            composite_bgr=packet.composite_bgr,
            camera_bgr=packet.camera_bgr,
            clean_canvas_bgr=packet.clean_canvas_bgr,
            cursor_norm=packet.cursor_norm,
            gesture=packet.gesture,
            hovered_hud_id=None if hovered_item is None else hovered_item.action_id,
        )

        # Update status header pills
        self._update_status_indicators(packet)
        self._toolbar.set_undo_redo_state(
            self._drawing_engine.can_undo,
            self._drawing_engine.can_redo,
        )

        if self._worker is not None:
            self._worker.mark_ui_frame_consumed()

    def _update_status_indicators(self, packet: FramePacket) -> None:
        if packet.is_tracked:
            hand_txt = f" ({packet.handedness} Hand)" if packet.handedness else ""
            self._tracking_pill.setText(f"● Hand Tracked{hand_txt}")
            self._set_pill_style(self._tracking_pill, "#064E3B", "#6EE7B7")
        elif packet.is_grace_period:
            self._tracking_pill.setText("● Reacquiring Hand...")
            self._set_pill_style(self._tracking_pill, "#78350F", "#FDE68A")
        else:
            self._tracking_pill.setText("● No Hand Detected")
            self._set_pill_style(self._tracking_pill, "#1E293B", "#94A3B8")

        gesture_styles = {
            GestureType.DRAW: ("#065F46", "#A7F3D0"),
            GestureType.SELECT: ("#075985", "#BAE6FD"),
            GestureType.PINCH: ("#581C87", "#F5D0FE"),
            GestureType.STOP: ("#78350F", "#FDE68A"),
            GestureType.IDLE: ("#1E293B", "#CBD5E1"),
            GestureType.NONE: ("#1E293B", "#94A3B8"),
        }
        bg, fg = gesture_styles.get(packet.gesture, ("#1E293B", "#94A3B8"))
        self._gesture_pill.setText(f"Gesture: {packet.gesture.value}")
        self._set_pill_style(self._gesture_pill, bg, fg)

        self._fps_pill.setText(f"{packet.fps:4.1f} FPS")
        self._latency_pill.setText(f"{packet.latency_ms:4.1f} ms")
        self._resolution_pill.setText(f"{packet.resolution[0]}×{packet.resolution[1]}")

    def _on_camera_status(self, running: bool, message: str) -> None:
        self._camera_running = running
        self._toolbar.set_camera_running(running)
        if not running:
            self._set_pill_style(self._tracking_pill, "#7F1D1D", "#FECACA")
            self._tracking_pill.setText("● Camera Offline")
            self._canvas.set_placeholder("Camera Unavailable", message)
            self._canvas.show_toast(message, 3200)
        else:
            self._canvas.show_toast(message, 1800)

    def _on_pipeline_error(self, error_msg: str) -> None:
        self._canvas.set_placeholder("Pipeline Error", error_msg)
        self._canvas.show_toast(f"Error: {error_msg}", 4000)

    # --- Air-HUD pinch action dispatcher ---

    def _trigger_air_hud_action(self, item: AirHudItem) -> None:
        """Execute a tool/color selection triggered in mid-air by a thumb-index pinch."""
        self._canvas.flash_hud_item(item.action_id)

        if item.kind == "color" and item.color_rgb is not None:
            self._drawing_engine.set_color(item.color_rgb)
            self._toolbar.set_active_color(item.color_rgb)
            self._sync_canvas_tool_state()
            self._canvas.show_toast(f"Color: {item.label}")
        elif item.action_id == "tool:brush":
            self._select_tool(DrawingTool.BRUSH)
            self._canvas.show_toast("Tool: Brush")
        elif item.action_id == "tool:eraser":
            self._select_tool(DrawingTool.ERASER)
            self._canvas.show_toast("Tool: Eraser")
        elif item.action_id == "size:dec":
            new_size = max(MIN_BRUSH_SIZE, self._drawing_engine.brush_size - 4)
            self._drawing_engine.set_brush_size(new_size)
            self._toolbar.set_brush_size(new_size)
            self._sync_canvas_tool_state()
            self._canvas.show_toast(f"Brush Size: {new_size} px")
        elif item.action_id == "size:inc":
            new_size = min(MAX_BRUSH_SIZE, self._drawing_engine.brush_size + 4)
            self._drawing_engine.set_brush_size(new_size)
            self._toolbar.set_brush_size(new_size)
            self._sync_canvas_tool_state()
            self._canvas.show_toast(f"Brush Size: {new_size} px")
        elif item.action_id == "action:undo":
            self._on_undo()
        elif item.action_id == "action:clear":
            self._on_clear()

    # --- Toolbar & shortcut slots ---

    def _sync_canvas_tool_state(self) -> None:
        self._canvas.set_tool_state(
            color_rgb=self._drawing_engine.brush_color_rgb,
            brush_size=self._drawing_engine.brush_size,
            tool=self._drawing_engine.tool,
            canvas_size=self._drawing_engine.size,
        )

    def _on_color_changed(self, rgb: Tuple[int, int, int]) -> None:
        self._drawing_engine.set_color(rgb)
        self._sync_canvas_tool_state()

    def _on_brush_size_changed(self, size: int) -> None:
        self._drawing_engine.set_brush_size(size)
        self._sync_canvas_tool_state()

    def _on_tool_changed(self, tool: DrawingTool) -> None:
        self._drawing_engine.set_tool(tool)
        self._sync_canvas_tool_state()

    def _select_tool(self, tool: DrawingTool) -> None:
        self._drawing_engine.set_tool(tool)
        self._toolbar.set_active_tool(tool)
        self._sync_canvas_tool_state()

    def _on_undo(self) -> None:
        if self._drawing_engine.undo():
            self._toolbar.set_undo_redo_state(
                self._drawing_engine.can_undo,
                self._drawing_engine.can_redo,
            )
            self._canvas.show_toast("Undo")
            self._refresh_static_canvas_preview()

    def _on_redo(self) -> None:
        if self._drawing_engine.redo():
            self._toolbar.set_undo_redo_state(
                self._drawing_engine.can_undo,
                self._drawing_engine.can_redo,
            )
            self._canvas.show_toast("Redo")
            self._refresh_static_canvas_preview()

    def _on_clear(self) -> None:
        if self._drawing_engine.clear():
            self._toolbar.set_undo_redo_state(
                self._drawing_engine.can_undo,
                self._drawing_engine.can_redo,
            )
            self._canvas.show_toast("Canvas Cleared")
            self._refresh_static_canvas_preview()

    def _on_save_png(self, bg_mode: str) -> None:
        default_name = f"aircanvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        default_dir = str(Path.home() / "Pictures" / default_name)
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Drawing as PNG",
            default_dir,
            "PNG Images (*.png)",
        )
        if not filepath:
            return

        background: object = bg_mode
        if bg_mode == "composite":
            cam_frame = self._worker.get_last_camera_frame() if self._worker else None
            background = cam_frame if cam_frame is not None else "white"

        try:
            saved_path = self._drawing_engine.save_png(filepath, background=background)  # type: ignore[arg-type]
            self._canvas.show_toast(f"Saved: {saved_path.name}", 2800)
        except Exception as exc:
            logger.exception("Failed to export PNG.")
            self._canvas.show_toast(f"Save failed: {exc}", 3500)

    def _on_view_mode_changed(self, mode: str) -> None:
        self._view_mode = mode
        self._canvas.set_view_mode(mode)
        if self._worker is not None:
            self._worker.set_view_mode(mode)
        self._refresh_static_canvas_preview()

    def _on_landmarks_toggled(self, enabled: bool) -> None:
        self._show_landmarks = enabled
        if self._worker is not None:
            self._worker.set_show_landmarks(enabled)

    def _toggle_landmarks_shortcut(self) -> None:
        self._show_landmarks = not self._show_landmarks
        self._toolbar.set_landmarks_checked(self._show_landmarks)
        if self._worker is not None:
            self._worker.set_show_landmarks(self._show_landmarks)
        self._canvas.show_toast(
            f"Landmarks: {'Shown' if self._show_landmarks else 'Hidden'}",
            1500,
        )

    def _on_air_hud_toggled(self, enabled: bool) -> None:
        self._air_hud_enabled = enabled
        self._canvas.set_show_air_hud(enabled)
        if self._worker is not None:
            self._worker.set_air_hud_enabled(enabled)

    def _on_mirror_toggled(self, enabled: bool) -> None:
        self._mirror_camera = enabled
        if self._worker is not None:
            self._worker.set_mirror(enabled)

    def _on_camera_settings_changed(self, cam_index: int, width: int, height: int) -> None:
        if cam_index < 0:
            return
        self._camera_index = cam_index
        self._camera_width = width
        self._camera_height = height
        if self._worker is not None and self._worker.isRunning():
            self._worker.reconfigure_camera(cam_index, width, height)

    def _on_camera_toggle(self) -> None:
        if self._camera_running or (self._worker is not None and self._worker.isRunning()):
            self.stop_camera()
        else:
            self.start_camera()

    # --- Mouse fallback drawing slots ---

    def _on_mouse_stroke_point(self, norm_x: float, norm_y: float) -> None:
        canvas_w, canvas_h = self._drawing_engine.size
        pt = normalized_to_canvas_float(norm_x, norm_y, canvas_w, canvas_h)
        self._drawing_engine.add_point(pt)
        self._toolbar.set_undo_redo_state(
            self._drawing_engine.can_undo,
            self._drawing_engine.can_redo,
        )
        self._refresh_static_canvas_preview()

    def _on_mouse_stroke_ended(self) -> None:
        self._drawing_engine.end_stroke()
        self._refresh_static_canvas_preview()

    # --- Safe shutdown ---

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Ensure background threads, MediaPipe, and webcam devices release cleanly."""
        self.stop_camera()
        event.accept()
