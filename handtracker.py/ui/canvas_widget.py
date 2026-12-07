"""High-FPS viewport widget rendering live webcam feed, persistent canvas, and Air HUD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from config import AIR_HUD_HEIGHT_RATIO, COLOR_PALETTE, DEFAULT_BRUSH_COLOR, DEFAULT_BRUSH_SIZE
from core.drawing_engine import DrawingTool
from core.gesture_recognition import GestureType
from utils.coordinates import Point2D, clamp, point_in_rect


@dataclass(frozen=True)
class AirHudItem:
    """Interactive floating Air-HUD button positioned in normalized viewport space."""

    action_id: str
    label: str
    kind: str  # "color", "tool", "size", "action"
    rect_norm: Tuple[float, float, float, float]  # (x, y, w, h) in [0, 1]
    color_rgb: Optional[Tuple[int, int, int]] = None


class CanvasWidget(QWidget):
    """Displays the live webcam/canvas composite, Air-Pinch HUD, and virtual hand cursor."""

    mouse_stroke_point = Signal(float, float)  # normalized (x, y)
    mouse_stroke_ended = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 400)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setMouseTracking(True)

        self._view_mode: str = "overlay"  # "overlay" | "canvas" | "split"
        self._show_air_hud: bool = True

        # Stored QImage snapshots (backed by copied bytes to stay memory-safe across frames)
        self._composite_image: Optional[QImage] = None
        self._camera_image: Optional[QImage] = None
        self._clean_canvas_image: Optional[QImage] = None

        # Active cursor & tool telemetry
        self._cursor_norm: Optional[Point2D] = None
        self._gesture: GestureType = GestureType.NONE
        self._brush_color_rgb: Tuple[int, int, int] = DEFAULT_BRUSH_COLOR
        self._brush_size: int = DEFAULT_BRUSH_SIZE
        self._active_tool: DrawingTool = DrawingTool.BRUSH
        self._canvas_size: Tuple[int, int] = (1280, 720)
        self._hovered_hud_id: Optional[str] = None
        self._flashed_hud_id: Optional[str] = None

        # Camera status message (displayed when camera is stopped or unavailable)
        self._placeholder_title: str = "Initializing Camera..."
        self._placeholder_subtitle: str = "Starting OpenCV capture and MediaPipe hand tracking"

        # Toast feedback banner
        self._toast_text: str = ""
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._clear_hud_flash)

        # Mouse fallback drawing state
        self._mouse_drawing: bool = False
        self._active_draw_rect: QRectF = QRectF()

        # Precompute normalized Air HUD layout
        self._hud_items: List[AirHudItem] = self._build_air_hud_layout()

    @staticmethod
    def _build_air_hud_layout() -> List[AirHudItem]:
        """Build evenly spaced normalized hitboxes across the top Air-HUD bar."""
        items: List[AirHudItem] = []

        # 6 vivid color swatches + 6 utility actions = 12 buttons
        specs: List[Tuple[str, str, str, Optional[Tuple[int, int, int]]]] = []
        for swatch in COLOR_PALETTE[:6]:
            specs.append((f"color:{swatch.name}", swatch.name, "color", swatch.rgb))
        specs.extend(
            [
                ("tool:brush", "Brush", "tool", None),
                ("tool:eraser", "Eraser", "tool", None),
                ("size:dec", "Size -", "size", None),
                ("size:inc", "Size +", "size", None),
                ("action:undo", "Undo", "action", None),
                ("action:clear", "Clear", "action", None),
            ]
        )

        count = len(specs)
        margin_x = 0.025
        gap = 0.010
        usable_w = 1.0 - 2.0 * margin_x - gap * (count - 1)
        item_w = usable_w / count
        y = 0.018
        h = AIR_HUD_HEIGHT_RATIO - 0.026

        for i, (action_id, label, kind, rgb) in enumerate(specs):
            x = margin_x + i * (item_w + gap)
            items.append(
                AirHudItem(
                    action_id=action_id,
                    label=label,
                    kind=kind,
                    rect_norm=(x, y, item_w, h),
                    color_rgb=rgb,
                )
            )
        return items

    @staticmethod
    def _bgr_to_qimage(frame_bgr: np.ndarray) -> QImage:
        """Convert contiguous BGR NumPy array directly to Qt ``Format_BGR888`` QImage."""
        contiguous = np.ascontiguousarray(frame_bgr)
        h, w, ch = contiguous.shape
        bytes_per_line = ch * w
        return QImage(
            contiguous.data,
            w,
            h,
            bytes_per_line,
            QImage.Format.Format_BGR888,
        ).copy()

    def is_in_air_hud_zone(self, norm_x: float, norm_y: float) -> bool:
        """Return True if a normalized cursor point falls inside the top Air-HUD strip."""
        if not self._show_air_hud:
            return False
        return 0.0 <= norm_x <= 1.0 and 0.0 <= norm_y <= AIR_HUD_HEIGHT_RATIO + 0.015

    def hit_test_air_hud(self, norm_x: float, norm_y: float) -> Optional[AirHudItem]:
        """Return the ``AirHudItem`` beneath ``(norm_x, norm_y)``, if any."""
        if not self._show_air_hud:
            return None
        for item in self._hud_items:
            if point_in_rect((norm_x, norm_y), item.rect_norm):
                return item
        return None

    def set_view_mode(self, mode: str) -> None:
        """Switch display layout between ``overlay``, ``canvas``, and ``split``."""
        if mode in ("overlay", "canvas", "split"):
            self._view_mode = mode
            self.update()

    def set_show_air_hud(self, enabled: bool) -> None:
        """Show or hide the floating Air-Pinch HUD toolbar."""
        self._show_air_hud = bool(enabled)
        if not self._show_air_hud:
            self._hovered_hud_id = None
        self.update()

    def set_tool_state(
        self,
        *,
        color_rgb: Tuple[int, int, int],
        brush_size: int,
        tool: DrawingTool,
        canvas_size: Tuple[int, int],
    ) -> None:
        """Sync active drawing tool styling for the cursor reticle and HUD indicators."""
        self._brush_color_rgb = color_rgb
        self._brush_size = brush_size
        self._active_tool = tool
        self._canvas_size = canvas_size
        self.update()

    def set_placeholder(self, title: str, subtitle: str) -> None:
        """Display an informative empty/offline status when no video frames are active."""
        self._placeholder_title = title
        self._placeholder_subtitle = subtitle
        self._composite_image = None
        self._camera_image = None
        self._cursor_norm = None
        self._gesture = GestureType.NONE
        self.update()

    def flash_hud_item(self, action_id: str) -> None:
        """Briefly highlight an Air-HUD item after a successful pinch selection."""
        self._flashed_hud_id = action_id
        self._flash_timer.start(260)
        self.update()

    def show_toast(self, message: str, duration_ms: int = 2200) -> None:
        """Display a transient floating status pill at the bottom of the canvas."""
        self._toast_text = message
        self._toast_timer.start(duration_ms)
        self.update()

    def _clear_toast(self) -> None:
        self._toast_text = ""
        self.update()

    def _clear_hud_flash(self) -> None:
        self._flashed_hud_id = None
        self.update()

    def update_frame(
        self,
        *,
        composite_bgr: Optional[np.ndarray],
        camera_bgr: Optional[np.ndarray],
        clean_canvas_bgr: Optional[np.ndarray],
        cursor_norm: Optional[Point2D],
        gesture: GestureType,
        hovered_hud_id: Optional[str],
    ) -> None:
        """Receive fresh rendered frames and tracking overlay telemetry, then repaint."""
        if composite_bgr is not None:
            self._composite_image = self._bgr_to_qimage(composite_bgr)
        if camera_bgr is not None:
            self._camera_image = self._bgr_to_qimage(camera_bgr)
        if clean_canvas_bgr is not None:
            self._clean_canvas_image = self._bgr_to_qimage(clean_canvas_bgr)

        self._cursor_norm = cursor_norm
        self._gesture = gesture
        self._hovered_hud_id = hovered_hud_id
        self.update()

    # --- Geometry helpers ---

    @staticmethod
    def _fit_aspect_rect(container: QRectF, img_w: int, img_h: int) -> QRectF:
        if img_w <= 0 or img_h <= 0 or container.width() <= 0 or container.height() <= 0:
            return container
        scale = min(container.width() / img_w, container.height() / img_h)
        w = img_w * scale
        h = img_h * scale
        x = container.x() + (container.width() - w) * 0.5
        y = container.y() + (container.height() - h) * 0.5
        return QRectF(x, y, w, h)

    # --- Painting ---

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Deep studio backdrop
        painter.fillRect(self.rect(), QColor(11, 17, 32))

        outer_pad = 12.0
        viewport_bounds = QRectF(
            outer_pad,
            outer_pad,
            max(1.0, self.width() - 2.0 * outer_pad),
            max(1.0, self.height() - 2.0 * outer_pad),
        )

        if self._view_mode == "split" and self._camera_image and self._clean_canvas_image:
            self._paint_split_view(painter, viewport_bounds)
        elif self._view_mode == "canvas" and self._clean_canvas_image:
            self._paint_clean_canvas_view(painter, viewport_bounds)
        elif self._composite_image is not None:
            self._paint_overlay_view(painter, viewport_bounds)
        else:
            self._active_draw_rect = viewport_bounds
            self._paint_placeholder(painter, viewport_bounds)

        if self._toast_text:
            self._paint_toast(painter, viewport_bounds)

    def _paint_overlay_view(self, painter: QPainter, bounds: QRectF) -> None:
        assert self._composite_image is not None
        target = self._fit_aspect_rect(
            bounds,
            self._composite_image.width(),
            self._composite_image.height(),
        )
        self._active_draw_rect = target
        self._draw_framed_image(painter, target, self._composite_image)

        if self._show_air_hud:
            self._paint_air_hud(painter, target)
        if self._cursor_norm is not None:
            self._paint_cursor(painter, target)

    def _paint_clean_canvas_view(self, painter: QPainter, bounds: QRectF) -> None:
        assert self._clean_canvas_image is not None
        target = self._fit_aspect_rect(
            bounds,
            self._clean_canvas_image.width(),
            self._clean_canvas_image.height(),
        )
        self._active_draw_rect = target
        self._draw_framed_image(painter, target, self._clean_canvas_image)

        # Floating PiP live webcam preview in bottom-right corner
        if self._camera_image is not None:
            pip_w = min(260.0, target.width() * 0.24)
            pip_h = pip_w * (self._camera_image.height() / max(1, self._camera_image.width()))
            pip_rect = QRectF(
                target.right() - pip_w - 14.0,
                target.bottom() - pip_h - 14.0,
                pip_w,
                pip_h,
            )
            painter.setPen(QPen(QColor(56, 189, 248, 210), 2.0))
            painter.drawImage(pip_rect, self._camera_image)
            painter.drawRect(pip_rect)

        if self._show_air_hud:
            self._paint_air_hud(painter, target)
        if self._cursor_norm is not None:
            self._paint_cursor(painter, target)

    def _paint_split_view(self, painter: QPainter, bounds: QRectF) -> None:
        assert self._camera_image is not None and self._clean_canvas_image is not None
        gap = 10.0
        half_w = (bounds.width() - gap) * 0.5
        left_bounds = QRectF(bounds.x(), bounds.y(), half_w, bounds.height())
        right_bounds = QRectF(bounds.x() + half_w + gap, bounds.y(), half_w, bounds.height())

        left_rect = self._fit_aspect_rect(
            left_bounds,
            self._camera_image.width(),
            self._camera_image.height(),
        )
        right_rect = self._fit_aspect_rect(
            right_bounds,
            self._clean_canvas_image.width(),
            self._clean_canvas_image.height(),
        )
        self._active_draw_rect = right_rect

        self._draw_framed_image(painter, left_rect, self._camera_image)
        self._draw_framed_image(painter, right_rect, self._clean_canvas_image)

        # Panel tags
        self._paint_corner_tag(painter, left_rect, "LIVE CAMERA")
        self._paint_corner_tag(painter, right_rect, "VIRTUAL CANVAS")

        if self._show_air_hud:
            self._paint_air_hud(painter, left_rect)
        if self._cursor_norm is not None:
            self._paint_cursor(painter, left_rect)
            self._paint_cursor(painter, right_rect)

    @staticmethod
    def _draw_framed_image(painter: QPainter, rect: QRectF, image: QImage) -> None:
        painter.drawImage(rect, image)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(51, 65, 85), 1.5))
        painter.drawRect(rect)

    @staticmethod
    def _paint_corner_tag(painter: QPainter, rect: QRectF, text: str) -> None:
        tag_rect = QRectF(rect.x() + 10.0, rect.bottom() - 32.0, 124.0, 22.0)
        painter.setBrush(QColor(15, 23, 42, 195))
        painter.setPen(QPen(QColor(71, 85, 105), 1.0))
        painter.drawRoundedRect(tag_rect, 6.0, 6.0)
        font = QFont("Segoe UI", 8, QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(203, 213, 225))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_air_hud(self, painter: QPainter, target: QRectF) -> None:
        """Render the floating top Air-Pinch HUD controls over the video viewport."""
        strip_h = target.height() * AIR_HUD_HEIGHT_RATIO
        strip_rect = QRectF(target.x() + 8.0, target.y() + 6.0, target.width() - 16.0, strip_h)

        # Translucent glass backdrop
        painter.setBrush(QColor(15, 23, 42, 178))
        painter.setPen(QPen(QColor(71, 85, 105, 160), 1.0))
        painter.drawRoundedRect(strip_rect, 12.0, 12.0)

        font = QFont("Segoe UI", max(8, int(strip_h * 0.19)), QFont.Weight.DemiBold)
        painter.setFont(font)

        for item in self._hud_items:
            nx, ny, nw, nh = item.rect_norm
            r = QRectF(
                target.x() + nx * target.width(),
                target.y() + ny * target.height(),
                nw * target.width(),
                nh * target.height(),
            )

            is_hovered = item.action_id == self._hovered_hud_id
            is_flashed = item.action_id == self._flashed_hud_id
            is_selected = False
            if item.kind == "color" and item.color_rgb == self._brush_color_rgb:
                is_selected = self._active_tool == DrawingTool.BRUSH
            elif item.action_id == "tool:brush":
                is_selected = self._active_tool == DrawingTool.BRUSH
            elif item.action_id == "tool:eraser":
                is_selected = self._active_tool == DrawingTool.ERASER

            if item.kind == "color" and item.color_rgb is not None:
                bg = QColor(*item.color_rgb, 235)
                painter.setBrush(bg)
            elif is_flashed:
                painter.setBrush(QColor(16, 185, 129, 220))
            elif is_selected:
                painter.setBrush(QColor(14, 116, 144, 220))
            elif is_hovered:
                painter.setBrush(QColor(51, 65, 85, 235))
            else:
                painter.setBrush(QColor(30, 41, 59, 200))

            if is_flashed:
                pen = QPen(QColor(110, 231, 183), 2.6)
            elif is_hovered:
                pen = QPen(QColor(56, 189, 248), 2.5)
            elif is_selected:
                pen = QPen(QColor(248, 250, 252), 2.2)
            else:
                pen = QPen(QColor(100, 116, 139, 150), 1.0)

            painter.setPen(pen)
            painter.drawRoundedRect(r, 8.0, 8.0)

            if item.kind != "color":
                painter.setPen(QColor(248, 250, 252))
                painter.drawText(r, Qt.AlignmentFlag.AlignCenter, item.label)
            elif is_selected:
                # Subtle center dot on selected color swatch
                painter.setBrush(QColor(255, 255, 255, 230))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(r.center(), 4.0, 4.0)

    def _paint_cursor(self, painter: QPainter, target: QRectF) -> None:
        """Render an expressive virtual air-cursor synchronized with the current gesture."""
        assert self._cursor_norm is not None
        cx = target.x() + clamp(self._cursor_norm[0], 0.0, 1.0) * target.width()
        cy = target.y() + clamp(self._cursor_norm[1], 0.0, 1.0) * target.height()
        center = QPointF(cx, cy)

        scale_x = target.width() / max(1, self._canvas_size[0])
        brush_radius = max(5.0, (self._brush_size * 0.5) * scale_x)

        if self._gesture == GestureType.DRAW:
            if self._active_tool == DrawingTool.ERASER:
                r = max(10.0, brush_radius * 2.4)
                painter.setBrush(QColor(248, 250, 252, 45))
                painter.setPen(QPen(QColor(248, 250, 252), 2.0, Qt.PenStyle.DashLine))
                painter.drawEllipse(center, r, r)
            else:
                col = QColor(*self._brush_color_rgb)
                painter.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 170)))
                painter.setPen(QPen(QColor(255, 255, 255), 2.0))
                painter.drawEllipse(center, brush_radius, brush_radius)
                painter.setPen(QPen(QColor(15, 23, 42, 200), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(center, brush_radius + 2.0, brush_radius + 2.0)

        elif self._gesture == GestureType.SELECT:
            # Cyan targeting reticle
            painter.setBrush(QColor(56, 189, 248, 45))
            painter.setPen(QPen(QColor(56, 189, 248), 2.2))
            painter.drawEllipse(center, 15.0, 15.0)
            painter.setPen(QPen(QColor(248, 250, 252), 1.6))
            painter.drawLine(QPointF(cx - 21, cy), QPointF(cx - 10, cy))
            painter.drawLine(QPointF(cx + 10, cy), QPointF(cx + 21, cy))
            painter.drawLine(QPointF(cx, cy - 21), QPointF(cx, cy - 10))
            painter.drawLine(QPointF(cx, cy + 10), QPointF(cx, cy + 21))

        elif self._gesture == GestureType.PINCH:
            # Active pinch selection ring
            painter.setBrush(QColor(192, 132, 252, 110))
            painter.setPen(QPen(QColor(232, 121, 249), 2.8))
            painter.drawEllipse(center, 11.0, 11.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 210), 1.5))
            painter.drawEllipse(center, 18.0, 18.0)

        elif self._gesture == GestureType.STOP:
            # Amber stop/hold ring
            painter.setBrush(QColor(245, 158, 11, 60))
            painter.setPen(QPen(QColor(245, 158, 11), 2.2))
            painter.drawEllipse(center, 12.0, 12.0)
            painter.setBrush(QColor(245, 158, 11))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(QRectF(cx - 4.0, cy - 4.0, 8.0, 8.0))

        else:
            # Subtle idle indicator
            painter.setBrush(QColor(148, 163, 184, 70))
            painter.setPen(QPen(QColor(226, 232, 240, 160), 1.4))
            painter.drawEllipse(center, 8.0, 8.0)

    def _paint_placeholder(self, painter: QPainter, bounds: QRectF) -> None:
        painter.setBrush(QColor(15, 23, 42))
        painter.setPen(QPen(QColor(51, 65, 85), 1.5))
        painter.drawRoundedRect(bounds, 14.0, 14.0)

        title_font = QFont("Segoe UI", 18, QFont.Weight.DemiBold)
        sub_font = QFont("Segoe UI", 11)

        title_rect = QRectF(bounds.x(), bounds.center().y() - 34.0, bounds.width(), 32.0)
        sub_rect = QRectF(bounds.x(), bounds.center().y() + 4.0, bounds.width(), 28.0)

        painter.setFont(title_font)
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, self._placeholder_title)

        painter.setFont(sub_font)
        painter.setPen(QColor(148, 163, 184))
        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, self._placeholder_subtitle)

    def _paint_toast(self, painter: QPainter, bounds: QRectF) -> None:
        font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(self._toast_text) + 34
        toast_h = 34.0
        toast_rect = QRectF(
            bounds.center().x() - text_w * 0.5,
            bounds.bottom() - toast_h - 18.0,
            float(text_w),
            toast_h,
        )
        painter.setBrush(QColor(15, 23, 42, 232))
        painter.setPen(QPen(QColor(56, 189, 248, 210), 1.5))
        painter.drawRoundedRect(toast_rect, 17.0, 17.0)
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(toast_rect, Qt.AlignmentFlag.AlignCenter, self._toast_text)

    # --- Optional mouse drawing fallback (useful when camera is paused) ---

    def _widget_pos_to_norm(self, pos: QPointF) -> Optional[Point2D]:
        rect = self._active_draw_rect
        if rect.width() <= 0 or rect.height() <= 0 or not rect.contains(pos):
            return None
        nx = clamp((pos.x() - rect.x()) / rect.width(), 0.0, 1.0)
        ny = clamp((pos.y() - rect.y()) / rect.height(), 0.0, 1.0)
        return (nx, ny)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            norm = self._widget_pos_to_norm(event.position())
            if norm is not None:
                self._mouse_drawing = True
                self.mouse_stroke_point.emit(norm[0], norm[1])
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._mouse_drawing:
            norm = self._widget_pos_to_norm(event.position())
            if norm is not None:
                self.mouse_stroke_point.emit(norm[0], norm[1])
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._mouse_drawing:
            self._mouse_drawing = False
            self.mouse_stroke_ended.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)
