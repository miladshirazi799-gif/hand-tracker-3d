"""Modern desktop sidebar toolbar for tools, colors, brush settings, and camera controls."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_NAME,
    APP_SUBTITLE,
    CAMERA_RESOLUTIONS,
    COLOR_PALETTE,
    DEFAULT_BRUSH_COLOR,
    DEFAULT_BRUSH_SIZE,
    DEFAULT_MIRROR_CAMERA,
    MAX_BRUSH_SIZE,
    MIN_BRUSH_SIZE,
    ColorSwatch,
)
from core.camera import CameraDeviceInfo
from core.drawing_engine import DrawingTool


class BrushPreviewWidget(QWidget):
    """Compact live preview circle showing the active brush/eraser diameter and color."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._color = QColor(*DEFAULT_BRUSH_COLOR)
        self._size = DEFAULT_BRUSH_SIZE
        self._is_eraser = False
        self.setFixedSize(56, 56)

    def update_preview(self, rgb: Tuple[int, int, int], size: int, is_eraser: bool) -> None:
        """Update displayed brush preview attributes and repaint."""
        self._color = QColor(*rgb)
        self._size = size
        self._is_eraser = is_eraser
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Subtle dark backdrop circle
        painter.setBrush(QColor(15, 23, 42))
        painter.setPen(QPen(QColor(51, 65, 85), 1.5))
        painter.drawRoundedRect(2, 2, self.width() - 4, self.height() - 4, 10, 10)

        diameter = max(4, min(self.width() - 12, self._size))
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        radius = diameter / 2.0

        if self._is_eraser:
            painter.setBrush(QColor(226, 232, 240, 40))
            painter.setPen(QPen(QColor(248, 250, 252), 1.8, Qt.PenStyle.DashLine))
        else:
            painter.setBrush(self._color)
            painter.setPen(QPen(QColor(255, 255, 255, 160), 1.2))

        painter.drawEllipse(int(cx - radius), int(cy - radius), int(diameter), int(diameter))


class DrawingToolbar(QWidget):
    """Left-hand control panel for drawing tools, palette, view options, and camera setup."""

    color_changed = Signal(tuple)          # (r, g, b)
    brush_size_changed = Signal(int)
    tool_changed = Signal(object)          # DrawingTool
    undo_requested = Signal()
    redo_requested = Signal()
    clear_requested = Signal()
    save_requested = Signal(str)           # background mode: white/transparent/dark/composite
    view_mode_changed = Signal(str)        # overlay/canvas/split
    landmarks_toggled = Signal(bool)
    air_hud_toggled = Signal(bool)
    mirror_toggled = Signal(bool)
    camera_settings_changed = Signal(int, int, int)  # index, width, height
    camera_toggle_requested = Signal()
    refresh_cameras_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(296)
        self.setObjectName("SidebarContainer")

        self._active_color: Tuple[int, int, int] = DEFAULT_BRUSH_COLOR
        self._active_size: int = DEFAULT_BRUSH_SIZE
        self._active_tool: DrawingTool = DrawingTool.BRUSH
        self._swatch_buttons: List[Tuple[QPushButton, Tuple[int, int, int]]] = []
        self._camera_running: bool = False
        self._suppress_camera_signals: bool = False

        self._build_ui()
        self._refresh_swatch_styles()
        self._update_brush_preview()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setObjectName("SidebarScroll")

        content = QWidget()
        content.setObjectName("SidebarContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 16)
        layout.setSpacing(12)

        # Header
        header_box = QVBoxLayout()
        header_box.setSpacing(2)
        title = QLabel(APP_NAME)
        title.setObjectName("AppTitle")
        subtitle = QLabel(APP_SUBTITLE)
        subtitle.setObjectName("AppSubtitle")
        header_box.addWidget(title)
        header_box.addWidget(subtitle)
        layout.addLayout(header_box)

        # 1. Tools & Actions Card
        layout.addWidget(self._build_tools_card())

        # 2. Color Palette Card
        layout.addWidget(self._build_palette_card())

        # 3. Brush Size Card
        layout.addWidget(self._build_brush_size_card())

        # 4. View & Overlay Card
        layout.addWidget(self._build_view_card())

        # 5. Camera Config Card
        layout.addWidget(self._build_camera_card())

        # 6. Gesture Guide Card
        layout.addWidget(self._build_gesture_guide_card())

        layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll)

    @staticmethod
    def _create_card(title: str) -> Tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("ControlCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        heading = QLabel(title.upper())
        heading.setObjectName("CardHeading")
        v.addWidget(heading)
        return card, v

    def _build_tools_card(self) -> QFrame:
        card, v = self._create_card("Drawing Tools")

        # Brush / Eraser toggles
        tool_row = QHBoxLayout()
        tool_row.setSpacing(8)

        self._brush_btn = QPushButton("Brush (B)")
        self._brush_btn.setCheckable(True)
        self._brush_btn.setChecked(True)
        self._brush_btn.setObjectName("ModeButton")
        self._brush_btn.clicked.connect(lambda: self._on_tool_clicked(DrawingTool.BRUSH))

        self._eraser_btn = QPushButton("Eraser (E)")
        self._eraser_btn.setCheckable(True)
        self._eraser_btn.setObjectName("ModeButton")
        self._eraser_btn.clicked.connect(lambda: self._on_tool_clicked(DrawingTool.ERASER))

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_group.addButton(self._brush_btn)
        self._tool_group.addButton(self._eraser_btn)

        tool_row.addWidget(self._brush_btn)
        tool_row.addWidget(self._eraser_btn)
        v.addLayout(tool_row)

        # Undo / Redo / Clear row
        action_row = QHBoxLayout()
        action_row.setSpacing(6)

        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setToolTip("Undo last stroke (Ctrl+Z)")
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self.undo_requested.emit)

        self._redo_btn = QPushButton("Redo")
        self._redo_btn.setToolTip("Redo stroke (Ctrl+Y)")
        self._redo_btn.setEnabled(False)
        self._redo_btn.clicked.connect(self.redo_requested.emit)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.setObjectName("DangerButton")
        self._clear_btn.setToolTip("Clear entire canvas (C)")
        self._clear_btn.clicked.connect(self.clear_requested.emit)

        action_row.addWidget(self._undo_btn)
        action_row.addWidget(self._redo_btn)
        action_row.addWidget(self._clear_btn)
        v.addLayout(action_row)

        # Save PNG controls
        save_row = QHBoxLayout()
        save_row.setSpacing(6)
        self._export_bg_combo = QComboBox()
        self._export_bg_combo.addItem("White BG", "white")
        self._export_bg_combo.addItem("Transparent", "transparent")
        self._export_bg_combo.addItem("Dark BG", "dark")
        self._export_bg_combo.addItem("With Camera", "composite")
        self._export_bg_combo.setToolTip("PNG export background style")

        self._save_btn = QPushButton("Save PNG")
        self._save_btn.setObjectName("PrimaryButton")
        self._save_btn.setToolTip("Export drawing as PNG (Ctrl+S)")
        self._save_btn.clicked.connect(
            lambda: self.save_requested.emit(str(self._export_bg_combo.currentData()))
        )

        save_row.addWidget(self._export_bg_combo, 1)
        save_row.addWidget(self._save_btn, 1)
        v.addLayout(save_row)

        return card

    def _build_palette_card(self) -> QFrame:
        card, v = self._create_card("Color Palette")

        grid = QGridLayout()
        grid.setSpacing(8)
        for idx, swatch in enumerate(COLOR_PALETTE):
            btn = self._create_swatch_button(swatch)
            self._swatch_buttons.append((btn, swatch.rgb))
            grid.addWidget(btn, idx // 4, idx % 4, alignment=Qt.AlignmentFlag.AlignCenter)
        v.addLayout(grid)

        custom_btn = QPushButton("Custom Color...")
        custom_btn.clicked.connect(self._open_color_dialog)
        v.addWidget(custom_btn)

        return card

    def _create_swatch_button(self, swatch: ColorSwatch) -> QPushButton:
        btn = QPushButton()
        btn.setFixedSize(36, 36)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(swatch.name)
        btn.clicked.connect(lambda _checked=False, rgb=swatch.rgb: self._on_color_selected(rgb))
        return btn

    def _build_brush_size_card(self) -> QFrame:
        card, v = self._create_card("Brush Thickness")

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self._brush_preview = BrushPreviewWidget()
        top_row.addWidget(self._brush_preview)

        slider_col = QVBoxLayout()
        slider_col.setSpacing(4)

        label_row = QHBoxLayout()
        lbl = QLabel("Stroke Size")
        self._size_value_label = QLabel(f"{self._active_size} px")
        self._size_value_label.setObjectName("AccentValue")
        label_row.addWidget(lbl)
        label_row.addStretch(1)
        label_row.addWidget(self._size_value_label)
        slider_col.addLayout(label_row)

        self._size_slider = QSlider(Qt.Orientation.Horizontal)
        self._size_slider.setRange(MIN_BRUSH_SIZE, MAX_BRUSH_SIZE)
        self._size_slider.setValue(self._active_size)
        self._size_slider.valueChanged.connect(self._on_size_slider_changed)
        slider_col.addWidget(self._size_slider)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for label, preset_val in (("S", 4), ("M", 10), ("L", 20), ("XL", 34)):
            pbtn = QPushButton(label)
            pbtn.setObjectName("PresetButton")
            pbtn.setFixedHeight(24)
            pbtn.clicked.connect(lambda _checked=False, s=preset_val: self._size_slider.setValue(s))
            preset_row.addWidget(pbtn)
        slider_col.addLayout(preset_row)

        top_row.addLayout(slider_col, 1)
        v.addLayout(top_row)
        return card

    def _build_view_card(self) -> QFrame:
        card, v = self._create_card("Display & Overlays")

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_lbl = QLabel("View Mode")
        self._view_mode_combo = QComboBox()
        self._view_mode_combo.addItem("Live Overlay", "overlay")
        self._view_mode_combo.addItem("Clean Canvas", "canvas")
        self._view_mode_combo.addItem("Split View", "split")
        self._view_mode_combo.currentIndexChanged.connect(
            lambda: self.view_mode_changed.emit(str(self._view_mode_combo.currentData()))
        )
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self._view_mode_combo, 1)
        v.addLayout(mode_row)

        self._landmarks_cb = QCheckBox("Show 21 Hand Landmarks (L)")
        self._landmarks_cb.setChecked(True)
        self._landmarks_cb.toggled.connect(self.landmarks_toggled.emit)
        v.addWidget(self._landmarks_cb)

        self._air_hud_cb = QCheckBox("Show Air-Pinch HUD Bar")
        self._air_hud_cb.setChecked(True)
        self._air_hud_cb.toggled.connect(self.air_hud_toggled.emit)
        v.addWidget(self._air_hud_cb)

        self._mirror_cb = QCheckBox("Mirror Webcam Feed")
        self._mirror_cb.setChecked(DEFAULT_MIRROR_CAMERA)
        self._mirror_cb.toggled.connect(self.mirror_toggled.emit)
        v.addWidget(self._mirror_cb)

        return card

    def _build_camera_card(self) -> QFrame:
        card, v = self._create_card("Camera Configuration")

        cam_row = QHBoxLayout()
        cam_row.setSpacing(6)
        self._camera_combo = QComboBox()
        self._camera_combo.addItem("Camera 0", 0)
        self._camera_combo.currentIndexChanged.connect(self._emit_camera_settings)

        refresh_btn = QPushButton("Scan")
        refresh_btn.setFixedWidth(56)
        refresh_btn.setToolTip("Re-scan connected cameras")
        refresh_btn.clicked.connect(self.refresh_cameras_requested.emit)

        cam_row.addWidget(self._camera_combo, 1)
        cam_row.addWidget(refresh_btn)
        v.addLayout(cam_row)

        self._resolution_combo = QComboBox()
        for label, w, h in CAMERA_RESOLUTIONS:
            self._resolution_combo.addItem(label, (w, h))
        self._resolution_combo.currentIndexChanged.connect(self._emit_camera_settings)
        v.addWidget(self._resolution_combo)

        self._camera_toggle_btn = QPushButton("Stop Camera")
        self._camera_toggle_btn.setObjectName("CameraToggleButton")
        self._camera_toggle_btn.clicked.connect(self.camera_toggle_requested.emit)
        v.addWidget(self._camera_toggle_btn)

        return card

    def _build_gesture_guide_card(self) -> QFrame:
        card, v = self._create_card("Air Gesture Controls")
        guides = (
            ("Index Only", "Draw on canvas"),
            ("Index + Middle", "Selection & hover"),
            ("Thumb + Index Pinch", "Click Air HUD tool"),
            ("Closed Fist", "Stop drawing"),
        )
        for gesture_name, desc in guides:
            row = QHBoxLayout()
            row.setSpacing(6)
            g_lbl = QLabel(gesture_name)
            g_lbl.setObjectName("GestureKey")
            d_lbl = QLabel(desc)
            d_lbl.setObjectName("GestureDesc")
            d_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(g_lbl)
            row.addWidget(d_lbl, 1)
            v.addLayout(row)
        return card

    # --- Internal event handlers ---

    def _on_tool_clicked(self, tool: DrawingTool) -> None:
        self._active_tool = tool
        self._update_brush_preview()
        self.tool_changed.emit(tool)

    def _on_color_selected(self, rgb: Tuple[int, int, int]) -> None:
        self._active_color = rgb
        self._active_tool = DrawingTool.BRUSH
        self._brush_btn.setChecked(True)
        self._refresh_swatch_styles()
        self._update_brush_preview()
        self.color_changed.emit(rgb)

    def _open_color_dialog(self) -> None:
        initial = QColor(*self._active_color)
        chosen = QColorDialog.getColor(initial, self, "Choose Brush Color")
        if chosen.isValid():
            self._on_color_selected((chosen.red(), chosen.green(), chosen.blue()))

    def _on_size_slider_changed(self, value: int) -> None:
        self._active_size = int(value)
        self._size_value_label.setText(f"{self._active_size} px")
        self._update_brush_preview()
        self.brush_size_changed.emit(self._active_size)

    def _emit_camera_settings(self) -> None:
        if self._suppress_camera_signals:
            return
        cam_idx = self._camera_combo.currentData()
        res = self._resolution_combo.currentData()
        if cam_idx is None or res is None:
            return
        self.camera_settings_changed.emit(int(cam_idx), int(res[0]), int(res[1]))

    def _refresh_swatch_styles(self) -> None:
        for btn, rgb in self._swatch_buttons:
            is_selected = rgb == self._active_color and self._active_tool == DrawingTool.BRUSH
            border = "3px solid #F8FAFC" if is_selected else "2px solid rgba(148, 163, 184, 0.35)"
            btn.setStyleSheet(
                f"QPushButton {{"
                f"  background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]});"
                f"  border: {border};"
                f"  border-radius: 18px;"
                f"}}"
                f"QPushButton:hover {{ border: 2px solid #38BDF8; }}"
            )

    def _update_brush_preview(self) -> None:
        self._brush_preview.update_preview(
            self._active_color,
            self._active_size,
            self._active_tool == DrawingTool.ERASER,
        )

    # --- Public state synchronization methods (e.g., from air-pinch HUD or shortcuts) ---

    def set_active_color(self, rgb: Tuple[int, int, int]) -> None:
        """Sync UI swatch selection without re-emitting signals."""
        self._active_color = rgb
        self._active_tool = DrawingTool.BRUSH
        self._brush_btn.setChecked(True)
        self._refresh_swatch_styles()
        self._update_brush_preview()

    def set_active_tool(self, tool: DrawingTool) -> None:
        """Sync Brush/Eraser toggle buttons."""
        self._active_tool = tool
        if tool == DrawingTool.ERASER:
            self._eraser_btn.setChecked(True)
        else:
            self._brush_btn.setChecked(True)
        self._refresh_swatch_styles()
        self._update_brush_preview()

    def set_brush_size(self, size: int) -> None:
        """Sync brush thickness slider without triggering feedback loops."""
        clamped = max(MIN_BRUSH_SIZE, min(MAX_BRUSH_SIZE, int(size)))
        self._active_size = clamped
        self._size_slider.blockSignals(True)
        self._size_slider.setValue(clamped)
        self._size_slider.blockSignals(False)
        self._size_value_label.setText(f"{clamped} px")
        self._update_brush_preview()

    def set_undo_redo_state(self, can_undo: bool, can_redo: bool) -> None:
        """Enable or disable Undo and Redo buttons based on history depth."""
        self._undo_btn.setEnabled(can_undo)
        self._redo_btn.setEnabled(can_redo)

    def set_landmarks_checked(self, enabled: bool) -> None:
        """Sync landmarks checkbox."""
        self._landmarks_cb.blockSignals(True)
        self._landmarks_cb.setChecked(enabled)
        self._landmarks_cb.blockSignals(False)

    def set_camera_list(self, devices: List[CameraDeviceInfo], selected_index: int = 0) -> None:
        """Populate camera selector dropdown with discovered devices."""
        self._suppress_camera_signals = True
        try:
            self._camera_combo.clear()
            if not devices:
                self._camera_combo.addItem("No Camera Detected", -1)
            else:
                for dev in devices:
                    self._camera_combo.addItem(dev.display_label, dev.index)
                idx = self._camera_combo.findData(selected_index)
                if idx >= 0:
                    self._camera_combo.setCurrentIndex(idx)
        finally:
            self._suppress_camera_signals = False

    def set_camera_running(self, running: bool) -> None:
        """Update the Start/Stop camera button label and styling."""
        self._camera_running = running
        self._camera_toggle_btn.setText("Stop Camera" if running else "Start Camera")
        self._camera_toggle_btn.setProperty("running", running)
        self._camera_toggle_btn.style().unpolish(self._camera_toggle_btn)
        self._camera_toggle_btn.style().polish(self._camera_toggle_btn)

    def current_export_background(self) -> str:
        """Return currently selected PNG export background mode."""
        return str(self._export_bg_combo.currentData() or "white")
