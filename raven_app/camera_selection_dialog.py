"""Interactive 2D map and manual/automatic coverage selector dialog for post-SfM images."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QSizePolicy, QSlider, QSplitter, QTableWidgetItem, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CardWidget, CheckBox, ComboBox, DoubleSpinBox,
    FluentIcon, InfoBar, InfoBarPosition, LineEdit, PrimaryPushButton,
    PushButton, SmoothScrollArea, SpinBox, StrongBodyLabel, SubtitleLabel,
    TableWidget, ToolButton, isDarkTheme,
)

from raven_app.camera_selector import (
    SELECTION_FILE,
    CameraView,
    SelectionResult,
    evaluate_selection_coverage,
    export_filtered_colmap,
    load_camera_selection,
    load_dataset_cameras,
    normalize_image_name,
    save_camera_selection,
    select_cameras,
)
from raven_app.i18n import tr

_STREAM_COLORS = (
    QColor("#00b4d8"),  # cam0 - cyan
    QColor("#f59e0b"),  # cam1 - amber
    QColor("#10b981"),  # cam2 - emerald
    QColor("#a855f7"),  # cam3 - purple
    QColor("#f43f5e"),  # cam4 - rose
)


class CameraCoverageCanvas(QWidget):
    """Interactive 2D top-down XY map showing LiDAR background, camera poses, FOV wedges, and crop box."""

    camera_clicked = pyqtSignal(str)
    camera_toggled = pyqtSignal(str)
    box_selected = pyqtSignal(list)
    cropbox_changed = pyqtSignal(float, float, float, float)

    TOOL_TOGGLE = "toggle"
    TOOL_BOX = "box"
    TOOL_CROPBOX = "cropbox"
    TOOL_PAN = "pan"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 420)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._views: list[CameraView] = []
        self._view_by_name: dict[str, CameraView] = {}
        self._enabled: set[str] = set()
        self._preview_set: set[str] | None = None
        self._cloud_xy: np.ndarray | None = None
        self._active_name: str | None = None
        self._hide_disabled = False
        self._tool_mode = self.TOOL_TOGGLE
        self._cropbox_xy: tuple[float, float, float, float] | None = None
        self._hud_text = ""

        # World <-> screen transform: screen = center + ((world_x - wx0)*scale, -(world_y - wy0)*scale)
        self._wx0 = 0.0
        self._wy0 = 0.0
        self._scale = 20.0
        self._drag_kind: str | None = None
        self._drag_start = QPointF()
        self._drag_current = QPointF()
        self._pan_origin_w = (0.0, 0.0)

    def set_data(
        self,
        views: list[CameraView],
        cloud_xy: np.ndarray | None,
        enabled: set[str],
    ) -> None:
        self._views = list(views)
        self._view_by_name = {v.name: v for v in views}
        self._enabled = set(enabled)
        self._preview_set = None
        self._cloud_xy = cloud_xy[:, :2].copy() if cloud_xy is not None and len(cloud_xy) else None
        self._active_name = views[0].name if views else None
        self.fit_view()

    def set_enabled_names(self, enabled: set[str]) -> None:
        self._enabled = set(enabled)
        self.update()

    def set_preview_names(self, preview: set[str] | None) -> None:
        self._preview_set = set(preview) if preview is not None else None
        self.update()

    def set_active_name(self, name: str | None) -> None:
        self._active_name = name
        self.update()

    def set_hide_disabled(self, hide: bool) -> None:
        self._hide_disabled = bool(hide)
        self.update()

    def set_tool_mode(self, mode: str) -> None:
        self._tool_mode = mode
        if mode == self.TOOL_PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif mode in (self.TOOL_BOX, self.TOOL_CROPBOX):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_cropbox_xy(self, bounds: tuple[float, float, float, float] | None) -> None:
        self._cropbox_xy = bounds
        self.update()

    def set_hud_text(self, text: str) -> None:
        self._hud_text = text
        self.update()

    def fit_view(self) -> None:
        pts_list = []
        if self._views:
            pts_list.append(np.asarray([v.C[:2] for v in self._views], dtype=np.float64))
        if self._cloud_xy is not None and len(self._cloud_xy):
            pts_list.append(self._cloud_xy)
        if not pts_list:
            self._wx0, self._wy0, self._scale = 0.0, 0.0, 20.0
            self.update()
            return
        all_xy = np.vstack(pts_list)
        xmin, ymin = np.min(all_xy, axis=0)
        xmax, ymax = np.max(all_xy, axis=0)
        span_x = max(float(xmax - xmin), 1.0)
        span_y = max(float(ymax - ymin), 1.0)
        self._wx0 = 0.5 * float(xmin + xmax)
        self._wy0 = 0.5 * float(ymin + ymax)
        pad_w = max(self.width() - 48, 120)
        pad_h = max(self.height() - 48, 120)
        self._scale = min(pad_w / span_x, pad_h / span_y)
        self.update()

    def _world_to_screen(self, wx: float, wy: float) -> QPointF:
        cx, cy = self.width() * 0.5, self.height() * 0.5
        return QPointF(cx + (wx - self._wx0) * self._scale, cy - (wy - self._wy0) * self._scale)

    def _screen_to_world(self, pos: QPointF) -> tuple[float, float]:
        cx, cy = self.width() * 0.5, self.height() * 0.5
        wx = self._wx0 + (pos.x() - cx) / max(self._scale, 1e-6)
        wy = self._wy0 - (pos.y() - cy) / max(self._scale, 1e-6)
        return wx, wy

    def _stream_color(self, cam: str) -> QColor:
        digits = "".join(ch for ch in cam if ch.isdigit())
        idx = int(digits) if digits else 0
        return _STREAM_COLORS[idx % len(_STREAM_COLORS)]

    def _pick_nearest_camera(self, pos: QPointF, max_px: float = 16.0) -> CameraView | None:
        best: CameraView | None = None
        best_d2 = max_px * max_px
        for v in self._views:
            if self._hide_disabled and v.name not in self._enabled:
                continue
            sp = self._world_to_screen(float(v.C[0]), float(v.C[1]))
            d2 = (sp.x() - pos.x()) ** 2 + (sp.y() - pos.y()) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best = v
        return best

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        pos = event.position()
        wx_before, wy_before = self._screen_to_world(pos)
        self._scale = max(0.5, min(2000.0, self._scale * factor))
        wx_after, wy_after = self._screen_to_world(pos)
        self._wx0 += wx_before - wx_after
        self._wy0 += wy_before - wy_after
        self.update()

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
            event.button() == Qt.MouseButton.LeftButton and self._tool_mode == self.TOOL_PAN
        ):
            self._drag_kind = "pan"
            self._drag_start = pos
            self._pan_origin_w = (self._wx0, self._wy0)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self._tool_mode == self.TOOL_CROPBOX:
                self._drag_kind = "cropbox"
                self._drag_start = pos
                self._drag_current = pos
                self.update()
                return
            if self._tool_mode == self.TOOL_BOX or (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._drag_kind = "box"
                self._drag_start = pos
                self._drag_current = pos
                self.update()
                return
            hit = self._pick_nearest_camera(pos)
            if hit is not None:
                self.camera_clicked.emit(hit.name)
                self.camera_toggled.emit(hit.name)
                return

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._drag_kind == "pan":
            dx = (pos.x() - self._drag_start.x()) / max(self._scale, 1e-6)
            dy = (pos.y() - self._drag_start.y()) / max(self._scale, 1e-6)
            self._wx0 = self._pan_origin_w[0] - dx
            self._wy0 = self._pan_origin_w[1] + dy
            self.update()
        elif self._drag_kind in ("box", "cropbox"):
            self._drag_current = pos
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_kind == "pan":
            self._drag_kind = None
            self.set_tool_mode(self._tool_mode)
            return
        if self._drag_kind == "box":
            rect = QRectF(self._drag_start, self._drag_current).normalized()
            self._drag_kind = None
            if rect.width() > 4 or rect.height() > 4:
                names = [
                    v.name for v in self._views
                    if rect.contains(self._world_to_screen(float(v.C[0]), float(v.C[1])))
                ]
                self.box_selected.emit(names)
            self.update()
            return
        if self._drag_kind == "cropbox":
            rect = QRectF(self._drag_start, self._drag_current).normalized()
            self._drag_kind = None
            if rect.width() > 6 and rect.height() > 6:
                x0, y1 = self._screen_to_world(rect.topLeft())
                x1, y0 = self._screen_to_world(rect.bottomRight())
                xmin, xmax = min(x0, x1), max(x0, x1)
                ymin, ymax = min(y0, y1), max(y0, y1)
                self._cropbox_xy = (xmin, ymin, xmax, ymax)
                self.cropbox_changed.emit(xmin, ymin, xmax, ymax)
            self.update()

    def paintEvent(self, _event):
        dark = isDarkTheme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        bg = QColor("#0d131a") if dark else QColor("#f3f6fa")
        painter.fillRect(self.rect(), bg)

        # 1. Subsampled LiDAR XY cloud backdrop
        if self._cloud_xy is not None and len(self._cloud_xy):
            cloud_col = QColor(120, 165, 200, 70) if dark else QColor(70, 95, 120, 65)
            painter.setPen(QPen(cloud_col, 1.8))
            cx, cy = self.width() * 0.5, self.height() * 0.5
            pts_x = cx + (self._cloud_xy[:, 0] - self._wx0) * self._scale
            pts_y = cy - (self._cloud_xy[:, 1] - self._wy0) * self._scale
            step = max(1, len(pts_x) // 8000)
            qpts = [
                QPointF(float(px), float(py))
                for px, py in zip(pts_x[::step], pts_y[::step])
                if -10 <= px <= self.width() + 10 and -10 <= py <= self.height() + 10
            ]
            if qpts:
                painter.drawPoints(QPolygonF(qpts))

        # 2. Trajectory polyline per camera stream
        by_cam: dict[str, list[CameraView]] = {}
        for v in self._views:
            by_cam.setdefault(v.cam, []).append(v)
        traj_pen = QPen(QColor(150, 175, 200, 75) if dark else QColor(100, 120, 140, 80), 1.2)
        painter.setPen(traj_pen)
        for cam_views in by_cam.values():
            if len(cam_views) < 2:
                continue
            path = QPainterPath()
            first = self._world_to_screen(float(cam_views[0].C[0]), float(cam_views[0].C[1]))
            path.moveTo(first)
            for v in cam_views[1:]:
                path.lineTo(self._world_to_screen(float(v.C[0]), float(v.C[1])))
            painter.drawPath(path)

        # 3. Crop Box ROI
        if self._cropbox_xy is not None:
            xmin, ymin, xmax, ymax = self._cropbox_xy
            tl = self._world_to_screen(xmin, ymax)
            br = self._world_to_screen(xmax, ymin)
            box_rect = QRectF(tl, br).normalized()
            painter.setPen(QPen(QColor("#22c55e"), 1.8, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(34, 197, 94, 32))
            painter.drawRect(box_rect)

        # 4. Camera frustums & markers
        for v in self._views:
            is_enabled = v.name in self._enabled
            if self._hide_disabled and not is_enabled:
                continue
            sp = self._world_to_screen(float(v.C[0]), float(v.C[1]))
            if sp.x() < -24 or sp.x() > self.width() + 24 or sp.y() < -24 or sp.y() > self.height() + 24:
                continue

            base_col = self._stream_color(v.cam)
            is_preview = self._preview_set is not None and v.name in self._preview_set
            is_active = v.name == self._active_name

            if is_enabled:
                # Draw subtle FOV wedge
                fx, fy = float(v.forward[0]), float(v.forward[1])
                ang = math.atan2(-fy, fx)  # screen y is inverted
                wedge_r = 18.0
                hfov_deg = min(80.0, math.degrees(v.half_fov_rad))
                wedge_col = QColor(base_col)
                wedge_col.setAlpha(45 if not is_active else 95)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(wedge_col)
                wrect = QRectF(sp.x() - wedge_r, sp.y() - wedge_r, wedge_r * 2.0, wedge_r * 2.0)
                start_deg = math.degrees(-ang) - hfov_deg
                painter.drawPie(wrect, int(start_deg * 16), int(hfov_deg * 2.0 * 16))

                painter.setPen(QPen(QColor("#ffffff") if is_active else base_col.darker(120), 1.8 if is_active else 1.2))
                painter.setBrush(base_col)
                r_dot = 5.4 if is_active else 4.2
                painter.drawEllipse(sp, r_dot, r_dot)
            else:
                dim = QColor(125, 135, 148, 120) if dark else QColor(145, 155, 168, 140)
                painter.setPen(QPen(dim, 1.1))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(sp, 3.0, 3.0)

            if is_preview and not is_enabled:
                painter.setPen(QPen(QColor("#38bdf8"), 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(sp, 6.0, 6.0)

            if is_active:
                painter.setPen(QPen(QColor("#ffffff") if dark else QColor("#111827"), 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(sp, 8.5, 8.5)

        # 5. Active drag rectangle
        if self._drag_kind in ("box", "cropbox"):
            rect = QRectF(self._drag_start, self._drag_current).normalized()
            col = QColor("#38bdf8") if self._drag_kind == "box" else QColor("#22c55e")
            painter.setPen(QPen(col, 1.5, Qt.PenStyle.DashLine))
            fill = QColor(col)
            fill.setAlpha(35)
            painter.setBrush(fill)
            painter.drawRect(rect)

        # 6. Scale bar & HUD
        if self._hud_text:
            painter.setPen(QColor("#e2e8f0") if dark else QColor("#1e293b"))
            painter.drawText(12, 22, self._hud_text)

        # Scale bar bottom-left
        target_px = 80.0
        raw_m = target_px / max(self._scale, 1e-6)
        nice_m = 1.0
        for cand in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
            if cand >= raw_m * 0.7:
                nice_m = cand
                break
        bar_px = nice_m * self._scale
        bx, by = 14.0, self.height() - 16.0
        painter.setPen(QPen(QColor("#cbd5e1") if dark else QColor("#334155"), 2.0))
        painter.drawLine(QPointF(bx, by), QPointF(bx + bar_px, by))
        painter.drawText(QPointF(bx, by - 5.0), f"{nice_m:g} m")


class CameraSelectionDialog(QDialog):
    """Interactive visual selector for automatic & manual post-SfM image coverage filtering."""

    def __init__(self, dataset_dir: str | Path | None = None, parent=None, *, initial_mode: str = "auto"):
        super().__init__(parent)
        self.setWindowTitle(tr("Smart Image Coverage Selector"))
        self.resize(1160, 760)
        self.setMinimumSize(940, 620)
        try:
            from raven_app.theme_manager import update_global_theme_stylesheet
            update_global_theme_stylesheet()
        except Exception:
            pass

        self._dataset_dir: Path | None = Path(dataset_dir).resolve() if dataset_dir else None
        self._views: list[CameraView] = []
        self._view_by_name: dict[str, CameraView] = {}
        self._cloud_xyz: np.ndarray | None = None
        self._meta: dict[str, Any] = {}
        self._enabled: set[str] = set()
        self._last_box_names: list[str] = []
        self._last_result: SelectionResult | None = None
        self._saved_path: Path | None = None
        self._syncing_table = False

        self._build_ui(initial_mode)
        if self._dataset_dir is not None and self._dataset_dir.is_dir():
            self.dataset_input.setText(str(self._dataset_dir))
            self._load_dataset(self._dataset_dir)

    def _build_ui(self, initial_mode: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header + dataset selector
        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.lbl_title = SubtitleLabel(tr("Image Selection by Coverage (Post-SfM)"), self)
        self.lbl_sub = CaptionLabel(
            tr("SfM always keeps 100% of frames. Reduce redundant images here to speed up Colorization, 3DGS training, and OpenMVS."),
            self,
        )
        title_box.addWidget(self.lbl_title)
        title_box.addWidget(self.lbl_sub)
        top_row.addLayout(title_box, 1)

        self.dataset_input = LineEdit(self)
        self.dataset_input.setPlaceholderText(tr("Run output, colmap_3dgs, or .lc360 folder..."))
        self.dataset_input.setMinimumWidth(260)
        self.btn_browse = PushButton(tr("Browse"), self, icon=FluentIcon.FOLDER)
        self.btn_browse.clicked.connect(self._browse_dataset)
        self.btn_reload = ToolButton(FluentIcon.SYNC, self)
        self.btn_reload.setToolTip(tr("Reload dataset"))
        self.btn_reload.clicked.connect(self._reload_from_input)
        top_row.addWidget(self.dataset_input)
        top_row.addWidget(self.btn_browse)
        top_row.addWidget(self.btn_reload)
        root.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # ---------------- Left Pane: 2D Map + Toolbar + Inspector ----------------
        left_widget = QWidget(splitter)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        map_bar = QHBoxLayout()
        map_bar.setSpacing(6)
        self.btn_fit = PushButton(tr("Fit View"), left_widget, icon=FluentIcon.FIT_PAGE)
        self.btn_fit.clicked.connect(lambda: self.canvas.fit_view())
        self.tool_combo = ComboBox(left_widget)
        self.tool_combo.addItem(tr("Click: Toggle Image"), userData=CameraCoverageCanvas.TOOL_TOGGLE)
        self.tool_combo.addItem(tr("Drag: Box Select"), userData=CameraCoverageCanvas.TOOL_BOX)
        self.tool_combo.addItem(tr("Drag: Crop Box ROI"), userData=CameraCoverageCanvas.TOOL_CROPBOX)
        self.tool_combo.addItem(tr("Drag: Pan Map"), userData=CameraCoverageCanvas.TOOL_PAN)
        self.tool_combo.currentIndexChanged.connect(self._on_tool_changed)
        self.chk_hide_disabled = CheckBox(tr("Hide disabled"), left_widget)
        self.chk_hide_disabled.toggled.connect(self.canvas_hide_disabled_changed)
        map_bar.addWidget(self.btn_fit)
        map_bar.addWidget(self.tool_combo)
        map_bar.addWidget(self.chk_hide_disabled)
        map_bar.addStretch()
        left_layout.addLayout(map_bar)

        self.canvas = CameraCoverageCanvas(left_widget)
        self.canvas.camera_clicked.connect(self._on_canvas_camera_clicked)
        self.canvas.camera_toggled.connect(self._on_canvas_camera_toggled)
        self.canvas.box_selected.connect(self._on_canvas_box_selected)
        self.canvas.cropbox_changed.connect(self._on_canvas_cropbox_changed)
        left_layout.addWidget(self.canvas, 1)

        # Bottom thumbnail & camera inspector strip
        insp_card = CardWidget(left_widget)
        insp_layout = QHBoxLayout(insp_card)
        insp_layout.setContentsMargins(10, 8, 10, 8)
        insp_layout.setSpacing(10)
        self.thumb_label = QLabel(insp_card)
        self.thumb_label.setFixedSize(120, 90)
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet("background: rgba(128,128,128,0.14); border-radius: 6px;")
        self.thumb_label.setText(tr("No preview"))
        insp_layout.addWidget(self.thumb_label)

        insp_text = QVBoxLayout()
        insp_text.setSpacing(3)
        self.insp_name = StrongBodyLabel(tr("Select a camera on the map or table"), insp_card)
        self.insp_meta = CaptionLabel("", insp_card)
        self.insp_meta.setWordWrap(True)
        self.btn_toggle_active = PushButton(tr("Toggle Selected Image"), insp_card)
        self.btn_toggle_active.setEnabled(False)
        self.btn_toggle_active.clicked.connect(self._toggle_active_camera)
        insp_text.addWidget(self.insp_name)
        insp_text.addWidget(self.insp_meta)
        insp_text.addWidget(self.btn_toggle_active, 0, Qt.AlignmentFlag.AlignLeft)
        insp_layout.addLayout(insp_text, 1)
        left_layout.addWidget(insp_card)

        # ---------------- Right Pane: Controls + Table ----------------
        right_scroll = SmoothScrollArea(splitter)
        right_scroll.setWidgetResizable(True)
        right_scroll.enableTransparentBackground()
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(10)

        # Stats summary card
        stats_card = CardWidget(right_panel)
        stats_layout = QVBoxLayout(stats_card)
        stats_layout.setContentsMargins(14, 10, 14, 10)
        stats_layout.setSpacing(4)
        self.lbl_stats = StrongBodyLabel(tr("No dataset loaded"), stats_card)
        self.lbl_coverage = CaptionLabel(tr("Load a processed dataset or colmap_3dgs folder to inspect coverage."), stats_card)
        self.lbl_coverage.setWordWrap(True)
        stats_layout.addWidget(self.lbl_stats)
        stats_layout.addWidget(self.lbl_coverage)
        right_layout.addWidget(stats_card)

        # Automatic Selection Card
        auto_card = CardWidget(right_panel)
        auto_layout = QVBoxLayout(auto_card)
        auto_layout.setContentsMargins(14, 12, 14, 12)
        auto_layout.setSpacing(8)
        auto_layout.addWidget(StrongBodyLabel(tr("Automatic Coverage Selection"), auto_card))

        self.auto_mode_combo = ComboBox(auto_card)
        self.auto_mode_combo.addItem(tr("Smart Coverage (LiDAR + Overlap)"), userData="auto")
        self.auto_mode_combo.addItem(tr("Distinct Cameras (Overlap)"), userData="distinct")
        self.auto_mode_combo.addItem(tr("Every N-th Camera"), userData="every_n")
        self.auto_mode_combo.addItem(tr("Random Percentage"), userData="random")
        self.auto_mode_combo.addItem(tr("Crop Box Visibility"), userData="cropbox")
        idx_init = max(0, self.auto_mode_combo.findData(initial_mode))
        self.auto_mode_combo.setCurrentIndex(idx_init)
        self.auto_mode_combo.currentIndexChanged.connect(self._update_auto_controls)
        auto_layout.addWidget(self.auto_mode_combo)

        # Overlap %
        self.row_overlap = QWidget(auto_card)
        ov_l = QHBoxLayout(self.row_overlap)
        ov_l.setContentsMargins(0, 0, 0, 0)
        ov_l.addWidget(CaptionLabel(tr("Max overlap (%):"), self.row_overlap))
        self.overlap_slider = QSlider(Qt.Orientation.Horizontal, self.row_overlap)
        self.overlap_slider.setRange(5, 95)
        self.overlap_slider.setValue(65)
        self.overlap_spin = SpinBox(self.row_overlap)
        self.overlap_spin.setRange(5, 95)
        self.overlap_spin.setValue(65)
        self.overlap_spin.setSuffix("%")
        self.overlap_slider.valueChanged.connect(self.overlap_spin.setValue)
        self.overlap_spin.valueChanged.connect(self.overlap_slider.setValue)
        ov_l.addWidget(self.overlap_slider, 1)
        ov_l.addWidget(self.overlap_spin)
        auto_layout.addWidget(self.row_overlap)

        # Views per surface & Target coverage
        self.row_smart = QWidget(auto_card)
        sm_l = QHBoxLayout(self.row_smart)
        sm_l.setContentsMargins(0, 0, 0, 0)
        sm_l.addWidget(CaptionLabel(tr("Views/point:"), self.row_smart))
        self.views_spin = SpinBox(self.row_smart)
        self.views_spin.setRange(1, 8)
        self.views_spin.setValue(3)
        sm_l.addWidget(self.views_spin)
        sm_l.addWidget(CaptionLabel(tr("Target (%):"), self.row_smart))
        self.target_spin = SpinBox(self.row_smart)
        self.target_spin.setRange(50, 100)
        self.target_spin.setValue(95)
        self.target_spin.setSuffix("%")
        sm_l.addWidget(self.target_spin)
        auto_layout.addWidget(self.row_smart)

        # Every N
        self.row_every_n = QWidget(auto_card)
        en_l = QHBoxLayout(self.row_every_n)
        en_l.setContentsMargins(0, 0, 0, 0)
        en_l.addWidget(CaptionLabel(tr("Keep every N-th image:"), self.row_every_n))
        self.every_n_spin = SpinBox(self.row_every_n)
        self.every_n_spin.setRange(1, 50)
        self.every_n_spin.setValue(2)
        en_l.addWidget(self.every_n_spin)
        en_l.addStretch()
        auto_layout.addWidget(self.row_every_n)

        # Random %
        self.row_random = QWidget(auto_card)
        rn_l = QHBoxLayout(self.row_random)
        rn_l.setContentsMargins(0, 0, 0, 0)
        rn_l.addWidget(CaptionLabel(tr("Keep (%):"), self.row_random))
        self.random_slider = QSlider(Qt.Orientation.Horizontal, self.row_random)
        self.random_slider.setRange(1, 100)
        self.random_slider.setValue(50)
        self.random_spin = SpinBox(self.row_random)
        self.random_spin.setRange(1, 100)
        self.random_spin.setValue(50)
        self.random_spin.setSuffix("%")
        self.random_slider.valueChanged.connect(self.random_spin.setValue)
        self.random_spin.valueChanged.connect(self.random_slider.setValue)
        rn_l.addWidget(self.random_slider, 1)
        rn_l.addWidget(self.random_spin)
        auto_layout.addWidget(self.row_random)

        # Crop box parameters
        self.row_cropbox = QWidget(auto_card)
        cb_l = QHBoxLayout(self.row_cropbox)
        cb_l.setContentsMargins(0, 0, 0, 0)
        cb_l.addWidget(CaptionLabel(tr("Min box cover (%):"), self.row_cropbox))
        self.cropbox_cov_spin = SpinBox(self.row_cropbox)
        self.cropbox_cov_spin.setRange(1, 100)
        self.cropbox_cov_spin.setValue(25)
        self.cropbox_cov_spin.setSuffix("%")
        cb_l.addWidget(self.cropbox_cov_spin)
        cb_l.addWidget(CaptionLabel("Z:", self.row_cropbox))
        self.crop_zmin_spin = DoubleSpinBox(self.row_cropbox)
        self.crop_zmin_spin.setRange(-500.0, 500.0)
        self.crop_zmin_spin.setValue(-5.0)
        self.crop_zmax_spin = DoubleSpinBox(self.row_cropbox)
        self.crop_zmax_spin.setRange(-500.0, 500.0)
        self.crop_zmax_spin.setValue(10.0)
        cb_l.addWidget(self.crop_zmin_spin)
        cb_l.addWidget(self.crop_zmax_spin)
        auto_layout.addWidget(self.row_cropbox)

        opt_row = QHBoxLayout()
        self.chk_prefer_sharp = CheckBox(tr("Prefer sharper frames"), auto_card)
        self.chk_prefer_sharp.setChecked(True)
        self.chk_use_cropbox = CheckBox(tr("Restrict to Crop Box ROI"), auto_card)
        self.chk_use_cropbox.setChecked(False)
        opt_row.addWidget(self.chk_prefer_sharp)
        opt_row.addWidget(self.chk_use_cropbox)
        auto_layout.addLayout(opt_row)

        auto_btn_row = QHBoxLayout()
        self.btn_preview = PushButton(tr("Preview"), auto_card, icon=FluentIcon.VIEW)
        self.btn_preview.clicked.connect(lambda: self._run_auto_selection(apply_changes=False))
        self.btn_apply_auto = PrimaryPushButton(tr("Apply Auto"), auto_card, icon=FluentIcon.ACCEPT)
        self.btn_apply_auto.clicked.connect(lambda: self._run_auto_selection(apply_changes=True))
        auto_btn_row.addWidget(self.btn_preview)
        auto_btn_row.addWidget(self.btn_apply_auto)
        auto_layout.addLayout(auto_btn_row)

        self.lbl_preview = CaptionLabel("", auto_card)
        self.lbl_preview.setWordWrap(True)
        auto_layout.addWidget(self.lbl_preview)
        right_layout.addWidget(auto_card)

        # Manual Selection & Table Card
        manual_card = CardWidget(right_panel)
        manual_layout = QVBoxLayout(manual_card)
        manual_layout.setContentsMargins(14, 12, 14, 12)
        manual_layout.setSpacing(8)
        manual_layout.addWidget(StrongBodyLabel(tr("Manual Selection & Image List"), manual_card))

        filter_row = QHBoxLayout()
        self.stream_filter = ComboBox(manual_card)
        self.stream_filter.addItem(tr("All cameras"), userData="all")
        self.stream_filter.currentIndexChanged.connect(self._populate_table)
        self.search_input = LineEdit(manual_card)
        self.search_input.setPlaceholderText(tr("Filter image name..."))
        self.search_input.textChanged.connect(self._populate_table)
        filter_row.addWidget(self.stream_filter)
        filter_row.addWidget(self.search_input, 1)
        manual_layout.addLayout(filter_row)

        mbtn_row1 = QHBoxLayout()
        self.btn_enable_all = PushButton(tr("Enable All"), manual_card)
        self.btn_enable_all.clicked.connect(self._enable_all)
        self.btn_disable_all = PushButton(tr("Disable All"), manual_card)
        self.btn_disable_all.clicked.connect(self._disable_all)
        self.btn_invert = PushButton(tr("Invert"), manual_card)
        self.btn_invert.clicked.connect(self._invert_selection)
        mbtn_row1.addWidget(self.btn_enable_all)
        mbtn_row1.addWidget(self.btn_disable_all)
        mbtn_row1.addWidget(self.btn_invert)
        manual_layout.addLayout(mbtn_row1)

        mbtn_row2 = QHBoxLayout()
        self.btn_enable_box = PushButton(tr("Enable Box"), manual_card)
        self.btn_enable_box.setEnabled(False)
        self.btn_enable_box.clicked.connect(lambda: self._apply_box_state(True))
        self.btn_disable_box = PushButton(tr("Disable Box"), manual_card)
        self.btn_disable_box.setEnabled(False)
        self.btn_disable_box.clicked.connect(lambda: self._apply_box_state(False))
        mbtn_row2.addWidget(self.btn_enable_box)
        mbtn_row2.addWidget(self.btn_disable_box)
        manual_layout.addLayout(mbtn_row2)

        self.table = TableWidget(manual_card)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["", tr("Image"), tr("Camera"), tr("Sharpness")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(230)
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        manual_layout.addWidget(self.table, 1)
        right_layout.addWidget(manual_card, 1)

        right_scroll.setWidget(right_panel)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([640, 480])

        # Footer buttons
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.btn_import = PushButton(tr("Import JSON..."), self, icon=FluentIcon.FOLDER)
        self.btn_import.clicked.connect(self._import_json)
        self.btn_export_json = PushButton(tr("Export JSON..."), self, icon=FluentIcon.DOWNLOAD)
        self.btn_export_json.clicked.connect(self._export_json)
        self.btn_export_colmap = PushButton(tr("Export Filtered 3DGS..."), self, icon=FluentIcon.SHARE)
        self.btn_export_colmap.clicked.connect(self._export_filtered_colmap)
        footer.addWidget(self.btn_import)
        footer.addWidget(self.btn_export_json)
        footer.addWidget(self.btn_export_colmap)
        footer.addStretch()
        self.btn_cancel = PushButton(tr("Cancel"), self)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = PrimaryPushButton(tr("Save & Apply"), self, icon=FluentIcon.SAVE)
        self.btn_save.clicked.connect(self._save_and_accept)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_save)
        root.addLayout(footer)

        self._update_auto_controls()

    def canvas_hide_disabled_changed(self, checked: bool) -> None:
        self.canvas.set_hide_disabled(checked)

    def _on_tool_changed(self) -> None:
        self.canvas.set_tool_mode(str(self.tool_combo.currentData()))

    def _update_auto_controls(self) -> None:
        mode = str(self.auto_mode_combo.currentData())
        self.row_overlap.setVisible(mode in ("auto", "distinct"))
        self.row_smart.setVisible(mode == "auto")
        self.row_every_n.setVisible(mode == "every_n")
        self.row_random.setVisible(mode == "random")
        self.row_cropbox.setVisible(mode == "cropbox" or self.chk_use_cropbox.isChecked())

    def _browse_dataset(self) -> None:
        start = str(self._dataset_dir) if self._dataset_dir else ""
        folder = QFileDialog.getExistingDirectory(self, tr("Select Dataset or COLMAP Folder"), start)
        if folder:
            self.dataset_input.setText(folder)
            self._load_dataset(Path(folder))

    def _reload_from_input(self) -> None:
        txt = self.dataset_input.text().strip()
        if txt and Path(txt).is_dir():
            self._load_dataset(Path(txt))

    def _load_dataset(self, folder: Path) -> None:
        self._dataset_dir = Path(folder).resolve()
        views, cloud_xyz, meta = load_dataset_cameras(self._dataset_dir)
        self._views = views
        self._view_by_name = {v.name: v for v in views}
        self._cloud_xyz = cloud_xyz
        self._meta = meta
        self._last_box_names = []
        self.btn_enable_box.setEnabled(False)
        self.btn_disable_box.setEnabled(False)

        self._enabled = {v.name for v in views}
        existing_sel = self._dataset_dir / SELECTION_FILE
        if existing_sel.is_file():
            try:
                loaded = load_camera_selection(existing_sel)
                valid_names = set(self._view_by_name.keys())
                matched = {n for n in loaded["selected_images"] if n in valid_names}
                if matched:
                    self._enabled = matched
            except Exception:
                pass

        # Populate stream filter combo
        self.stream_filter.blockSignals(True)
        self.stream_filter.clear()
        self.stream_filter.addItem(tr("All cameras"), userData="all")
        for cam in sorted({v.cam for v in views}):
            self.stream_filter.addItem(cam, userData=cam)
        self.stream_filter.blockSignals(False)

        # Default Z bounds from scene
        if cloud_xyz is not None and len(cloud_xyz):
            self.crop_zmin_spin.setValue(round(float(np.min(cloud_xyz[:, 2])) - 0.5, 1))
            self.crop_zmax_spin.setValue(round(float(np.max(cloud_xyz[:, 2])) + 0.5, 1))
        elif views:
            zs = [float(v.C[2]) for v in views]
            self.crop_zmin_spin.setValue(round(min(zs) - 3.0, 1))
            self.crop_zmax_spin.setValue(round(max(zs) + 6.0, 1))

        self.canvas.set_data(views, cloud_xyz, self._enabled)
        self._populate_table()
        self._refresh_stats()
        if views:
            self._inspect_camera(views[0].name)
        else:
            InfoBar.warning(
                title=tr("No posed images found"),
                content=tr("Select a folder with SfM alignment, SLAM trajectory + calibration, or colmap_3dgs."),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=4500,
            )

    def _populate_table(self) -> None:
        cam_filter = str(self.stream_filter.currentData() or "all")
        query = self.search_input.text().strip().lower()
        filtered = [
            v for v in self._views
            if (cam_filter == "all" or v.cam == cam_filter)
            and (not query or query in v.name.lower())
        ]
        self._syncing_table = True
        try:
            self.table.setRowCount(len(filtered))
            for row, view in enumerate(filtered):
                chk = QCheckBox()
                chk.setChecked(view.name in self._enabled)
                chk.stateChanged.connect(
                    lambda state, name=view.name: self._on_row_checkbox_changed(name, bool(state))
                )
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(6, 0, 6, 0)
                hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                hl.addWidget(chk)
                self.table.setCellWidget(row, 0, holder)

                item_name = QTableWidgetItem(view.name)
                item_name.setFlags(item_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item_cam = QTableWidgetItem(view.cam)
                item_cam.setFlags(item_cam.flags() & ~Qt.ItemFlag.ItemIsEditable)
                sharp_txt = f"{view.sharpness:.0f}" if view.sharpness is not None else "--"
                item_sharp = QTableWidgetItem(sharp_txt)
                item_sharp.setFlags(item_sharp.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, 1, item_name)
                self.table.setItem(row, 2, item_cam)
                self.table.setItem(row, 3, item_sharp)
        finally:
            self._syncing_table = False

    def _sync_table_checks(self) -> None:
        self._syncing_table = True
        try:
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 1)
                holder = self.table.cellWidget(row, 0)
                if item is None or holder is None:
                    continue
                chk = holder.findChild(QCheckBox)
                if chk is not None:
                    chk.setChecked(item.text() in self._enabled)
        finally:
            self._syncing_table = False

    def _on_row_checkbox_changed(self, name: str, checked: bool) -> None:
        if self._syncing_table:
            return
        if checked:
            self._enabled.add(name)
        else:
            self._enabled.discard(name)
        self.canvas.set_enabled_names(self._enabled)
        self._refresh_stats()

    def _on_table_cell_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 1)
        if item is not None:
            self._inspect_camera(item.text())

    def _on_canvas_camera_clicked(self, name: str) -> None:
        self._inspect_camera(name)

    def _on_canvas_camera_toggled(self, name: str) -> None:
        if name in self._enabled:
            self._enabled.discard(name)
        else:
            self._enabled.add(name)
        self.canvas.set_enabled_names(self._enabled)
        self._sync_table_checks()
        self._refresh_stats()
        self._inspect_camera(name)

    def _on_canvas_box_selected(self, names: list[str]) -> None:
        self._last_box_names = list(names)
        has_box = bool(names)
        self.btn_enable_box.setEnabled(has_box)
        self.btn_disable_box.setEnabled(has_box)
        if has_box:
            self.canvas.set_preview_names(set(names))
            self.lbl_preview.setText(tr("Box contains {n} image(s). Click 'Enable Box' or 'Disable Box'.").format(n=len(names)))

    def _on_canvas_cropbox_changed(self, xmin: float, ymin: float, xmax: float, ymax: float) -> None:
        self._cropbox_xy = (xmin, ymin, xmax, ymax)
        self.chk_use_cropbox.setChecked(True)
        self._update_auto_controls()
        self.lbl_preview.setText(
            tr("Crop Box ROI set: X [{x0:.1f}, {x1:.1f}] m, Y [{y0:.1f}, {y1:.1f}] m").format(
                x0=xmin, x1=xmax, y0=ymin, y1=ymax
            )
        )

    def _apply_box_state(self, enable: bool) -> None:
        if not self._last_box_names:
            return
        if enable:
            self._enabled.update(self._last_box_names)
        else:
            self._enabled.difference_update(self._last_box_names)
        self.canvas.set_preview_names(None)
        self.canvas.set_enabled_names(self._enabled)
        self._sync_table_checks()
        self._refresh_stats()

    def _inspect_camera(self, name: str) -> None:
        view = self._view_by_name.get(name)
        if view is None:
            return
        self.canvas.set_active_name(name)
        self.btn_toggle_active.setEnabled(True)
        state = tr("Enabled") if name in self._enabled else tr("Disabled")
        self.insp_name.setText(f"{name} ({state})")
        sharp = f"{view.sharpness:.1f}" if view.sharpness is not None else "--"
        self.insp_meta.setText(
            f"{view.model} · {view.width}x{view.height} · "
            f"Pos ({view.C[0]:.2f}, {view.C[1]:.2f}, {view.C[2]:.2f}) m · Sharpness: {sharp}"
        )
        if view.image_path is not None and view.image_path.is_file():
            img = QImage(str(view.image_path))
            if not img.isNull():
                pix = QPixmap.fromImage(img).scaled(
                    self.thumb_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.thumb_label.setPixmap(pix)
                return
        self.thumb_label.setPixmap(QPixmap())
        self.thumb_label.setText(tr("No preview"))

    def _toggle_active_camera(self) -> None:
        name = self.canvas._active_name
        if name:
            self._on_canvas_camera_toggled(name)

    def _enable_all(self) -> None:
        self._enabled = {v.name for v in self._views}
        self.canvas.set_preview_names(None)
        self.canvas.set_enabled_names(self._enabled)
        self._sync_table_checks()
        self._refresh_stats()

    def _disable_all(self) -> None:
        self._enabled.clear()
        self.canvas.set_preview_names(None)
        self.canvas.set_enabled_names(self._enabled)
        self._sync_table_checks()
        self._refresh_stats()

    def _invert_selection(self) -> None:
        all_names = {v.name for v in self._views}
        self._enabled = all_names - self._enabled
        self.canvas.set_preview_names(None)
        self.canvas.set_enabled_names(self._enabled)
        self._sync_table_checks()
        self._refresh_stats()

    def _current_cropbox(self) -> tuple[list[float], list[float]] | None:
        box_xy = getattr(self, "_cropbox_xy", None) or self.canvas._cropbox_xy
        if box_xy is None:
            return None
        xmin, ymin, xmax, ymax = box_xy
        zmin = min(float(self.crop_zmin_spin.value()), float(self.crop_zmax_spin.value()))
        zmax = max(float(self.crop_zmin_spin.value()), float(self.crop_zmax_spin.value()))
        return [xmin, ymin, zmin], [xmax, ymax, zmax]

    def _run_auto_selection(self, *, apply_changes: bool) -> None:
        if not self._views:
            return
        mode = str(self.auto_mode_combo.currentData())
        cropbox = self._current_cropbox() if (mode == "cropbox" or self.chk_use_cropbox.isChecked()) else None
        if mode == "cropbox" and cropbox is None:
            InfoBar.warning(
                title=tr("Draw a Crop Box first"),
                content=tr("Switch map drag tool to 'Drag: Crop Box ROI' and draw a box on the 2D map."),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=4000,
            )
            return

        res = select_cameras(
            self._views,
            mode=mode,
            points_xyz=self._cloud_xyz,
            cropbox=cropbox,
            cropbox_coverage=float(self.cropbox_cov_spin.value()),
            overlap_threshold=float(self.overlap_spin.value()),
            views_per_point=int(self.views_spin.value()),
            target_coverage_pct=float(self.target_spin.value()),
            every_n=int(self.every_n_spin.value()),
            percentage=float(self.random_spin.value()),
            prefer_sharp=self.chk_prefer_sharp.isChecked(),
        )
        cov = res.metrics.get("surface_coverage_pct")
        cov_txt = f" · {cov:.1f}% surface coverage" if cov is not None else ""
        if apply_changes:
            self._last_result = res
            self._enabled = set(res.selected_names)
            self.canvas.set_preview_names(None)
            self.canvas.set_enabled_names(self._enabled)
            self._sync_table_checks()
            self._refresh_stats()
            self.lbl_preview.setText(
                tr("Applied {mode}: {sel} / {tot} images{cov}").format(
                    mode=mode, sel=res.selected_count, tot=res.total_count, cov=cov_txt
                )
            )
        else:
            self.canvas.set_preview_names(set(res.selected_names))
            self.lbl_preview.setText(
                tr("Preview ({mode}): would keep {sel} / {tot} images{cov}").format(
                    mode=mode, sel=res.selected_count, tot=res.total_count, cov=cov_txt
                )
            )

    def _refresh_stats(self) -> None:
        total = len(self._views)
        sel = len(self._enabled)
        pct = 100.0 * sel / total if total else 0.0
        self.lbl_stats.setText(
            tr("Selected: {sel} / {total} images ({pct:.1f}%)").format(sel=sel, total=total, pct=pct)
        )
        metrics = evaluate_selection_coverage(
            self._views, self._enabled, self._cloud_xyz, views_per_point=int(self.views_spin.value())
        )
        parts = [tr("Pose source: {src}").format(src=self._meta.get("pose_source", "--"))]
        if "surface_coverage_pct" in metrics:
            parts.append(tr("Surface coverage: {cov:.1f}%").format(cov=metrics["surface_coverage_pct"]))
            parts.append(tr("Mean views/point: {v:.2f}").format(v=metrics["mean_views_per_point"]))
        if "spacing_m" in metrics and metrics["spacing_m"] > 0:
            parts.append(tr("Spacing: {s:.2f} m").format(s=metrics["spacing_m"]))
        summary = " · ".join(parts)
        self.lbl_coverage.setText(summary)
        self.canvas.set_hud_text(f"{sel}/{total} ({pct:.0f}%)" + (
            f" · Cov {metrics['surface_coverage_pct']:.1f}%" if "surface_coverage_pct" in metrics else ""
        ))

    def _build_selection_payload(self) -> dict[str, Any]:
        ordered = [v.name for v in self._views if v.name in self._enabled]
        metrics = evaluate_selection_coverage(
            self._views, ordered, self._cloud_xyz, views_per_point=int(self.views_spin.value())
        )
        return {
            "mode": self._last_result.mode if (self._last_result and set(self._last_result.selected_names) == set(ordered)) else "manual",
            "total_count": len(self._views),
            "selected_count": len(ordered),
            "params": self._last_result.params if self._last_result else {},
            "metrics": metrics,
            "selected_images": ordered,
        }

    def _import_json(self) -> None:
        start = str(self._dataset_dir) if self._dataset_dir else ""
        path, _ = QFileDialog.getOpenFileName(self, tr("Import camera selection"), start, "JSON (*.json)")
        if not path:
            return
        try:
            loaded = load_camera_selection(Path(path))
            valid = set(self._view_by_name.keys())
            self._enabled = {n for n in loaded["selected_images"] if n in valid} if valid else set(loaded["selected_images"])
            self.canvas.set_enabled_names(self._enabled)
            self._sync_table_checks()
            self._refresh_stats()
        except Exception as exc:
            InfoBar.error(title=tr("Import failed"), content=str(exc), position=InfoBarPosition.TOP, parent=self)

    def _export_json(self) -> None:
        start = str((self._dataset_dir / SELECTION_FILE) if self._dataset_dir else SELECTION_FILE)
        path, _ = QFileDialog.getSaveFileName(self, tr("Export camera selection"), start, "JSON (*.json)")
        if not path:
            return
        save_camera_selection(Path(path), self._build_selection_payload())
        InfoBar.success(title=tr("Saved"), content=path, position=InfoBarPosition.TOP, parent=self)

    def _export_filtered_colmap(self) -> None:
        if not self._dataset_dir:
            return
        if not self._enabled:
            InfoBar.warning(title=tr("No images selected"), content=tr("Select at least one image."), position=InfoBarPosition.TOP, parent=self)
            return
        dest = QFileDialog.getExistingDirectory(self, tr("Select Destination Folder for Filtered 3DGS Dataset"), str(self._dataset_dir))
        if not dest:
            return
        colmap_src = Path(self._meta["colmap_dir"]) if self._meta.get("colmap_dir") else (
            self._dataset_dir / "colmap_3dgs" if (self._dataset_dir / "colmap_3dgs").is_dir() else self._dataset_dir
        )
        try:
            out = export_filtered_colmap(
                colmap_src,
                Path(dest),
                self._build_selection_payload()["selected_images"],
                selection_report=self._build_selection_payload(),
            )
            InfoBar.success(
                title=tr("Filtered 3DGS dataset exported"),
                content=str(out),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )
        except Exception as exc:
            InfoBar.error(title=tr("Export failed"), content=str(exc), position=InfoBarPosition.TOP, parent=self)

    def _save_and_accept(self) -> None:
        if self._views and not self._enabled:
            QMessageBox.warning(self, tr("No images selected"), tr("Enable at least one image before saving."))
            return
        if self._dataset_dir is not None and self._views:
            target = self._dataset_dir / SELECTION_FILE
            save_camera_selection(target, self._build_selection_payload())
            self._saved_path = target
        self.accept()

    def selection_path(self) -> Path | None:
        return self._saved_path

    def selected_names(self) -> list[str]:
        return [v.name for v in self._views if v.name in self._enabled]

    def selection_summary(self) -> dict[str, Any]:
        return self._build_selection_payload()
