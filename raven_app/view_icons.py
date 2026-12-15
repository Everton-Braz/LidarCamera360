"""Vector 3D Isometric ViewCube icons with highlighted faces for CAD/LiDAR navigation."""
from __future__ import annotations

import math
from PyQt6.QtCore import Qt, QPointF
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

PRESETS = ('iso', 'top', 'bottom', 'front', 'back', 'left', 'right')
_ICON_CACHE: dict[tuple[str, int], QIcon] = {}
_HISTORY_ICON_CACHE: dict[tuple[str, int, bool], QIcon] = {}


def create_cube_icon(view: str, size: int = 36) -> QIcon:
    """Generate a high-DPI 3D isometric cube icon with the selected face highlighted."""
    view = view.lower()
    key = (view, size)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    cx, cy = size / 2.0, size / 2.0
    r = size * 0.38
    dx = r * math.cos(math.radians(30))
    dy = r * math.sin(math.radians(30))

    # 7 key vertices of the isometric projection:
    C = QPointF(cx, cy)
    T = QPointF(cx, cy - r)
    B = QPointF(cx, cy + r)
    TL = QPointF(cx - dx, cy - dy)
    TR = QPointF(cx + dx, cy - dy)
    BL = QPointF(cx - dx, cy + dy)
    BR = QPointF(cx + dx, cy + dy)

    top_poly = QPolygonF([TL, T, TR, C])
    front_poly = QPolygonF([TL, C, B, BL])   # Front face (Y-)
    right_poly = QPolygonF([C, TR, BR, B])   # Right face (X+)

    accent = QColor('#00a2ff')
    accent_dark = QColor('#0078d4')
    accent_light = QColor('#38b6ff')
    base_top = QColor(200, 212, 224, 210)
    base_front = QColor(160, 175, 190, 210)
    base_right = QColor(128, 142, 156, 210)
    wire_pen = QPen(QColor(45, 60, 75, 230), 1.4)
    accent_pen = QPen(QColor(255, 255, 255, 240), 1.6)

    if view == 'iso':
        p.setPen(wire_pen)
        p.setBrush(accent_light); p.drawPolygon(top_poly)
        p.setBrush(accent); p.drawPolygon(front_poly)
        p.setBrush(accent_dark); p.drawPolygon(right_poly)

    elif view == 'top':
        p.setPen(wire_pen)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)
        p.setPen(accent_pen)
        p.setBrush(accent); p.drawPolygon(top_poly)

    elif view == 'front':
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)
        p.setPen(accent_pen)
        p.setBrush(accent); p.drawPolygon(front_poly)

    elif view == 'right':
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setPen(accent_pen)
        p.setBrush(accent); p.drawPolygon(right_poly)

    elif view == 'bottom':
        # Base cube wireframe
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)
        # Highlighted bottom indicator face beneath
        p.setPen(accent_pen)
        p.setBrush(accent)
        bot_poly = QPolygonF([BL, B, BR, QPointF(cx, cy + r * 1.36)])
        p.drawPolygon(bot_poly)

    elif view == 'back':
        # Base cube wireframe
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)
        # Highlighted back indicator face extending behind
        p.setPen(accent_pen)
        p.setBrush(accent)
        back_poly = QPolygonF([T, TR, QPointF(cx + dx * 1.25, cy - dy * 1.3), QPointF(cx + dx * 0.25, cy - r * 1.3)])
        p.drawPolygon(back_poly)

    elif view == 'left':
        # Base cube wireframe
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)
        # Highlighted left indicator face extending behind left
        p.setPen(accent_pen)
        p.setBrush(accent)
        left_poly = QPolygonF([TL, T, QPointF(cx - dx * 0.25, cy - r * 1.3), QPointF(cx - dx * 1.25, cy - dy * 1.3)])
        p.drawPolygon(left_poly)

    else:
        # Generic fallback
        p.setPen(wire_pen)
        p.setBrush(base_top); p.drawPolygon(top_poly)
        p.setBrush(base_front); p.drawPolygon(front_poly)
        p.setBrush(base_right); p.drawPolygon(right_poly)

    p.end()
    icon = QIcon(pix)
    _ICON_CACHE[key] = icon
    return icon


def create_history_icon(kind: str, size: int = 24, dark: bool = True) -> QIcon:
    """Generate crisp anti-aliased vector Undo/Redo curved arrow icons."""
    kind = kind.lower()
    if kind not in ('undo', 'redo'):
        raise ValueError(f"Unsupported history icon kind: {kind}")
    cache_key = (kind, int(size), bool(dark))
    if cache_key in _HISTORY_ICON_CACHE:
        return _HISTORY_ICON_CACHE[cache_key]

    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    color = QColor('#e6edf3' if dark else '#1f2328')
    pen_w = max(1.6, size * 0.085)
    p.setPen(QPen(color, pen_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)

    if kind == 'redo':
        p.translate(size, 0)
        p.scale(-1.0, 1.0)

    # Curved undo arc sweeping counter-clockwise from bottom-right up to top-left arrow tip
    s = float(size)
    path = QPainterPath()
    path.moveTo(s * 0.24, s * 0.36)
    path.lineTo(s * 0.56, s * 0.36)
    path.cubicTo(s * 0.78, s * 0.36, s * 0.80, s * 0.74, s * 0.54, s * 0.74)
    path.lineTo(s * 0.36, s * 0.74)
    p.drawPath(path)

    # Arrowhead pointing left at (0.24, 0.36)
    head = QPainterPath()
    head.moveTo(s * 0.37, s * 0.21)
    head.lineTo(s * 0.21, s * 0.36)
    head.lineTo(s * 0.37, s * 0.51)
    p.drawPath(head)

    p.end()
    icon = QIcon(pix)
    _HISTORY_ICON_CACHE[cache_key] = icon
    return icon
