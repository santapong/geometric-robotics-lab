"""Native PyQt5 antialiased 3D mesh, manifold, and plot widgets (zero WebView)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtCore import QPointF, QRectF
from PyQt5.QtWidgets import QWidget

from geomlab.lie_groups import exp_so3
from geomlab.manifolds import s2_exp, s2_log, s2_parallel_transport


# ---------------------------------------------------------------------------
# Color palettes (Dark / Light native Qt Studio tokens)
# ---------------------------------------------------------------------------

DARK_PALETTE = {
    "bg": "#0c1016",
    "surface": "#121821",
    "panel": "#161e29",
    "canvas": "#0a0f16",
    "border": "#243041",
    "text": "#e6edf5",
    "sub": "#9cb0c7",
    "accent": "#38bdf8",
    "good": "#8ec07c",
    "bad": "#e06c75",
    "amber": "#f5a623",
    "mint": "#34d399",
    "grid": "#1d2838",
    "edge": (8, 14, 22, 195),
    "rib": (125, 160, 200),
}

LIGHT_PALETTE = {
    "bg": "#eef2f6",
    "surface": "#ffffff",
    "panel": "#f6f8fb",
    "canvas": "#f8fafc",
    "border": "#cbd5e1",
    "text": "#16202d",
    "sub": "#4b5f75",
    "accent": "#0284c7",
    "good": "#2d7a46",
    "bad": "#c03945",
    "amber": "#b4690e",
    "mint": "#0d9488",
    "grid": "#dde5ee",
    "edge": (15, 23, 42, 145),
    "rib": (51, 65, 85),
}


# ---------------------------------------------------------------------------
# 3D Geometry & Projection Helpers
# ---------------------------------------------------------------------------

def _make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, cols: dict[str, str]):
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    defs = [
        ([1, 2, 6, 5], cols["px"]),
        ([3, 0, 4, 7], cols["nx"]),
        ([2, 3, 7, 6], cols["py"]),
        ([0, 1, 5, 4], cols["ny"]),
        ([4, 5, 6, 7], cols["pz"]),
        ([3, 2, 1, 0], cols["nz"]),
    ]
    return [(v[idx], col) for idx, col in defs]


def make_gripper_mesh(s: float = 1.0):
    wrist = _make_box(-0.78, -0.34, -0.22, 0.22, -0.22, 0.22, {
        "px": "#64748b", "nx": "#475569", "py": "#52657d", "ny": "#52657d", "pz": "#94a3b8", "nz": "#334155",
    })
    palm = _make_box(-0.34, 0.04, -0.58, 0.58, -0.26, 0.26, {
        "px": "#38bdf8", "nx": "#0284c7", "py": "#0ea5e9", "ny": "#0ea5e9", "pz": "#7dd3fc", "nz": "#0369a1",
    })
    finger_l = _make_box(0.04, 0.78, 0.28, 0.48, -0.15, 0.15, {
        "px": "#ff6b6b", "nx": "#b91c1c", "py": "#ef4444", "ny": "#fb7185", "pz": "#fca5a5", "nz": "#991b1b",
    })
    finger_r = _make_box(0.04, 0.78, -0.48, -0.28, -0.15, 0.15, {
        "px": "#34d399", "nx": "#047857", "py": "#6ee7b7", "ny": "#10b981", "pz": "#a7f3d0", "nz": "#065f46",
    })
    fin = _make_box(-0.28, 0.02, -0.12, 0.12, 0.26, 0.54, {
        "px": "#f5a623", "nx": "#b45309", "py": "#fbbf24", "ny": "#d97706", "pz": "#fde68a", "nz": "#92400e",
    })
    return [(verts * s, col) for verts, col in (wrist + palm + finger_l + finger_r + fin)]


def make_cube_mesh(s: float = 0.58):
    return _make_box(-s, s, -s, s, -s, s, {
        "px": "#ff6b6b", "nx": "#7f1d1d",
        "py": "#34d399", "ny": "#065f46",
        "pz": "#38bdf8", "nz": "#1e3a8a",
    })


GRIPPER_LG = make_gripper_mesh(1.0)
GRIPPER_SM = make_gripper_mesh(0.72)
CUBE_LG = make_cube_mesh(0.58)
CUBE_SM = make_cube_mesh(0.42)


def _cam_transform(p: np.ndarray, az: float, el: float) -> np.ndarray:
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    x1 = ca * p[0] - sa * p[1]
    y1 = sa * p[0] + ca * p[1]
    z1 = p[2]
    return np.array([x1, ce * y1 - se * z1, se * y1 + ce * z1], dtype=np.float64)


def _project_cam(pc: np.ndarray, cx: float, cy: float, scale: float) -> QPointF:
    depth = 4.6 / (4.6 + pc[1] * 0.45)
    return QPointF(cx + pc[0] * scale * depth, cy - pc[2] * scale * depth)


def _project(p: np.ndarray, cx: float, cy: float, scale: float, az: float, el: float) -> QPointF:
    return _project_cam(_cam_transform(p, az, el), cx, cy, scale)


def _shade_color(hex_col: str, intensity: float, alpha: float = 1.0) -> QColor:
    c = QColor(hex_col)
    f = max(0.28, min(1.18, intensity))
    return QColor(
        min(255, int(c.red() * f)),
        min(255, int(c.green() * f)),
        min(255, int(c.blue() * f)),
        int(max(0.0, min(1.0, alpha)) * 255),
    )


def _draw_arrow(painter: QPainter, p0: QPointF, p1: QPointF, color: str, width: float = 2.6, label: str = "") -> None:
    col = QColor(color)
    painter.setPen(QPen(col, width, Qt.SolidLine, Qt.RoundCap))
    painter.setBrush(col)
    painter.drawLine(p0, p1)
    dx = p1.x() - p0.x()
    dy = p1.y() - p0.y()
    ang = math.atan2(dy, dx)
    hl = 9.0
    tri = QPolygonF([
        p1,
        QPointF(p1.x() - hl * math.cos(ang - 0.38), p1.y() - hl * math.sin(ang - 0.38)),
        QPointF(p1.x() - hl * math.cos(ang + 0.38), p1.y() - hl * math.sin(ang + 0.38)),
    ])
    painter.drawPolygon(tri)
    if label:
        font = QFont("Monospace", 9, QFont.Bold)
        painter.setFont(font)
        painter.drawText(QPointF(p1.x() + 6, p1.y() + 4), label)


def _draw_globe(painter: QPainter, cx: float, cy: float, rad: float, az: float, el: float, pal: dict, alpha: float = 0.24) -> None:
    grad = QRadialGradient(cx - rad * 0.32, cy - rad * 0.32, rad)
    grad.setColorAt(0.0, QColor(56, 189, 248, 42))
    grad.setColorAt(0.68, QColor(30, 58, 95, 44 if pal is DARK_PALETTE else 32))
    grad.setColorAt(1.0, QColor(8, 14, 24, 130 if pal is DARK_PALETTE else 55))
    painter.setPen(Qt.NoPen)
    painter.setBrush(grad)
    painter.drawEllipse(QPointF(cx, cy), rad, rad)

    rr, rg, rb = pal["rib"]
    painter.setPen(QPen(QColor(rr, rg, rb, int(alpha * 255)), 0.9))
    painter.setBrush(Qt.NoBrush)
    for lat_deg in (-45, 0, 45):
        lat = math.radians(lat_deg)
        path = QPainterPath()
        for i in range(49):
            lon = (i / 48.0) * 2.0 * math.pi
            pt = _project(np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]), cx, cy, rad, az, el)
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        painter.drawPath(path)

    for lon_deg in (0, 60, 120):
        lon = math.radians(lon_deg)
        path = QPainterPath()
        for i in range(49):
            lat = (i / 48.0) * 2.0 * math.pi
            pt = _project(np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]), cx, cy, rad, az, el)
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        painter.drawPath(path)

    painter.setPen(QPen(QColor(rr, rg, rb, 130), 1.4))
    painter.drawEllipse(QPointF(cx, cy), rad, rad)


def _draw_mesh(
    painter: QPainter,
    mesh,
    M: np.ndarray,
    origin: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    az: float,
    el: float,
    pal: dict,
    alpha: float = 1.0,
    edge_alpha: float = 1.0,
) -> None:
    light = np.array([-0.45, -0.75, 0.65], dtype=np.float64)
    light /= np.linalg.norm(light)
    faces = []
    for verts, col in mesh:
        cam_verts = [_cam_transform(origin + M @ v, az, el) for v in verts]
        depth = sum(p[1] for p in cam_verts) / len(cam_verts)
        e1 = cam_verts[1] - cam_verts[0]
        e2 = cam_verts[2] - cam_verts[0]
        n = np.cross(e1, e2)
        nn = np.linalg.norm(n)
        ndotl = abs(float(np.dot(n / nn, light))) if nn > 1e-12 else 0.5
        pts = [_project_cam(p, cx, cy, scale) for p in cam_verts]
        faces.append((depth, pts, col, 0.44 + 0.66 * ndotl))

    faces.sort(key=lambda f: f[0], reverse=True)
    er, eg, eb, ea = pal["edge"]
    edge_pen = QPen(QColor(er, eg, eb, int(ea * alpha * edge_alpha)), 1.0)
    for _, pts, col, intensity in faces:
        painter.setBrush(_shade_color(col, intensity, alpha))
        painter.setPen(edge_pen)
        painter.drawPolygon(QPolygonF(pts))


def _draw_triad(painter: QPainter, R: np.ndarray, origin: np.ndarray, cx: float, cy: float, scale: float, length: float, az: float, el: float, alpha: float = 1.0) -> None:
    painter.save()
    painter.setOpacity(alpha)
    o = _project(origin, cx, cy, scale, az, el)
    _draw_arrow(painter, o, _project(origin + R[:, 0] * length, cx, cy, scale, az, el), "#ff6b6b", 2.2, "x" if alpha > 0.7 else "")
    _draw_arrow(painter, o, _project(origin + R[:, 1] * length, cx, cy, scale, az, el), "#34d399", 2.2, "y" if alpha > 0.7 else "")
    _draw_arrow(painter, o, _project(origin + R[:, 2] * length, cx, cy, scale, az, el), "#38bdf8", 2.2, "z" if alpha > 0.7 else "")
    painter.restore()


# ---------------------------------------------------------------------------
# Base Orbitable 3D Widget
# ---------------------------------------------------------------------------

class OrbitWidget(QWidget):
    cameraChanged = pyqtSignal(float, float, float)

    def __init__(self, az: float = 0.65, el: float = 0.40, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._default_az = az
        self._default_el = el
        self.az = az
        self.el = el
        self.zoom = 1.0
        self.pal = DARK_PALETTE
        self._dragging = False
        self._last_pos = None
        self.setCursor(Qt.OpenHandCursor)
        self.setMinimumSize(280, 240)

    def reset_camera(self) -> None:
        self.az = self._default_az
        self.el = self._default_el
        self.zoom = 1.0
        self.cameraChanged.emit(self.az, self.el, self.zoom)
        self.update()

    def set_palette_mode(self, dark: bool) -> None:
        self.pal = DARK_PALETTE if dark else LIGHT_PALETTE
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._last_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging or self._last_pos is None:
            return
        dx = event.pos().x() - self._last_pos.x()
        dy = event.pos().y() - self._last_pos.y()
        self._last_pos = event.pos()
        self.az += dx * 0.011
        self.el = max(-1.35, min(1.35, self.el + dy * 0.011))
        self.cameraChanged.emit(self.az, self.el, self.zoom)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        self.reset_camera()

    def wheelEvent(self, event) -> None:
        factor = 1.08 if event.angleDelta().y() > 0 else 0.92
        self.zoom = max(0.55, min(2.2, self.zoom * factor))
        self.cameraChanged.emit(self.az, self.el, self.zoom)
        self.update()


# ---------------------------------------------------------------------------
# Tab 1: Topology 3D Body + Step-Jump Log Plot
# ---------------------------------------------------------------------------

class Topology3DWidget(OrbitWidget):
    def __init__(self, loop_axis: np.ndarray, parent: QWidget | None = None) -> None:
        super().__init__(0.65, 0.40, parent)
        self.loop_axis = loop_axis
        self.R = np.eye(3)
        self.shape_mode = "gripper"

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.52
        sc = min(self.width(), self.height()) * 0.34 * self.zoom

        _draw_globe(p, cx, cy, sc * 1.02, self.az, self.el, self.pal, 0.16)
        p.setPen(QPen(QColor(self.pal["sub"]), 1.4, Qt.DashLine))
        p.drawLine(
            _project(-self.loop_axis * 1.2, cx, cy, sc, self.az, self.el),
            _project(self.loop_axis * 1.2, cx, cy, sc, self.az, self.el),
        )
        _draw_triad(p, np.eye(3), np.zeros(3), cx, cy, sc, 1.05, self.az, self.el, 0.25)
        mesh = GRIPPER_LG if self.shape_mode == "gripper" else CUBE_LG
        _draw_mesh(p, mesh, self.R, np.zeros(3), cx, cy, sc, self.az, self.el, self.pal, 1.0)
        _draw_triad(p, self.R, np.zeros(3), cx, cy, sc, 1.02, self.az, self.el, 0.85)


class TopologyPlotWidget(QWidget):
    def __init__(self, loop_data: dict[str, np.ndarray], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.loop = loop_data
        self.deg = 42
        self.pal = DARK_PALETTE
        self.setMinimumSize(280, 240)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        pad_l, pad_r, pad_t, pad_b = 46, 16, 20, 30
        W = max(10, self.width() - pad_l - pad_r)
        H = max(10, self.height() - pad_t - pad_b)
        y_min, y_max = -2.3, 1.0

        def to_x(i: float) -> float:
            return pad_l + (i / 359.0) * W

        def to_y(v: float) -> float:
            lv = max(y_min, min(y_max, math.log10(max(1e-4, float(v)))))
            return pad_t + ((y_max - lv) / (y_max - y_min)) * H

        p.setFont(QFont("Monospace", 8))
        for pw in (-2, -1, 0, 1):
            y = to_y(10.0 ** pw)
            p.setPen(QPen(QColor(self.pal["grid"]), 1.0))
            p.drawLine(QPointF(pad_l, y), QPointF(pad_l + W, y))
            p.setPen(QColor(self.pal["sub"]))
            p.drawText(QPointF(8, y + 4), f"1e{pw}")

        for key, col, lw in (
            ("euler_step_norm", self.pal["bad"], 1.9),
            ("quat_step_norm", self.pal["amber"], 1.9),
            ("rot6d_step_norm", self.pal["accent"], 2.5),
        ):
            arr = self.loop[key]
            path = QPainterPath()
            for i, val in enumerate(arr):
                pt = QPointF(to_x(i), to_y(val))
                if i == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            p.setPen(QPen(QColor(col), lw))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        cx = to_x(min(359, self.deg))
        p.setPen(QPen(QColor(self.pal["text"]), 1.2, Qt.DashLine))
        p.drawLine(QPointF(cx, pad_t), QPointF(cx, pad_t + H))
        p.setPen(QColor(self.pal["sub"]))
        p.drawText(QPointF(pad_l, self.height() - 10), "0°")
        p.drawText(QPointF(pad_l + W * 0.5 - 12, self.height() - 10), "180°")
        p.drawText(QPointF(pad_l + W - 26, self.height() - 10), "360°")


# ---------------------------------------------------------------------------
# Tab 2: SE(3) Interpolation 3D Widget + 3-Link Planar PoE Arm
# ---------------------------------------------------------------------------

class LieInterpWidget(OrbitWidget):
    def __init__(self, Ra: np.ndarray, Rb: np.ndarray, w_ab: np.ndarray, parent: QWidget | None = None) -> None:
        super().__init__(0.35, 0.30, parent)
        self.Ra = Ra
        self.Rb = Rb
        self.w_ab = w_ab
        self.t = 0.50
        self.shape_mode = "gripper"

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.52
        sc = min(self.width() * 0.23, self.height() * 0.28) * self.zoom
        mesh = GRIPPER_SM if self.shape_mode == "gripper" else CUBE_SM
        top_z, bot_z = 0.65, -0.68

        for z in (top_z, bot_z):
            _draw_mesh(p, mesh, self.Ra, np.array([-1.25, 0.0, z]), cx, cy, sc, self.az, self.el, self.pal, 0.14)
            _draw_mesh(p, mesh, self.Rb, np.array([1.25, 0.0, z]), cx, cy, sc, self.az, self.el, self.pal, 0.14)

        for z, col in ((top_z, self.pal["bad"]), (bot_z, self.pal["good"])):
            c = QColor(col)
            c.setAlpha(115)
            p.setPen(QPen(c, 1.4, Qt.DashLine))
            p.drawLine(
                _project(np.array([-1.25, 0.0, z]), cx, cy, sc, self.az, self.el),
                _project(np.array([1.25, 0.0, z]), cx, cy, sc, self.az, self.el),
            )

        Rlin = (1.0 - self.t) * self.Ra + self.t * self.Rb
        Rlie = self.Ra @ exp_so3(self.t * self.w_ab)
        x_now = -1.25 * (1.0 - self.t) + 1.25 * self.t
        _draw_mesh(p, mesh, Rlin, np.array([x_now, 0.0, top_z]), cx, cy, sc, self.az, self.el, self.pal, 1.0)
        _draw_mesh(p, mesh, Rlie, np.array([x_now, 0.0, bot_z]), cx, cy, sc, self.az, self.el, self.pal, 1.0)

        p.setFont(QFont("Monospace", 9, QFont.Bold))
        p.setPen(QColor(self.pal["bad"]))
        p.drawText(QPointF(14, 22), "Naive Linear Blend (squashes!)")
        p.setPen(QColor(self.pal["good"]))
        p.drawText(QPointF(14, 40), "SE(3) Lie Screw (stays rigid!)")


class PoEArmWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.q = [30.0, 45.0, -35.0]
        self.pal = DARK_PALETTE
        self.setMinimumSize(280, 240)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        ox, oy = self.width() * 0.36, self.height() * 0.68
        unit = min(self.width(), self.height()) * 0.25
        lengths = [unit * 0.92, unit * 0.76, unit * 0.56]

        p.setPen(QPen(QColor(self.pal["grid"]), 1.2))
        p.drawLine(QPointF(16, oy), QPointF(self.width() - 16, oy))

        pts = [QPointF(ox, oy)]
        ang = 0.0
        for deg, L in zip(self.q, lengths):
            ang += math.radians(deg)
            prev = pts[-1]
            pts.append(QPointF(prev.x() + L * math.cos(ang), prev.y() - L * math.sin(ang)))

        p.setPen(QPen(QColor(self.pal["accent"]), 8.0, Qt.SolidLine, Qt.RoundCap))
        for i in range(len(pts) - 1):
            p.drawLine(pts[i], pts[i + 1])

        for i, pt in enumerate(pts):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.pal["mint"] if i == 3 else self.pal["text"]))
            r = 7.0 if i == 3 else 6.0
            p.drawEllipse(pt, r, r)

        ee = pts[-1]
        ux, uy = math.cos(ang), -math.sin(ang)
        yx, yy = -math.sin(ang), -math.cos(ang)
        p.setPen(QPen(QColor(self.pal["bad"]), 3.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(ee.x() + yx * 10, ee.y() + yy * 10), QPointF(ee.x() - yx * 10, ee.y() - yy * 10))
        p.drawLine(QPointF(ee.x() + yx * 10, ee.y() + yy * 10), QPointF(ee.x() + yx * 10 + ux * 16, ee.y() + yy * 10 + uy * 16))
        p.drawLine(QPointF(ee.x() - yx * 10, ee.y() - yy * 10), QPointF(ee.x() - yx * 10 + ux * 16, ee.y() - yy * 10 + uy * 16))


# ---------------------------------------------------------------------------
# Tab 3: S^2 Holonomy Globe & SPD Ellipsoids
# ---------------------------------------------------------------------------

class S2GlobeWidget(OrbitWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0.66, 0.42, parent)
        self.lon_deg = 90.0

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.52
        rad = min(self.width(), self.height()) * 0.37 * self.zoom
        _draw_globe(p, cx, cy, rad, self.az, self.el, self.pal, 0.28)

        lon = math.radians(self.lon_deg)
        A = np.array([1.0, 0.0, 0.0])
        B = np.array([math.cos(lon), math.sin(lon), 0.0])
        C = np.array([0.0, 0.0, 1.0])

        poly = []
        for p0, p1 in ((A, B), (B, C), (C, A)):
            v = s2_log(p0, p1)
            for i in range(16):
                poly.append(_project(s2_exp(p0, v * (i / 16.0)), cx, cy, rad, self.az, self.el))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(56, 189, 248, 52))
        p.drawPolygon(QPolygonF(poly))

        for p0, p1 in ((A, B), (B, C), (C, A)):
            v = s2_log(p0, p1)
            path = QPainterPath()
            for i in range(25):
                pt = _project(s2_exp(p0, v * (i / 24.0)), cx, cy, rad, self.az, self.el)
                if i == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            p.setPen(QPen(QColor(self.pal["accent"]), 2.8))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        w0 = np.array([0.0, 0.0, 0.45])
        w3 = s2_parallel_transport(C, A, s2_parallel_transport(B, C, s2_parallel_transport(A, B, w0)))
        pA = _project(A, cx, cy, rad, self.az, self.el)
        _draw_arrow(p, pA, _project(A + w0, cx, cy, rad, self.az, self.el), self.pal["good"], 3.0, "w₀")
        _draw_arrow(p, pA, _project(A + w3, cx, cy, rad, self.az, self.el), self.pal["bad"], 3.0, "w₃")

        p.setFont(QFont("Monospace", 9, QFont.Bold))
        for pt, lbl in ((A, "A"), (B, "B"), (C, "C")):
            pr = _project(pt, cx, cy, rad, self.az, self.el)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.pal["text"]))
            p.drawEllipse(pr, 4.5, 4.5)
            p.setPen(QColor(self.pal["text"]))
            p.drawText(QPointF(pr.x() + 7, pr.y() - 4), lbl)


class SPDWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.t = 0.50
        self.pal = DARK_PALETTE
        self.P0 = np.array([[5.0, 0.0], [0.0, 0.4]])
        self.P1 = np.array([[0.4, 0.0], [0.0, 5.0]])
        self.setMinimumSize(280, 240)

    def paintEvent(self, event) -> None:
        from geomlab.manifolds import spd_geodesic

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.5
        sc = min(self.width(), self.height()) * 0.165

        Pe = (1.0 - self.t) * self.P0 + self.t * self.P1
        Pr = spd_geodesic(self.P0, self.P1, self.t)

        def draw_el(M: np.ndarray, col: str, fill_alpha: int, lw: float, dashed: bool = False) -> None:
            vals, vecs = np.linalg.eigh(M)
            pts = []
            for i in range(73):
                th = (i / 72.0) * 2.0 * math.pi
                v = vecs @ np.array([math.sqrt(vals[0]) * sc * math.cos(th), math.sqrt(vals[1]) * sc * math.sin(th)])
                pts.append(QPointF(cx + v[0], cy - v[1]))
            fc = QColor(col)
            fc.setAlpha(fill_alpha)
            p.setBrush(fc)
            p.setPen(QPen(QColor(col), lw, Qt.DashLine if dashed else Qt.SolidLine))
            p.drawPolygon(QPolygonF(pts))

        draw_el(self.P0, self.pal["sub"], 18, 1.3)
        draw_el(self.P1, self.pal["sub"], 18, 1.3)
        draw_el(Pe, self.pal["bad"], 26, 2.6, dashed=True)
        draw_el(Pr, self.pal["accent"], 46, 3.0)


# ---------------------------------------------------------------------------
# Tab 4: Clebsch-Gordan 3D Tensor Body & SO(3) Bimodal Geodesic Flow
# ---------------------------------------------------------------------------

class ClebschGordanWidget(OrbitWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0.62, 0.38, parent)
        self.R = np.eye(3)
        self.u0 = np.array([0.95, 0.25, 0.15])
        self.v0 = np.array([-0.2, 0.85, 0.45])
        self.shape_mode = "gripper"

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.52
        sc = min(self.width(), self.height()) * 0.34 * self.zoom

        _draw_globe(p, cx, cy, sc * 0.98, self.az, self.el, self.pal, 0.15)
        mesh = GRIPPER_SM if self.shape_mode == "gripper" else CUBE_SM
        _draw_mesh(p, mesh, self.R, np.zeros(3), cx, cy, sc, self.az, self.el, self.pal, 0.45, 0.8)

        o = _project(np.zeros(3), cx, cy, sc, self.az, self.el)
        u = self.R @ self.u0
        v = self.R @ self.v0
        l1_base = np.cross(self.u0, self.v0)
        l1_rot = np.cross(u, v)

        p.save()
        p.setOpacity(0.32)
        _draw_arrow(p, o, _project(l1_base, cx, cy, sc, self.az, self.el), self.pal["amber"], 2.2)
        p.restore()
        _draw_arrow(p, o, _project(u, cx, cy, sc, self.az, self.el), self.pal["accent"], 3.0, "Ru")
        _draw_arrow(p, o, _project(v, cx, cy, sc, self.az, self.el), self.pal["mint"], 3.0, "Rv")
        _draw_arrow(p, o, _project(l1_rot, cx, cy, sc, self.az, self.el), self.pal["amber"], 3.4, "l=1")


class FlowSphereWidget(OrbitWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0.45, 0.28, parent)
        self.t = 0.0
        self.mode_a = exp_so3(np.array([0.0, 0.0, 1.15]))
        self.mode_b = exp_so3(np.array([-1.05, 0.0, 0.0]))
        self.particles = []
        self._seed = 42
        self.reseed()

    def reseed(self) -> None:
        from geomlab.lie_groups import log_so3

        rng = np.random.default_rng(self._seed)
        self._seed += 1
        self.particles = []
        for i in range(64):
            R0 = exp_so3(rng.normal(scale=0.4, size=3))
            base = self.mode_a if i % 2 == 0 else self.mode_b
            R1 = base @ exp_so3(rng.normal(scale=0.09, size=3))
            self.particles.append((R0, log_so3(R0.T @ R1), i % 2 == 0))
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(self.pal["canvas"]))
        cx, cy = self.width() * 0.5, self.height() * 0.52
        rad = min(self.width(), self.height()) * 0.36 * self.zoom
        _draw_globe(p, cx, cy, rad, self.az, self.el, self.pal, 0.24)

        p.setFont(QFont("Monospace", 8, QFont.Bold))
        for Rm, col, lbl, dx, dy in (
            (self.mode_a, self.pal["mint"], "Mode A", -28, -18),
            (self.mode_b, self.pal["amber"], "Mode B", 16, 18),
        ):
            pr = _project(Rm[:, 0], cx, cy, rad, self.az, self.el)
            p.setPen(QPen(QColor(col), 2.2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(pr, 13.0, 13.0)
            p.drawText(QPointF(pr.x() + dx, pr.y() + dy), lbl)

        items = []
        for R0, w, is_a in self.particles:
            Rt = R0 @ exp_so3(self.t * w)
            pos3 = Rt[:, 0]
            z_dir = Rt[:, 2]
            pc = _cam_transform(pos3, self.az, self.el)
            items.append((pc[1], pos3, z_dir, _project_cam(pc, cx, cy, rad), is_a))

        items.sort(key=lambda it: it[0], reverse=True)
        for depth, pos3, z_dir, pr, is_a in items:
            col = QColor(self.pal["mint"] if is_a else self.pal["amber"])
            col.setAlpha(242 if depth < 0 else 90)
            tip = _project(pos3 + z_dir * 0.14, cx, cy, rad, self.az, self.el)
            p.setPen(QPen(col, 1.6))
            p.drawLine(pr, tip)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(pr, 3.5, 3.5)
