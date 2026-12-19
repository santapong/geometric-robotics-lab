#!/usr/bin/env python3
"""Native PyQt5 desktop application for Geometric Robotics Lab."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QIcon, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSlider,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desktop_app import __version__
from desktop_app.canvas3d import (
    ClebschGordanWidget,
    DARK_PALETTE,
    FlowSphereWidget,
    LIGHT_PALETTE,
    LieInterpWidget,
    PoEArmWidget,
    S2GlobeWidget,
    SPDWidget,
    Topology3DWidget,
    TopologyPlotWidget,
)
from geomlab.lie_groups import geodesic_angle_so3, log_se3, log_so3
from geomlab.manifolds import spd_geodesic
from geomlab.topology import continuity_loop_analysis, euler_zyx_to_so3, so3_to_euler_zyx, so3_to_quat


def _build_qss(pal: dict) -> str:
    return f"""
    QMainWindow, QWidget {{
        background: {pal['bg']};
        color: {pal['text']};
        font-family: "Inter", "Noto Sans Thai", "Sans Serif";
        font-size: 12px;
    }}
    QMenuBar {{
        background: {pal['surface']};
        color: {pal['text']};
        border-bottom: 1px solid {pal['border']};
    }}
    QMenuBar::item:selected, QMenu::item:selected {{
        background: {pal['accent']};
        color: #07121b;
    }}
    QMenu {{
        background: {pal['surface']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
    }}
    QToolBar {{
        background: {pal['surface']};
        border-bottom: 1px solid {pal['border']};
        spacing: 8px;
        padding: 4px 10px;
    }}
    QFrame#Sidebar, QFrame#Inspector {{
        background: {pal['surface']};
        border: 1px solid {pal['border']};
    }}
    QFrame#PaneCard {{
        background: {pal['surface']};
        border: 1px solid {pal['border']};
        border-radius: 8px;
    }}
    QLabel#PaneHeader {{
        background: {pal['panel']};
        color: {pal['text']};
        font-weight: 600;
        padding: 6px 10px;
        border-bottom: 1px solid {pal['border']};
    }}
    QLabel#SectionLabel {{
        color: {pal['sub']};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.6px;
    }}
    QPushButton#NavBtn {{
        text-align: left;
        padding: 9px 10px;
        border-radius: 7px;
        border: 1px solid transparent;
        background: transparent;
        color: {pal['sub']};
        font-weight: 600;
    }}
    QPushButton#NavBtn:hover {{
        background: {pal['panel']};
        color: {pal['text']};
    }}
    QPushButton#NavBtn:checked {{
        background: {pal['panel']};
        border: 1px solid {pal['accent']};
        color: {pal['text']};
    }}
    QPushButton {{
        background: {pal['panel']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 5px 11px;
        font-weight: 600;
    }}
    QPushButton:hover {{ border-color: {pal['accent']}; }}
    QPushButton#PrimaryBtn {{
        background: {pal['accent']};
        color: #07121b;
        border-color: {pal['accent']};
    }}
    QComboBox {{
        background: {pal['panel']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 4px 8px;
    }}
    QGroupBox {{
        background: {pal['panel']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        margin-top: 8px;
        padding: 10px 10px 8px 10px;
        font-size: 10px;
        font-weight: 700;
        color: {pal['sub']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
    }}
    QStatusBar {{
        background: {pal['panel']};
        color: {pal['sub']};
        border-top: 1px solid {pal['border']};
        font-family: "Monospace";
        font-size: 11px;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {pal['border']};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {pal['accent']};
        width: 12px;
        margin: -4px 0;
        border-radius: 6px;
    }}
    QScrollArea {{ border: none; background: transparent; }}
    """


def _wrap_pane(title: str, widget: QWidget) -> QFrame:
    card = QFrame()
    card.setObjectName("PaneCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    hdr = QLabel(title)
    hdr.setObjectName("PaneHeader")
    lay.addWidget(hdr)
    lay.addWidget(widget, 1)
    return card


def _kv_row(label: str, initial: str = "-") -> tuple[QHBoxLayout, QLabel]:
    row = QHBoxLayout()
    k = QLabel(label)
    v = QLabel(initial)
    v.setFont(QFont("Monospace", 9, QFont.Bold))
    v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    row.addWidget(k)
    row.addStretch(1)
    row.addWidget(v)
    return row, v


def _slider_block(label: str, lo: int, hi: int, val: int, on_change) -> tuple[QVBoxLayout, QSlider, QLabel]:
    box = QVBoxLayout()
    box.setSpacing(3)
    top = QHBoxLayout()
    lbl = QLabel(label)
    val_lbl = QLabel(str(val))
    val_lbl.setFont(QFont("Monospace", 9, QFont.Bold))
    top.addWidget(lbl)
    top.addStretch(1)
    top.addWidget(val_lbl)
    sl = QSlider(Qt.Horizontal)
    sl.setRange(lo, hi)
    sl.setValue(val)
    sl.valueChanged.connect(on_change)
    box.addLayout(top)
    box.addWidget(sl)
    return box, sl, val_lbl


class PlotLabel(QLabel):
    def __init__(self, img_path: Path, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.img_path = img_path
        self.title = title
        self._pixmap = QPixmap(str(img_path)) if img_path.exists() else None
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(180, 100)
        if self._pixmap is None:
            self.setText(f"Missing plot: {img_path.name}")

    def _update_scaled(self) -> None:
        if self._pixmap is not None and self.width() > 20 and self.height() > 20:
            self.setPixmap(self._pixmap.scaled(self.width() - 8, self.height() - 8, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scaled()

    def mousePressEvent(self, event) -> None:
        if self._pixmap is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(self.title)
        lay = QVBoxLayout(dlg)
        lbl = QLabel()
        lbl.setPixmap(self._pixmap.scaledToWidth(1040, Qt.SmoothTransformation))
        lay.addWidget(lbl)
        dlg.exec_()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.dark = True
        self.playing = False
        self.lie_dir = 1
        self.setWindowTitle(f"Geometric Robotics Lab v{__version__}")
        self.resize(1360, 820)

        icon_path = ROOT / "packaging" / "geometric-robotics-lab.svg"
        if not icon_path.exists():
            icon_path = Path("/usr/share/icons/hicolor/scalable/apps/geometric-robotics-lab.svg")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        # Precompute SO(3) closed loop using tested geomlab.topology!
        self.loop_data = continuity_loop_analysis(360)
        axis = np.array([0.2, 0.96, 0.19], dtype=np.float64)
        self.loop_axis = axis / np.linalg.norm(axis)

        self.Ra = euler_zyx_to_so3(np.array([-1.15, 0.25, -0.35]))
        self.Rb = euler_zyx_to_so3(np.array([1.75, -0.5, 1.05]))
        self.w_ab = log_so3(self.Ra.T @ self.Rb)

        self._build_menu_and_toolbar()
        self._build_layout()
        self._bind_shortcuts()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        self._apply_theme()
        self._set_tab(0)
        self._update_all()

    def _build_menu_and_toolbar(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_view = mb.addMenu("&View")
        self.act_theme = QAction("Toggle Dark / Light Theme", self)
        self.act_theme.setShortcut("T")
        self.act_theme.triggered.connect(self._toggle_theme)
        m_view.addAction(self.act_theme)

        act_reset = QAction("Reset Active Camera", self)
        act_reset.setShortcut("R")
        act_reset.triggered.connect(self._reset_camera)
        m_view.addAction(act_reset)

        m_help = mb.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(lambda: QMessageBox.about(
            self,
            "Geometric Robotics Lab",
            f"<b>Geometric Robotics Lab v{__version__}</b><br><br>"
            "Native PyQt5 desktop workbench for Topology, Riemannian Manifolds, "
            "Lie Groups &amp; Algebras, and Tensors in Embodied AI Robotics.<br><br>"
            "MIT License · Uses geomlab (NumPy / SciPy).",
        ))
        m_help.addAction(act_about)

        tb = QToolBar("Main Toolbar")
        tb.setMovable(False)
        self.addToolBar(tb)

        title = QLabel("  ◈ Geometric Robotics Lab  ")
        title.setFont(QFont("Sans Serif", 10, QFont.Bold))
        tb.addWidget(title)
        tb.addSeparator()

        self.breadcrumb = QLabel("  Topology  ")
        tb.addWidget(self.breadcrumb)
        spacer = QWidget()
        spacer.setMinimumWidth(20)
        spacer.setSizePolicy(spacer.sizePolicy().Expanding, spacer.sizePolicy().Preferred)
        tb.addWidget(spacer)

        self.shape_combo = QComboBox()
        self.shape_combo.addItems(["Robot Gripper", "Color Cube"])
        self.shape_combo.currentIndexChanged.connect(self._on_shape_change)
        tb.addWidget(self.shape_combo)

        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.clicked.connect(self._toggle_play)
        tb.addWidget(self.btn_play)

        btn_reset = QPushButton("↺ Reset View")
        btn_reset.clicked.connect(self._reset_camera)
        tb.addWidget(btn_reset)

        self.btn_theme = QPushButton("☀ Light")
        self.btn_theme.clicked.connect(self._toggle_theme)
        tb.addWidget(self.btn_theme)

    def _build_layout(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QHBoxLayout(central)
        root_lay.setContentsMargins(8, 8, 8, 8)
        root_lay.setSpacing(8)

        # Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(210)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(10, 12, 10, 10)
        sb_lay.setSpacing(6)

        lbl_mod = QLabel("MODULES")
        lbl_mod.setObjectName("SectionLabel")
        sb_lay.addWidget(lbl_mod)

        self.nav_btns: list[QPushButton] = []
        modules = [
            "1 · Topology\n    SO(3) ≅ ℝℙ³",
            "2 · Lie Groups\n    SE(3) && PoE",
            "3 · Manifolds\n    S² && SPD 𝒮₊₊²",
            "4 · Tensors && Flow\n    CG 1⊗1 && RFM",
            "5 · Verified Plots\n    Python Suite",
        ]
        for idx, text in enumerate(modules):
            b = QPushButton(text)
            b.setObjectName("NavBtn")
            b.setCheckable(True)
            b.clicked.connect(lambda checked, i=idx: self._set_tab(i))
            sb_lay.addWidget(b)
            self.nav_btns.append(b)

        inv_box = QGroupBox("INVARIANT SUITE")
        inv_lay = QVBoxLayout(inv_box)
        for k, v in (
            ("pytest", "6 / 6 pass"),
            ("6D MLP med", "0.96°"),
            ("6-DOF IK", "2.12e-10"),
            ("CG eq err", "1.78e-15"),
        ):
            r, vl = _kv_row(k, v)
            if "pass" in v:
                vl.setStyleSheet(f"color: {DARK_PALETTE['good']};")
            inv_lay.addLayout(r)
        sb_lay.addWidget(inv_box)
        sb_lay.addStretch(1)

        keys_lbl = QLabel("1–5 Tab  ·  Space Play\nR Reset  ·  T Theme\nDrag Orbit  ·  Scroll Zoom")
        keys_lbl.setStyleSheet("font-family: Monospace; font-size: 10px; opacity: 0.78;")
        sb_lay.addWidget(keys_lbl)
        root_lay.addWidget(sidebar)

        # Center Stage (QStackedWidget)
        self.stage = QStackedWidget()
        root_lay.addWidget(self.stage, 1)

        # Tab 1: Topology
        self.topo_3d = Topology3DWidget(self.loop_axis)
        self.topo_plot = TopologyPlotWidget(self.loop_data)
        s1 = QSplitter(Qt.Horizontal)
        s1.addWidget(_wrap_pane("3D Body R(θ) ∈ SO(3)   (drag to orbit · scroll to zoom)", self.topo_3d))
        s1.addWidget(_wrap_pane("Step Jump ‖rep(θ+Δθ) − rep(θ)‖ (log₁₀)", self.topo_plot))
        s1.setSizes([600, 460])
        self.stage.addWidget(s1)

        # Tab 2: Lie Groups
        self.lie_3d = LieInterpWidget(self.Ra, self.Rb, self.w_ab)
        self.poe_arm = PoEArmWidget()
        s2 = QSplitter(Qt.Horizontal)
        s2.addWidget(_wrap_pane("Linear Blend (top) vs. SE(3) Screw (bottom)", self.lie_3d))
        s2.addWidget(_wrap_pane("3-Link Planar PoE Arm", self.poe_arm))
        s2.setSizes([600, 460])
        self.stage.addWidget(s2)

        # Tab 3: Manifolds
        self.s2_globe = S2GlobeWidget()
        self.spd_view = SPDWidget()
        s3 = QSplitter(Qt.Horizontal)
        s3.addWidget(_wrap_pane("S² Parallel Transport & Holonomy", self.s2_globe))
        s3.addWidget(_wrap_pane("SPD Stiffness Ellipsoids 𝒮₊₊²", self.spd_view))
        s3.setSizes([560, 500])
        self.stage.addWidget(s3)

        # Tab 4: Tensors & Flow
        self.cg_view = ClebschGordanWidget()
        self.flow_view = FlowSphereWidget()
        s4 = QSplitter(Qt.Horizontal)
        s4.addWidget(_wrap_pane("Clebsch-Gordan 1⊗1 = 0⊕1⊕2 (3D Body)", self.cg_view))
        s4.addWidget(_wrap_pane("SO(3) Bimodal Geodesic Flow (3D Sphere)", self.flow_view))
        s4.setSizes([540, 520])
        self.stage.addWidget(s4)

        # Tab 5: Verified Plots Gallery
        gal_scroll = QScrollArea()
        gal_scroll.setWidgetResizable(True)
        gal_inner = QWidget()
        gal_grid = QGridLayout(gal_inner)
        gal_grid.setSpacing(10)
        plot_specs = [
            ("exp01_topology_rotations.png", "Exp 01 · Topology of SO(3) (click to enlarge)"),
            ("exp02_lie_poe_ik.png", "Exp 02 · SE(3) Screw & 6-DOF PoE IK"),
            ("exp03_manifolds_dynamics.png", "Exp 03 · SPD Stiffness Cone & Christoffel"),
            ("exp04_tensors_equivariance_rfm.png", "Exp 04 · Clebsch-Gordan & SO(3) RFM"),
        ]
        for idx, (fname, title) in enumerate(plot_specs):
            gal_grid.addWidget(_wrap_pane(title, PlotLabel(ROOT / "results" / fname, title)), idx // 2, idx % 2)
        gal_scroll.setWidget(gal_inner)
        self.stage.addWidget(gal_scroll)

        # Right Inspector (QStackedWidget)
        insp_frame = QFrame()
        insp_frame.setObjectName("Inspector")
        insp_frame.setFixedWidth(286)
        insp_outer = QVBoxLayout(insp_frame)
        insp_outer.setContentsMargins(10, 10, 10, 10)
        self.insp_stack = QStackedWidget()
        insp_outer.addWidget(self.insp_stack)
        root_lay.addWidget(insp_frame)

        # Inspector 1: Topology
        i1 = QWidget()
        i1_lay = QVBoxLayout(i1)
        g_t_param = QGroupBox("PARAMETERS")
        gp1 = QVBoxLayout(g_t_param)
        blk, self.sl_topo, self.lbl_topo = _slider_block("Loop θ", 0, 359, 42, self._update_topology)
        gp1.addLayout(blk)
        note = QLabel("Amber=+Z · Coral=+Y · Mint=−Y")
        note.setWordWrap(True)
        gp1.addWidget(note)
        i1_lay.addWidget(g_t_param)

        g_t_mat = QGroupBox("LIVE STATE · SO(3)")
        gm1 = QVBoxLayout(g_t_mat)
        self.lbl_R_mat = QLabel()
        self.lbl_R_mat.setFont(QFont("Monospace", 9))
        self.lbl_R_mat.setAlignment(Qt.AlignRight)
        gm1.addWidget(self.lbl_R_mat)
        r, self.lbl_euler = _kv_row("Euler ZYX")
        gm1.addLayout(r)
        r, self.lbl_quat = _kv_row("Quat w≥0")
        gm1.addLayout(r)
        r, self.lbl_det = _kv_row("det(R)")
        gm1.addLayout(r)
        r, self.lbl_orth = _kv_row("‖RᵀR − I‖")
        gm1.addLayout(r)
        i1_lay.addWidget(g_t_mat)

        g_t_bench = QGroupBox("PYTHON MLP BENCHMARK")
        gb1 = QVBoxLayout(g_t_bench)
        for k, v in (("Euler ZYX", "10.65° med"), ("Quat (w≥0)", "10.36° med"), ("6D Gram-Schmidt", "0.96° med")):
            row, _ = _kv_row(k, v)
            gb1.addLayout(row)
        i1_lay.addWidget(g_t_bench)
        i1_lay.addStretch(1)
        self.insp_stack.addWidget(i1)

        # Inspector 2: Lie Groups
        i2 = QWidget()
        i2_lay = QVBoxLayout(i2)
        g_l1 = QGroupBox("SE(3) INTERPOLATION")
        gl1 = QVBoxLayout(g_l1)
        blk, self.sl_lie_t, self.lbl_lie_t = _slider_block("Parameter t", 0, 100, 50, self._update_lie)
        gl1.addLayout(blk)
        r, self.lbl_lin_det = _kv_row("Linear det(R)")
        gl1.addLayout(r)
        r, self.lbl_lin_orth = _kv_row("Linear orthErr")
        gl1.addLayout(r)
        r, self.lbl_lie_det = _kv_row("Lie det(R)")
        gl1.addLayout(r)
        r, self.lbl_lie_orth = _kv_row("Lie orthErr")
        gl1.addLayout(r)
        i2_lay.addWidget(g_l1)

        g_l2 = QGroupBox("POE ARM JOINTS")
        gl2 = QVBoxLayout(g_l2)
        blk, self.sl_q1, self.lbl_q1 = _slider_block("θ₁", -150, 150, 30, self._update_lie)
        gl2.addLayout(blk)
        blk, self.sl_q2, self.lbl_q2 = _slider_block("θ₂", -150, 150, 45, self._update_lie)
        gl2.addLayout(blk)
        blk, self.sl_q3, self.lbl_q3 = _slider_block("θ₃", -150, 150, -35, self._update_lie)
        gl2.addLayout(blk)
        r, self.lbl_ee = _kv_row("EE (x, y, θ)")
        gl2.addLayout(r)
        i2_lay.addWidget(g_l2)
        i2_lay.addStretch(1)
        self.insp_stack.addWidget(i2)

        # Inspector 3: Manifolds
        i3 = QWidget()
        i3_lay = QVBoxLayout(i3)
        g_m1 = QGroupBox("S² SPHERICAL TRIANGLE")
        gm_1 = QVBoxLayout(g_m1)
        blk, self.sl_lon, self.lbl_lon = _slider_block("Vertex B lon", 20, 140, 90, self._update_manifolds)
        gm_1.addLayout(blk)
        r, self.lbl_hol = _kv_row("Holonomy ∠")
        gm_1.addLayout(r)
        r, self.lbl_area = _kv_row("Triangle Area")
        gm_1.addLayout(r)
        i3_lay.addWidget(g_m1)

        g_m2 = QGroupBox("SPD STIFFNESS CONE")
        gm_2 = QVBoxLayout(g_m2)
        blk, self.sl_spd_t, self.lbl_spd_t = _slider_block("Interpolation t", 0, 100, 50, self._update_manifolds)
        gm_2.addLayout(blk)
        r, self.lbl_euc_det = _kv_row("Euclidean det(K)")
        gm_2.addLayout(r)
        r, self.lbl_rie_det = _kv_row("Riemannian det(K)")
        gm_2.addLayout(r)
        i3_lay.addWidget(g_m2)
        i3_lay.addStretch(1)
        self.insp_stack.addWidget(i3)

        # Inspector 4: Tensors & Flow
        i4 = QWidget()
        i4_lay = QVBoxLayout(i4)
        g_c1 = QGroupBox("FRAME R ∈ SO(3)")
        gc1 = QVBoxLayout(g_c1)
        blk, self.sl_yaw, self.lbl_yaw = _slider_block("Yaw", -180, 180, 35, self._update_tensors)
        gc1.addLayout(blk)
        blk, self.sl_pitch, self.lbl_pitch = _slider_block("Pitch", -90, 90, 20, self._update_tensors)
        gc1.addLayout(blk)
        blk, self.sl_roll, self.lbl_roll = _slider_block("Roll", -180, 180, -15, self._update_tensors)
        gc1.addLayout(blk)
        r, self.lbl_l0 = _kv_row("l=0 dot (Δ)")
        gc1.addLayout(r)
        r, self.lbl_l1 = _kv_row("l=1 eq err")
        gc1.addLayout(r)
        i4_lay.addWidget(g_c1)

        g_c2 = QGroupBox("SO(3) GEODESIC FLOW")
        gc2 = QVBoxLayout(g_c2)
        blk, self.sl_flow_t, self.lbl_flow_t = _slider_block("Flow time t", 0, 100, 0, self._update_tensors)
        gc2.addLayout(blk)
        btn_reseed = QPushButton("↻ Reseed Samples")
        btn_reseed.clicked.connect(lambda: (self.flow_view.reseed(), self._update_tensors()))
        gc2.addWidget(btn_reseed)
        r, self.lbl_flow_orth = _kv_row("max ‖RᵀR − I‖")
        gc2.addLayout(r)
        i4_lay.addWidget(g_c2)
        i4_lay.addStretch(1)
        self.insp_stack.addWidget(i4)

        # Inspector 5: Gallery
        i5 = QWidget()
        i5_lay = QVBoxLayout(i5)
        g_g1 = QGroupBox("EXPERIMENT SUITE")
        gg1 = QVBoxLayout(g_g1)
        for k, v in (("Tests", "6 / 6 passed"), ("Runtime", "NumPy / SciPy"), ("Package", f"v{__version__} (.deb)"), ("Date", "2026-12-19")):
            row, _ = _kv_row(k, v)
            gg1.addLayout(row)
        i5_lay.addWidget(g_g1)
        tip = QLabel("Double-click or click any plot to open full resolution.")
        tip.setWordWrap(True)
        i5_lay.addWidget(tip)
        i5_lay.addStretch(1)
        self.insp_stack.addWidget(i5)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.orbit_widgets = [self.topo_3d, self.lie_3d, self.s2_globe, self.cg_view, self.flow_view]
        for w in self.orbit_widgets:
            w.cameraChanged.connect(lambda *_: self._refresh_status())

    def _bind_shortcuts(self) -> None:
        for i in range(5):
            sc = QShortcut(QKeySequence(str(i + 1)), self)
            sc.activated.connect(lambda idx=i: self._set_tab(idx))
        QShortcut(QKeySequence("Space"), self).activated.connect(self._toggle_play)

    def _apply_theme(self) -> None:
        pal = DARK_PALETTE if self.dark else LIGHT_PALETTE
        self.setStyleSheet(_build_qss(pal))
        self.btn_theme.setText("☀ Light" if self.dark else "☾ Dark")
        for w in (
            self.topo_3d, self.topo_plot, self.lie_3d, self.poe_arm,
            self.s2_globe, self.spd_view, self.cg_view, self.flow_view,
        ):
            w.set_palette_mode(self.dark) if hasattr(w, "set_palette_mode") else setattr(w, "pal", pal)
            w.update()

    def _toggle_theme(self) -> None:
        self.dark = not self.dark
        self._apply_theme()

    def _on_shape_change(self, idx: int) -> None:
        mode = "gripper" if idx == 0 else "cube"
        self.topo_3d.shape_mode = mode
        self.lie_3d.shape_mode = mode
        self.cg_view.shape_mode = mode
        self._update_all()

    def _set_tab(self, idx: int) -> None:
        names = ["Topology", "Lie Groups", "Manifolds", "Tensors & Flow", "Verified Plots"]
        self.stage.setCurrentIndex(idx)
        self.insp_stack.setCurrentIndex(idx)
        self.breadcrumb.setText(f"  {names[idx]}  ")
        for i, b in enumerate(self.nav_btns):
            b.setChecked(i == idx)
        self._refresh_status()

    def _reset_camera(self) -> None:
        idx = self.stage.currentIndex()
        if idx < 4:
            [self.topo_3d, self.lie_3d, self.s2_globe, self.cg_view][idx].reset_camera()
            if idx == 3:
                self.flow_view.reset_camera()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        self.btn_play.setText("❚❚ Pause" if self.playing else "▶ Play")
        if self.playing:
            if self.stage.currentIndex() in (2, 4):
                self._set_tab(0)
            self.timer.start(33)
        else:
            self.timer.stop()
        self._refresh_status()

    def _tick(self) -> None:
        idx = self.stage.currentIndex()
        if idx == 0:
            self.sl_topo.setValue((self.sl_topo.value() + 2) % 360)
        elif idx == 1:
            v = self.sl_lie_t.value() + 2 * self.lie_dir
            if v >= 100:
                v, self.lie_dir = 100, -1
            elif v <= 0:
                v, self.lie_dir = 0, 1
            self.sl_lie_t.setValue(v)
        elif idx == 3:
            self.sl_flow_t.setValue((self.sl_flow_t.value() + 2) % 101)

    def _update_topology(self) -> None:
        deg = self.sl_topo.value()
        self.lbl_topo.setText(f"{deg}°")
        R = self.loop_data["R"][deg]
        self.topo_3d.R = R
        self.topo_3d.update()
        self.topo_plot.deg = deg
        self.topo_plot.update()

        rows = [f"{R[i,0]:7.3f}  {R[i,1]:7.3f}  {R[i,2]:7.3f}" for i in range(3)]
        self.lbl_R_mat.setText("\n".join(rows))
        e = np.degrees(so3_to_euler_zyx(R))
        q = so3_to_quat(R, canonical=True)
        self.lbl_euler.setText(f"[{e[0]:.0f}°, {e[1]:.0f}°, {e[2]:.0f}°]")
        self.lbl_quat.setText(f"[{q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f}, {q[3]:.2f}]")
        self.lbl_det.setText(f"{np.linalg.det(R):.6f}")
        self.lbl_orth.setText(f"{np.linalg.norm(R.T @ R - np.eye(3)):.1e}")
        self._refresh_status()

    def _update_lie(self) -> None:
        t = self.sl_lie_t.value() / 100.0
        self.lbl_lie_t.setText(f"{t:.2f}")
        self.lie_3d.t = t
        self.lie_3d.update()

        from geomlab.lie_groups import exp_se3, exp_so3 as _eso3
        Rlin = (1.0 - t) * self.Ra + t * self.Rb
        Rlie = self.Ra @ _eso3(t * self.w_ab)
        self.lbl_lin_det.setText(f"{np.linalg.det(Rlin):.3f}")
        self.lbl_lin_orth.setText(f"{np.linalg.norm(Rlin.T @ Rlin - np.eye(3)):.3f}")
        self.lbl_lie_det.setText(f"{np.linalg.det(Rlie):.6f}")
        self.lbl_lie_orth.setText(f"{np.linalg.norm(Rlie.T @ Rlie - np.eye(3)):.1e}")

        qs = [self.sl_q1.value(), self.sl_q2.value(), self.sl_q3.value()]
        self.lbl_q1.setText(f"{qs[0]}°")
        self.lbl_q2.setText(f"{qs[1]}°")
        self.lbl_q3.setText(f"{qs[2]}°")
        self.poe_arm.q = qs
        self.poe_arm.update()
        a1, a2, a3 = map(math.radians, qs)
        x = 0.92 * math.cos(a1) + 0.76 * math.cos(a1 + a2) + 0.56 * math.cos(a1 + a2 + a3)
        y = 0.92 * math.sin(a1) + 0.76 * math.sin(a1 + a2) + 0.56 * math.sin(a1 + a2 + a3)
        self.lbl_ee.setText(f"({x:.2f}, {y:.2f}, {sum(qs):.0f}°)")
        self._refresh_status()

    def _update_manifolds(self) -> None:
        lon_deg = self.sl_lon.value()
        self.lbl_lon.setText(f"{lon_deg}°")
        self.s2_globe.lon_deg = float(lon_deg)
        self.s2_globe.update()
        lon_rad = math.radians(lon_deg)
        self.lbl_hol.setText(f"{lon_deg:.1f}° ({lon_rad:.3f} rad)")
        self.lbl_area.setText(f"{lon_rad:.3f} rad")

        t = self.sl_spd_t.value() / 100.0
        self.lbl_spd_t.setText(f"{t:.2f}")
        self.spd_view.t = t
        self.spd_view.update()
        Pe = (1.0 - t) * self.spd_view.P0 + t * self.spd_view.P1
        Pr = spd_geodesic(self.spd_view.P0, self.spd_view.P1, t)
        self.lbl_euc_det.setText(f"{np.linalg.det(Pe):.2f}")
        self.lbl_rie_det.setText(f"{np.linalg.det(Pr):.2f}")
        self._refresh_status()

    def _update_tensors(self) -> None:
        yaw, pitch, roll = self.sl_yaw.value(), self.sl_pitch.value(), self.sl_roll.value()
        self.lbl_yaw.setText(f"{yaw}°")
        self.lbl_pitch.setText(f"{pitch}°")
        self.lbl_roll.setText(f"{roll}°")
        R = euler_zyx_to_so3(np.radians([yaw, pitch, roll]))
        self.cg_view.R = R
        self.cg_view.update()
        u0, v0 = self.cg_view.u0, self.cg_view.v0
        l0_b, l0_r = float(u0 @ v0), float((R @ u0) @ (R @ v0))
        l1_err = float(np.linalg.norm(np.cross(R @ u0, R @ v0) - R @ np.cross(u0, v0)))
        self.lbl_l0.setText(f"{l0_r:.4f} (Δ={abs(l0_r - l0_b):.1e})")
        self.lbl_l1.setText(f"{l1_err:.1e}")

        t = self.sl_flow_t.value() / 100.0
        self.lbl_flow_t.setText(f"{t:.2f}")
        self.flow_view.t = t
        self.flow_view.update()
        from geomlab.lie_groups import exp_so3 as _eso3
        max_orth = max(
            float(np.linalg.norm((R0 @ _eso3(t * w)).T @ (R0 @ _eso3(t * w)) - np.eye(3)))
            for R0, w, _ in self.flow_view.particles
        )
        self.lbl_flow_orth.setText(f"{max_orth:.1e}")
        self._refresh_status()

    def _update_all(self) -> None:
        self._update_topology()
        self._update_lie()
        self._update_manifolds()
        self._update_tensors()

    def _refresh_status(self) -> None:
        idx = self.stage.currentIndex()
        cam_w = [self.topo_3d, self.lie_3d, self.s2_globe, self.cg_view, self.topo_3d][idx]
        az_deg = int(round(math.degrees(cam_w.az))) % 360
        el_deg = int(round(math.degrees(cam_w.el)))
        state = "PLAYING" if self.playing else "READY"
        shape = self.shape_combo.currentText()
        self.status.showMessage(
            f"● {state}   │   Object: {shape}   │   Cam: az={az_deg}° el={el_deg}° z={cam_w.zoom:.2f}×   │   Native Qt5"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Geometric Robotics Lab Native Desktop App")
    parser.add_argument("--tab", type=int, default=0, help="Initial tab index (0-4)")
    parser.add_argument("--screenshot", type=Path, default=None, help="Render window to PNG and exit (for headless QA)")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("geometric-robotics-lab")
    win = MainWindow()
    win._set_tab(max(0, min(4, args.tab)))
    win.show()

    if args.screenshot is not None:
        app.processEvents()
        QTimer.singleShot(150, lambda: (win.grab().save(str(args.screenshot)), app.quit()))
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
