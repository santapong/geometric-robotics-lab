# Geometric Robotics Lab

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-38bdf8?style=for-the-badge&logo=github)](https://santapong.github.io/geometric-robotics-lab/)
[![CI](https://github.com/santapong/geometric-robotics-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/santapong/geometric-robotics-lab/actions/workflows/ci.yml)
[![Deploy to GitHub Pages](https://github.com/santapong/geometric-robotics-lab/actions/workflows/deploy.yml/badge.svg)](https://github.com/santapong/geometric-robotics-lab/actions/workflows/deploy.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg?style=for-the-badge)](LICENSE)

An interactive research & learning lab for **Topology**, **Riemannian Manifolds**, **Lie Groups & Algebras**, and **Tensors** in **Embodied AI Robotics**.

Includes:
- **Native PyQt5 Linux desktop app (`.deb`)** (`desktop_app/`, `packaging/`) — true Qt5 desktop window (no WebView/browser!) with shaded 3D Gripper/Cube, `QSplitter` panes, dark/light themes, menus, and drag-to-orbit.
- **Interactive web workbench** (`index.html`, `app.css`, `app.js`) for GitHub Pages.
- **Pure NumPy/SciPy math library** (`geomlab/`) implementing every core operator from first principles.
- **4 runnable experiments** (`experiments/`) generating JSON summaries and Matplotlib figures in `results/`.
- **Mathematical invariant test suite** (`tests/test_geomlab.py`).

## Preview Gallery

| Exp 01 · Topology of `SO(3)` & MLP Benchmark | Exp 02 · `SE(3)` Screw & 6-DOF PoE IK |
|---|---|
| ![Topology of SO(3)](results/exp01_topology_rotations.png) | ![SE(3) Screw & IK](results/exp02_lie_poe_ik.png) |
| **6D Gram-Schmidt** stays smooth (max jump `0.018`) vs. Euler `6.19` and Quaternion `2.00`; test median error drops to **`0.96°`**. | Linear blending collapses `det(R)` to `0.2349`; `SE(3)` screw preserves **`1.000000`**. Lie-group IK converges in 21 iters (`2.12e-10`). |

| Exp 03 · SPD Stiffness Cone (`𝒮₊₊²`) | Exp 04 · `SO(3)` Riemannian Flow Matching |
|---|---|
| ![SPD Stiffness Cone](results/exp03_manifolds_dynamics.png) | ![SO(3) RFM](results/exp04_tensors_equivariance_rfm.png) |
| Euclidean midpoint swells `det(K)` from `2.00 → 7.29`; Riemannian geodesic keeps **`2.00`**. `‖MΓq̇q̇ − Cq̇‖ = 2.25e-11`. | Pure-NumPy MLP learns a bimodal target on `SO(3)` via geodesic flow matching (`max ‖RᵀR − I‖ = 2.39e-15`). |

## Folder Structure

```text
geometric-robotics-lab/
├── desktop_app/                # Native PyQt5 desktop app (zero WebView/browser)
│   ├── canvas3d.py             # QPainter shaded 3D meshes, globes, plots
│   └── main.py                 # QMainWindow, splitters, menus, themes, inspector
├── packaging/                  # Debian .deb builder, .desktop entry & SVG icon
│   ├── build_deb.sh
│   ├── geometric-robotics-lab.desktop
│   └── geometric-robotics-lab.svg
├── index.html                  # Optional static web workbench (GitHub Pages)
├── app.css
├── app.js
├── geomlab/
│   ├── topology.py             # Euler ZYX, Quaternion (double cover), 6D Gram-Schmidt + exact pullback
│   ├── lie_groups.py           # SO(3), SE(3), Exp/Log, Jacobians, Adjoint, PoE FK & Gauss-Newton IK
│   ├── manifolds.py            # S^2 geodesics/holonomy, SPD cone S_{++}^n, M(q) & Christoffel=Coriolis
│   └── tensors.py              # Twist/wrench power duality, CG 1⊗1=0⊕1⊕2, pure-NumPy SO(3) RFM MLP
├── experiments/
│   ├── exp01_topology_rotations.py
│   ├── exp02_lie_poe_ik.py
│   ├── exp03_manifolds_dynamics.py
│   ├── exp04_tensors_equivariance_rfm.py
│   └── run_all.py
├── tests/
│   └── test_geomlab.py         # Pytest verification of every geometric invariant
├── results/                    # Generated PNG plots & JSON metrics
├── .github/workflows/          # CI (pytest + experiments) & GitHub Pages deploy
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Install Native Desktop App (`.deb` — Ubuntu / Debian)
Build the package cleanly with `dpkg-deb` (no root required to build):
```bash
bash packaging/build_deb.sh
# Produces dist/geometric-robotics-lab_1.0.0_all.deb + .sha256

# Install system-wide & launch from your app menu or terminal:
sudo apt install ./dist/geometric-robotics-lab_1.0.0_all.deb
geometric-robotics-lab

# Uninstall later if needed:
sudo apt remove geometric-robotics-lab
```
You can also run it directly from source without installing:
```bash
python3 -m desktop_app.main
```

**Optional web preview:** `python3 -m http.server 8000` (or `python3 launch_desktop.py`).

**Studio controls:** drag any 3D viewport to orbit · scroll to zoom · double-click or press `R` to reset camera · `1–5` switch modules · `Space` play/pause · `T` dark/light theme.

### 2. Run Tests & Re-generate Experiments
```bash
pip install -r requirements.txt
pytest -v tests/test_geomlab.py
python3 experiments/run_all.py
```

## Publish on GitHub (Manual Web Step + Plain Git)
1. Create a **Public** repository named `geometric-robotics-lab` (no README/license/gitignore) at: <https://github.com/new>
2. Push both `main` and `develop`:
   ```bash
   git remote add origin git@github.com:santapong/geometric-robotics-lab.git
   git push -u origin main develop
   ```
3. Enable GitHub Pages at **Settings → Pages → Source: GitHub Actions** so `deploy.yml` publishes `https://santapong.github.io/geometric-robotics-lab/`.

## Key References
- Solà, Deray & Atchuthan, *A micro Lie theory for state estimation in robotics*, [`arXiv:1812.01537`](https://arxiv.org/abs/1812.01537)
- Zhou et al., *On the Continuity of Rotation Representations in Neural Networks*, CVPR 2019, [`arXiv:1812.07035`](https://arxiv.org/abs/1812.07035)
- Chen & Lipman, *Flow Matching on General Geometries*, [`arXiv:2302.03660`](https://arxiv.org/abs/2302.03660)
- Braun, Jaquier, Rozo & Asfour, *Riemannian Flow Matching Policy for Robot Motion Learning*, IROS 2024, [`arXiv:2403.10672`](https://arxiv.org/abs/2403.10672)
- Geiger & Smidt, *e3nn: Euclidean Neural Networks*, [`arXiv:2207.09453`](https://arxiv.org/abs/2207.09453)
- Lynch & Park, *Modern Robotics: Mechanics, Planning, and Control*

## Scope & License
MIT License. All experiments run locally in pure NumPy/SciPy (no GPU/PyTorch required). To scale up to production robot learning, port the same operators to `PyPose`, `Theseus`, `jaxlie`, or `e3nn`.
