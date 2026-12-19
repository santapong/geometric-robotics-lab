"""Experiment 03: Riemannian Manifolds — S^2 Holonomy, SPD Stiffness Cone & Christoffel = Coriolis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geomlab.manifolds import (
    christoffel_symbols_from_metric,
    spd_frechet_mean,
    spd_geodesic,
    spherical_triangle_holonomy,
    two_link_coriolis_torque,
    two_link_inertia_metric,
)


def _ellipse_points(P: np.ndarray, n: int = 80) -> np.ndarray:
    ang = np.linspace(0, 2.0 * np.pi, n)
    circle = np.stack((np.cos(ang), np.sin(ang)), axis=0)
    vals, vecs = np.linalg.eigh(P)
    axes_mat = vecs @ np.diag(np.sqrt(vals))
    return axes_mat @ circle


def run(results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1) S^2 parallel transport holonomy around right spherical octant
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    c = np.array([0.0, 0.0, 1.0])
    w0 = np.array([0.0, 1.0, 0.0])
    hol = spherical_triangle_holonomy(a, b, c, w0)

    # 2) SPD cone S_{++}^2: compare Euclidean vs. affine-invariant Riemannian interpolation
    P0 = np.array([[5.0, 0.0], [0.0, 0.4]])   # stiff along x, soft along y
    P1 = np.array([[0.4, 0.0], [0.0, 5.0]])   # soft along x, stiff along y
    ts = np.linspace(0.0, 1.0, 41)
    det_euc = [float(np.linalg.det((1.0 - t) * P0 + t * P1)) for t in ts]
    det_rie = [float(np.linalg.det(spd_geodesic(P0, P1, float(t)))) for t in ts]
    P_mean = spd_frechet_mean([P0, P1])

    # 3) 2-link arm on T^2: prove Gamma^k_{ij} qd^i qd^j = M^{-1} C(q, qd) qd
    q = np.array([0.4, 1.1])
    qd = np.array([1.3, -0.8])
    M_q = two_link_inertia_metric(q)
    Gamma = christoffel_symbols_from_metric(two_link_inertia_metric, q)
    # Christoffel acceleration term (for zero external torque: qdd^k = -Gamma^k_{ij} qd^i qd^j)
    coriolis_from_gamma = M_q @ np.einsum("kij,i,j->k", Gamma, qd, qd)
    coriolis_analytic = two_link_coriolis_torque(q, qd)
    christoffel_err = float(np.linalg.norm(coriolis_from_gamma - coriolis_analytic))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ts, det_euc, label="Euclidean Linear (det swells!)", lw=2.0, color="#e15759")
    axes[0].plot(ts, det_rie, label="Riemannian SPD (det constant = 2.0)", lw=2.2, color="#4e79a7")
    axes[0].set_title("SPD Stiffness Matrix Determinant During Interpolation")
    axes[0].set_xlabel("Interpolation parameter t")
    axes[0].set_ylabel("det(K(t))")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for t, ls in [(0.0, "-"), (0.5, "-"), (1.0, "-")]:
        Pe = (1.0 - t) * P0 + t * P1
        Pr = spd_geodesic(P0, P1, t)
        ce = _ellipse_points(Pe)
        cr = _ellipse_points(Pr)
        if t == 0.5:
            axes[1].plot(ce[0], ce[1], "--", lw=2.0, color="#e15759", label="Euclidean midpoint")
            axes[1].plot(cr[0], cr[1], "-", lw=2.2, color="#4e79a7", label="Riemannian midpoint")
        else:
            axes[1].plot(ce[0], ce[1], ls=ls, lw=1.4, color="gray", alpha=0.7)
    axes[1].set_aspect("equal")
    axes[1].set_title("Stiffness Ellipsoids on S_{++}^2 (Midpoint Comparison)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig_path = results_dir / "exp03_manifolds_dynamics.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "exp03_manifolds_dynamics",
        "s2_triangle_holonomy_rad": round(float(hol["holonomy_angle"]), 6),
        "s2_triangle_exact_area_rad": round(float(hol["area"]), 6),
        "spd_det_endpoints": round(det_rie[0], 4),
        "spd_euclidean_midpoint_det": round(det_euc[len(ts) // 2], 4),
        "spd_riemannian_midpoint_det": round(det_rie[len(ts) // 2], 4),
        "spd_frechet_mean_det": round(float(np.linalg.det(P_mean)), 4),
        "christoffel_vs_coriolis_err": christoffel_err,
        "figure": fig_path.name,
    }
    (results_dir / "exp03_manifolds_dynamics.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1] / "results"), indent=2))
