"""Pillar 2: Smooth & Riemannian Manifolds (S^2, SPD cone S_{++}^n, inertia metric & Christoffel symbols)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, logm, sqrtm


# ---------------------------------------------------------------------------
# Unit Sphere S^2 (bearings, surface normals, end-effector approach axes)
# ---------------------------------------------------------------------------

def s2_exp(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Riemannian exponential map on S^2: walk from x in tangent direction v."""
    x = x / np.linalg.norm(x)
    norm_v = float(np.linalg.norm(v))
    if norm_v < 1e-12:
        return x.copy()
    return np.cos(norm_v) * x + np.sin(norm_v) * (v / norm_v)


def s2_log(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Riemannian logarithm map on S^2: tangent vector at x pointing to y."""
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    cos_th = float(np.clip(np.dot(x, y), -1.0, 1.0))
    proj = y - cos_th * x
    norm_p = float(np.linalg.norm(proj))
    if norm_p < 1e-12:
        return np.zeros_like(x)
    theta = np.arccos(cos_th)
    return theta * (proj / norm_p)


def s2_geodesic(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    return s2_exp(x, t * s2_log(x, y))


def s2_parallel_transport(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Parallel transport tangent vector w in T_x S^2 along the geodesic to T_y S^2."""
    v = s2_log(x, y)
    norm_v = float(np.linalg.norm(v))
    if norm_v < 1e-12:
        return w.copy()
    u = v / norm_v
    wv = float(np.dot(w, u))
    return w - wv * u + wv * (-np.sin(norm_v) * x + np.cos(norm_v) * u)


def spherical_triangle_holonomy(a: np.ndarray, b: np.ndarray, c: np.ndarray, w0: np.ndarray) -> dict[str, float | np.ndarray]:
    """Transport w0 in T_a S^2 around loop a -> b -> c -> a.

    By Gauss-Bonnet, the rotation angle equals the enclosed spherical triangle area!
    """
    w1 = s2_parallel_transport(a, b, w0)
    w2 = s2_parallel_transport(b, c, w1)
    w3 = s2_parallel_transport(c, a, w2)

    u0 = w0 / np.linalg.norm(w0)
    u3 = w3 / np.linalg.norm(w3)
    holonomy_angle = float(np.arccos(np.clip(np.dot(u0, u3), -1.0, 1.0)))

    # Girard's theorem / L'Huilier spherical excess formula for exact area on unit S^2
    sa = float(np.arccos(np.clip(np.dot(b, c), -1.0, 1.0)))
    sb = float(np.arccos(np.clip(np.dot(a, c), -1.0, 1.0)))
    sc = float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
    s = 0.5 * (sa + sb + sc)
    tan_e4 = np.sqrt(max(0.0, np.tan(0.5 * s) * np.tan(0.5 * (s - sa)) * np.tan(0.5 * (s - sb)) * np.tan(0.5 * (s - sc))))
    area = float(4.0 * np.arctan(tan_e4))
    return {"w_final": w3, "holonomy_angle": holonomy_angle, "area": area}


# ---------------------------------------------------------------------------
# SPD Cone S_{++}^n (stiffness matrices, covariances, manipulability ellipsoids)
# ---------------------------------------------------------------------------

def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def spd_exp(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Affine-invariant Riemannian Exp_P(S) = P^{1/2} exp(P^{-1/2} S P^{-1/2}) P^{1/2}."""
    Ph = np.real(sqrtm(P))
    Ph_inv = np.linalg.inv(Ph)
    return _sym(Ph @ expm(_sym(Ph_inv @ S @ Ph_inv)) @ Ph)


def spd_log(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Affine-invariant Riemannian Log_P(Q) = P^{1/2} log(P^{-1/2} Q P^{-1/2}) P^{1/2}."""
    Ph = np.real(sqrtm(P))
    Ph_inv = np.linalg.inv(Ph)
    inner = _sym(Ph_inv @ Q @ Ph_inv)
    return _sym(Ph @ np.real(logm(inner)) @ Ph)


def spd_geodesic(P: np.ndarray, Q: np.ndarray, t: float) -> np.ndarray:
    return spd_exp(P, t * spd_log(P, Q))


def spd_distance(P: np.ndarray, Q: np.ndarray) -> float:
    """Affine-invariant geodesic distance ||log(P^{-1/2} Q P^{-1/2})||_F."""
    Ph_inv = np.linalg.inv(np.real(sqrtm(P)))
    inner = _sym(Ph_inv @ Q @ Ph_inv)
    return float(np.linalg.norm(np.real(logm(inner)), ord="fro"))


def spd_frechet_mean(mats: list[np.ndarray], max_iters: int = 50, tol: float = 1e-10) -> np.ndarray:
    """Karcher / Fréchet mean on S_{++}^n via Riemannian gradient descent."""
    M = np.mean(mats, axis=0)
    for _ in range(max_iters):
        step = np.mean([spd_log(M, P) for P in mats], axis=0)
        if np.linalg.norm(step, ord="fro") < tol:
            break
        M = spd_exp(M, step)
    return _sym(M)


# ---------------------------------------------------------------------------
# 2-Link Planar Arm on Torus T^2: Inertia Metric M(q) & Christoffel = Coriolis
# ---------------------------------------------------------------------------

def two_link_inertia_metric(
    q: np.ndarray,
    m1: float = 1.5,
    m2: float = 1.0,
    l1: float = 0.5,
    l2: float = 0.4,
    lc1: float = 0.25,
    lc2: float = 0.2,
    I1: float = 0.04,
    I2: float = 0.02,
) -> np.ndarray:
    """Manipulator mass/inertia matrix M(q) = Riemannian metric tensor g_{ij}(q) on T^2."""
    c2 = np.cos(q[1])
    a = I1 + I2 + m1 * lc1**2 + m2 * (l1**2 + lc2**2)
    b = m2 * l1 * lc2
    d = I2 + m2 * lc2**2
    return np.array([
        [a + 2.0 * b * c2, d + b * c2],
        [d + b * c2, d],
    ], dtype=np.float64)


def christoffel_symbols_from_metric(metric_fn, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute Christoffel symbols Gamma^k_{ij} = 0.5 * g^{km} (dg_{mi}/dq^j + dg_{mj}/dq^i - dg_{ij}/dq^m)."""
    g = metric_fn(q)
    g_inv = np.linalg.inv(g)
    n = q.shape[0]
    dg = np.zeros((n, n, n), dtype=np.float64)  # dg[m, i, j] = d(g_{mi})/dq^j
    for j in range(n):
        dq = np.zeros(n)
        dq[j] = eps
        dg[:, :, j] = (metric_fn(q + dq) - metric_fn(q - dq)) / (2.0 * eps)

    Gamma = np.zeros((n, n, n), dtype=np.float64)  # Gamma[k, i, j]
    for k in range(n):
        for i in range(n):
            for j in range(n):
                s = 0.0
                for m in range(n):
                    s += g_inv[k, m] * (dg[m, i, j] + dg[m, j, i] - dg[i, j, m])
                Gamma[k, i, j] = 0.5 * s
    return Gamma


def two_link_coriolis_torque(
    q: np.ndarray,
    qd: np.ndarray,
    m2: float = 1.0,
    l1: float = 0.5,
    lc2: float = 0.2,
) -> np.ndarray:
    """Analytical Coriolis + centrifugal torque C(q, qd) qd for the 2-link arm."""
    h = -m2 * l1 * lc2 * np.sin(q[1])
    tau1 = h * (2.0 * qd[0] * qd[1] + qd[1] ** 2)
    tau2 = -h * qd[0] ** 2
    return np.array([tau1, tau2], dtype=np.float64)
