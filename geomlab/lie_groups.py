"""Pillar 3: Lie Groups and Lie Algebras (SO(3), SE(3), Adjoint, PoE Kinematics & IK).

Follows conventions of:
  - Sola, Deray & Atchuthan, "A micro Lie theory for state estimation in robotics" (arXiv:1812.01537)
  - Lynch & Park, "Modern Robotics: Mechanics, Planning, and Control"
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# SO(3) / so(3)
# ---------------------------------------------------------------------------

def hat_so3(w: np.ndarray) -> np.ndarray:
    """Map angular velocity vector w in R^3 to skew-symmetric matrix in so(3)."""
    w = np.asarray(w, dtype=np.float64)
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = np.zeros_like(wx)
    return np.stack((
        np.stack((z, -wz, wy), axis=-1),
        np.stack((wz, z, -wx), axis=-1),
        np.stack((-wy, wx, z), axis=-1),
    ), axis=-2)


def vee_so3(W: np.ndarray) -> np.ndarray:
    """Inverse of hat_so3: extract R^3 vector from skew-symmetric matrix in so(3)."""
    W = np.asarray(W, dtype=np.float64)
    return np.stack((W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]), axis=-1)


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula Exp: so(3) -> SO(3) with small-angle Taylor safeguard."""
    w = np.asarray(w, dtype=np.float64)
    theta = np.linalg.norm(w, axis=-1, keepdims=True)[..., None]
    K = hat_so3(w)
    I = np.broadcast_to(np.eye(3), K.shape).copy()

    safe_theta = np.where(theta < 1e-6, 1.0, theta)
    A = np.where(theta < 1e-6, 1.0 - theta**2 / 6.0, np.sin(safe_theta) / safe_theta)
    B = np.where(
        theta < 1e-6,
        0.5 - theta**2 / 24.0,
        (1.0 - np.cos(safe_theta)) / (safe_theta**2),
    )
    return I + A * K + B * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithm map Log: SO(3) -> so(3) (returns vector w in R^3).

    Handles both small angles (theta -> 0) and the pi boundary (theta -> pi).
    """
    R = np.asarray(R, dtype=np.float64)
    batch_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    out = np.empty((R_flat.shape[0], 3), dtype=np.float64)

    for i, m in enumerate(R_flat):
        tr = np.clip((np.trace(m) - 1.0) * 0.5, -1.0, 1.0)
        theta = np.arccos(tr)
        if theta < 1e-6:
            # First-order approximation: (R - R^T) / 2
            out[i] = vee_so3(0.5 * (m - m.T))
        elif np.pi - theta < 1e-4:
            # Near theta = pi, sin(theta) -> 0; extract rotation axis from (R + I) / 2.
            diag = np.clip(0.5 * (np.diag(m) + 1.0), 0.0, 1.0)
            axis = np.sqrt(diag)
            # Recover consistent signs using the largest component.
            idx = int(np.argmax(axis))
            for j in range(3):
                if j != idx:
                    sign = 1.0 if m[j, idx] >= 0.0 else -1.0
                    axis[j] *= sign
            norm = np.linalg.norm(axis)
            axis = axis / max(norm, 1e-12)
            out[i] = theta * axis
        else:
            coeff = theta / (2.0 * np.sin(theta))
            out[i] = coeff * vee_so3(m - m.T)

    return out.reshape(batch_shape + (3,))


def geodesic_angle_so3(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Bi-invariant geodesic angle (radians) between R1, R2 in SO(3)."""
    R_err = np.swapaxes(R1, -1, -2) @ R2
    tr = np.trace(R_err, axis1=-2, axis2=-1)
    return np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))


def left_jacobian_so3(w: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(w) of SO(3), mapping delta-tangent to body-independent increment."""
    w = np.asarray(w, dtype=np.float64)
    theta = np.linalg.norm(w)
    K = hat_so3(w)
    I = np.eye(3)
    if theta < 1e-6:
        return I + (0.5 - theta**2 / 24.0) * K + (1.0 / 6.0 - theta**2 / 120.0) * (K @ K)
    A = (1.0 - np.cos(theta)) / (theta**2)
    B = (theta - np.sin(theta)) / (theta**3)
    return I + A * K + B * (K @ K)


def left_jacobian_inv_so3(w: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian J_l^{-1}(w) of SO(3)."""
    w = np.asarray(w, dtype=np.float64)
    theta = np.linalg.norm(w)
    K = hat_so3(w)
    I = np.eye(3)
    if theta < 1e-6:
        return I - 0.5 * K + (1.0 / 12.0 + theta**2 / 720.0) * (K @ K)
    # 1/theta^2 - (1 + cos(theta)) / (2 * theta * sin(theta))
    coeff = (1.0 / theta**2) - ((1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta)))
    return I - 0.5 * K + coeff * (K @ K)


def right_jacobian_so3(w: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(w) = J_l(-w)."""
    return left_jacobian_so3(-np.asarray(w, dtype=np.float64))


# ---------------------------------------------------------------------------
# SE(3) / se(3) — twist convention xi = [v (linear), w (angular)] in R^6
# ---------------------------------------------------------------------------

def hat_se3(xi: np.ndarray) -> np.ndarray:
    """Map twist xi = [v, w] in R^6 to 4x4 matrix in se(3)."""
    xi = np.asarray(xi, dtype=np.float64)
    v, w = xi[:3], xi[3:]
    M = np.zeros((4, 4), dtype=np.float64)
    M[:3, :3] = hat_so3(w)
    M[:3, 3] = v
    return M


def vee_se3(M: np.ndarray) -> np.ndarray:
    """Inverse of hat_se3: extract [v, w] in R^6 from 4x4 se(3) matrix."""
    M = np.asarray(M, dtype=np.float64)
    return np.concatenate((M[:3, 3], vee_so3(M[:3, :3])))


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """Closed-form exponential map Exp: se(3) -> SE(3) using left Jacobian V(w) = J_l(w)."""
    xi = np.asarray(xi, dtype=np.float64)
    v, w = xi[:3], xi[3:]
    R = exp_so3(w)
    V = left_jacobian_so3(w)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def log_se3(T: np.ndarray) -> np.ndarray:
    """Closed-form logarithm map Log: SE(3) -> se(3), returning twist [v, w]."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    p = T[:3, 3]
    w = log_so3(R)
    V_inv = left_jacobian_inv_so3(w)
    v = V_inv @ p
    return np.concatenate((v, w))


def se3_inv(T: np.ndarray) -> np.ndarray:
    """Exact group inverse in SE(3) (avoids numerical matrix inversion)."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ p)
    return T_inv


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    """6x6 Adjoint matrix Ad_T transforming twists [v, w] from frame B to frame A (T = T_AB)."""
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat_so3(p) @ R
    Ad[3:, 3:] = R
    return Ad


def coadjoint_se3(T: np.ndarray) -> np.ndarray:
    """6x6 Co-Adjoint matrix (Ad_{T^{-1}})^T transforming wrenches [f, tau] from B to A.

    Preserves instantaneous mechanical power: F_A^T V_A = F_B^T V_B.
    """
    return adjoint_se3(se3_inv(T)).T


# Perturbation operators (micro Lie theory)
def boxplus_right(T: np.ndarray, xi: np.ndarray) -> np.ndarray:
    return T @ exp_se3(xi)


def boxminus_right(T2: np.ndarray, T1: np.ndarray) -> np.ndarray:
    return log_se3(se3_inv(T1) @ T2)


def boxplus_left(xi: np.ndarray, T: np.ndarray) -> np.ndarray:
    return exp_se3(xi) @ T


def boxminus_left(T2: np.ndarray, T1: np.ndarray) -> np.ndarray:
    return log_se3(T2 @ se3_inv(T1))


# ---------------------------------------------------------------------------
# Product of Exponentials (PoE) Kinematics & Lie-Group Gauss-Newton IK
# ---------------------------------------------------------------------------

def default_6dof_arm() -> tuple[np.ndarray, np.ndarray]:
    """Space-frame screw axes S (6, 6) and home pose M (4, 4) for a 6-DOF articulated arm.

    Roughly UR-style proportions (meters): shoulder, upper arm, forearm, spherical-ish wrist.
    Twist ordering: [v_x, v_y, v_z, w_x, w_y, w_z].
    """
    L1, L2, L3, L4 = 0.16, 0.42, 0.38, 0.12
    joint_axes = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ])
    joint_pts = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, L1],
        [L2, 0.0, L1],
        [L2 + L3, 0.0, L1],
        [L2 + L3, 0.0, L1],
        [L2 + L3, 0.0, L1 - L4],
    ])
    S = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        w = joint_axes[i]
        v = -np.cross(w, joint_pts[i])
        S[:, i] = np.concatenate((v, w))

    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = [L2 + L3, 0.0, L1 - L4]
    return S, M


def poe_fk_space(S: np.ndarray, M: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Product of Exponentials forward kinematics: T(q) = prod_i exp(S_i^ q_i) M."""
    T = np.eye(4, dtype=np.float64)
    for i in range(S.shape[1]):
        T = T @ exp_se3(S[:, i] * q[i])
    return T @ M


def space_jacobian(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Geometric space Jacobian J_s(q) in R^{6 x n} using Adjoint transformations."""
    n = S.shape[1]
    J = np.zeros((6, n), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    for i in range(n):
        J[:, i] = adjoint_se3(T) @ S[:, i]
        T = T @ exp_se3(S[:, i] * q[i])
    return J


def body_jacobian(S: np.ndarray, M: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Geometric body Jacobian J_b(q) = Ad_{T(q)^{-1}} J_s(q)."""
    T = poe_fk_space(S, M, q)
    return adjoint_se3(se3_inv(T)) @ space_jacobian(S, q)


def numerical_ik_se3(
    S: np.ndarray,
    M: np.ndarray,
    T_target: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 40,
    damping: float = 1e-2,
    tol: float = 1e-6,
) -> tuple[np.ndarray, list[float]]:
    """Damped Lie-group Gauss-Newton IK using body-frame error xi_b = Log(T(q)^{-1} T_target)."""
    q = np.array(q_init, dtype=np.float64)
    errors: list[float] = []
    n = S.shape[1]
    I_n = np.eye(n)

    for _ in range(max_iters):
        T = poe_fk_space(S, M, q)
        xi_b = boxminus_right(T_target, T)
        err = float(np.linalg.norm(xi_b))
        errors.append(err)
        if err < tol:
            break
        J_b = body_jacobian(S, M, q)
        # Levenberg-Marquardt / damped least squares step on manifold tangent
        dq = np.linalg.solve(J_b.T @ J_b + (damping**2) * I_n, J_b.T @ xi_b)
        step_norm = np.linalg.norm(dq)
        if step_norm > 0.5:
            dq *= 0.5 / step_norm
        q = q + dq

    return q, errors
