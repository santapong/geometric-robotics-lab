"""Pillar 1: Topology of rotation representations (Euler, Quaternion, 6D Gram-Schmidt).

Demonstrates why no representation of SO(3) ~= RP^3 in R^d (d <= 4) is continuous
(Zhou et al., CVPR 2019, arXiv:1812.07035) and contrasts it with the continuous
6D embedding in R^6.
"""

from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def euler_zyx_to_so3(angles: np.ndarray) -> np.ndarray:
    """Convert ZYX Euler angles [yaw, pitch, roll] (radians) to rotation matrices (..., 3, 3)."""
    angles = np.asarray(angles, dtype=np.float64)
    yaw, pitch, roll = angles[..., 0], angles[..., 1], angles[..., 2]
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    R = np.empty(angles.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def so3_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    """Extract ZYX Euler angles [yaw, pitch, roll] from R in SO(3).

    Exhibits gimbal lock at pitch = +-pi/2 and branch jumps at +-pi.
    """
    R = np.asarray(R, dtype=np.float64)
    sp = np.clip(-R[..., 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sp)
    cos_p = np.cos(pitch)
    near_lock = np.abs(cos_p) < 1e-7

    yaw_reg = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    roll_reg = np.arctan2(R[..., 2, 1], R[..., 2, 2])

    # Gimbal lock convention: fix roll = 0, absorb angle into yaw.
    yaw_lock = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    roll_lock = np.zeros_like(yaw_lock)

    yaw = np.where(near_lock, yaw_lock, yaw_reg)
    roll = np.where(near_lock, roll_lock, roll_reg)
    return np.stack((yaw, pitch, roll), axis=-1)


def quat_to_so3(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to SO(3) rotation matrix."""
    q = _normalize(np.asarray(q, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - w * z)
    R[..., 0, 2] = 2.0 * (x * z + w * y)
    R[..., 1, 0] = 2.0 * (x * y + w * z)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - w * x)
    R[..., 2, 0] = 2.0 * (x * z - w * y)
    R[..., 2, 1] = 2.0 * (y * z + w * x)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def so3_to_quat(R: np.ndarray, canonical: bool = True) -> np.ndarray:
    """Convert rotation matrix R in SO(3) to unit quaternion [w, x, y, z].

    If canonical=True, forces w >= 0 (hemisphere projection), which introduces
    a sign jump across the w = 0 equator because q and -q represent the same rotation.
    """
    R = np.asarray(R, dtype=np.float64)
    batch_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    out = np.empty((R_flat.shape[0], 4), dtype=np.float64)

    for i, m in enumerate(R_flat):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            q = np.array([
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ])
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q = np.array([
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ])
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q = np.array([
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ])
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q = np.array([
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ])
        q = _normalize(q)
        if canonical and q[0] < 0.0:
            q = -q
        out[i] = q

    return out.reshape(batch_shape + (4,))


def so3_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Continuous 6D representation: flatten the first two columns of R in SO(3)."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate((R[..., :, 0], R[..., :, 1]), axis=-1)


def rot6d_to_so3(d6: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Project 6D vector onto SO(3) via Gram-Schmidt orthogonalization."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]
    u1 = _normalize(a1, eps)
    proj = np.sum(u1 * a2, axis=-1, keepdims=True) * u1
    u2 = _normalize(a2 - proj, eps)
    u3 = np.cross(u1, u2)
    return np.stack((u1, u2, u3), axis=-1)


def rot6d_pullback_grad(d6: np.ndarray, dL_dR: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Exact backward pass through Gram-Schmidt rot6d_to_so3 (for pure-NumPy MLP training)."""
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]

    n1 = np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), eps)
    u1 = a1 / n1
    dot12 = np.sum(u1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot12 * u1
    n2 = np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), eps)
    u2 = b2 / n2

    du1 = dL_dR[..., :, 0]
    du2 = dL_dR[..., :, 1]
    du3 = dL_dR[..., :, 2]

    # u3 = u1 x u2
    du1 = du1 + np.cross(u2, du3)
    du2 = du2 + np.cross(du3, u1)

    # u2 = b2 / n2
    db2 = (du2 - u2 * np.sum(u2 * du2, axis=-1, keepdims=True)) / n2

    # b2 = a2 - (u1 . a2) * u1
    # Note: u1 . db2 is also needed for da2 since dot12 depends on a2!
    u1_dot_db2 = np.sum(u1 * db2, axis=-1, keepdims=True)
    da2 = db2 - u1_dot_db2 * u1
    du1 = du1 - dot12 * db2 - u1_dot_db2 * a2

    # u1 = a1 / n1
    da1 = (du1 - u1 * np.sum(u1 * du1, axis=-1, keepdims=True)) / n1
    return np.concatenate((da1, da2), axis=-1)


def random_so3(rng: np.random.Generator, count: int) -> np.ndarray:
    """Sample uniformly from SO(3) (Haar measure) via normalized Gaussian quaternions."""
    q = rng.normal(size=(count, 4))
    return quat_to_so3(q)


def continuity_loop_analysis(n_steps: int = 360) -> dict[str, np.ndarray]:
    """Traverse a smooth closed geodesic loop in SO(3) passing near pitch=+-pi/2 and angle=+-pi.

    Returns parameter t in [0, 2*pi] and the representation vectors and step-norm jumps
    for Euler ZYX, canonical quaternion (w >= 0), and 6D Gram-Schmidt.
    """
    t = np.linspace(0.0, 2.0 * np.pi, n_steps, endpoint=True)
    # Smooth rotation about a tilted axis crossing both the quaternion equator and Euler lock.
    axis = _normalize(np.array([0.2, 0.96, 0.19]))
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    I = np.eye(3)
    R_loop = np.array([I + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K) for th in t])

    euler = so3_to_euler_zyx(R_loop)
    quat = so3_to_quat(R_loop, canonical=True)
    rot6d = so3_to_rot6d(R_loop)

    return {
        "t": t,
        "R": R_loop,
        "euler": euler,
        "quat": quat,
        "rot6d": rot6d,
        "euler_step_norm": np.linalg.norm(np.diff(euler, axis=0), axis=-1),
        "quat_step_norm": np.linalg.norm(np.diff(quat, axis=0), axis=-1),
        "rot6d_step_norm": np.linalg.norm(np.diff(rot6d, axis=0), axis=-1),
    }
