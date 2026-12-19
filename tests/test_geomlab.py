"""Unit tests verifying mathematical invariants of geomlab."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geomlab.lie_groups import (
    adjoint_se3,
    body_jacobian,
    boxminus_right,
    boxplus_right,
    coadjoint_se3,
    default_6dof_arm,
    exp_se3,
    exp_so3,
    geodesic_angle_so3,
    left_jacobian_inv_so3,
    left_jacobian_so3,
    log_se3,
    log_so3,
    numerical_ik_se3,
    poe_fk_space,
    se3_inv,
    space_jacobian,
)
from geomlab.manifolds import (
    christoffel_symbols_from_metric,
    s2_exp,
    s2_geodesic,
    s2_log,
    spd_exp,
    spd_frechet_mean,
    spd_geodesic,
    spd_log,
    spherical_triangle_holonomy,
    two_link_coriolis_torque,
    two_link_inertia_metric,
)
from geomlab.tensors import check_cg_equivariance, verify_twist_wrench_power_invariance
from geomlab.topology import (
    continuity_loop_analysis,
    euler_zyx_to_so3,
    quat_to_so3,
    random_so3,
    rot6d_pullback_grad,
    rot6d_to_so3,
    so3_to_euler_zyx,
    so3_to_quat,
    so3_to_rot6d,
)


def test_topology_roundtrips_and_continuity() -> None:
    rng = np.random.default_rng(1)
    R = random_so3(rng, 40)

    assert np.allclose(euler_zyx_to_so3(so3_to_euler_zyx(R)), R, atol=1e-9)
    assert np.allclose(quat_to_so3(so3_to_quat(R)), R, atol=1e-9)
    assert np.allclose(rot6d_to_so3(so3_to_rot6d(R)), R, atol=1e-12)

    # Double cover: q and -q map to identical SO(3) matrix
    q = so3_to_quat(R[0])
    assert np.allclose(quat_to_so3(q), quat_to_so3(-q), atol=1e-12)

    # Continuity loop: 6D stays smooth while Euler & canonical quaternion jump
    loop = continuity_loop_analysis(360)
    assert np.max(loop["rot6d_step_norm"]) < 0.05
    assert np.max(loop["euler_step_norm"]) > 1.0
    assert np.max(loop["quat_step_norm"]) > 1.0


def test_rot6d_pullback_grad_matches_finite_diff() -> None:
    rng = np.random.default_rng(2)
    d6 = rng.normal(size=6)
    target = random_so3(rng, 1)[0]
    R = rot6d_to_so3(d6)
    g_analytic = rot6d_pullback_grad(d6, 2.0 * (R - target))

    eps = 1e-6
    g_fd = np.zeros(6)
    for i in range(6):
        dp = np.zeros(6)
        dp[i] = eps
        lp = np.sum((rot6d_to_so3(d6 + dp) - target) ** 2)
        lm = np.sum((rot6d_to_so3(d6 - dp) - target) ** 2)
        g_fd[i] = (lp - lm) / (2.0 * eps)
    assert np.allclose(g_analytic, g_fd, atol=1e-6)


def test_so3_and_se3_exp_log_and_boundaries() -> None:
    rng = np.random.default_rng(3)
    # Small angle
    w_small = np.array([1e-8, -2e-8, 3e-8])
    assert np.allclose(log_so3(exp_so3(w_small)), w_small, atol=1e-12)
    # Pi boundary
    w_pi = np.array([0.0, 0.0, np.pi])
    assert geodesic_angle_so3(exp_so3(log_so3(exp_so3(w_pi))), exp_so3(w_pi)) < 1e-6

    # Left Jacobian inverse
    w = rng.normal(scale=0.9, size=3)
    assert np.allclose(left_jacobian_so3(w) @ left_jacobian_inv_so3(w), np.eye(3), atol=1e-10)

    # SE(3) round-trip & boxplus/boxminus
    for _ in range(20):
        xi = rng.normal(scale=0.6, size=6)
        T = exp_se3(xi)
        assert np.allclose(log_se3(T), xi, atol=1e-9)
        assert np.allclose(T @ se3_inv(T), np.eye(4), atol=1e-12)

    T1 = exp_se3(rng.normal(scale=0.5, size=6))
    delta = rng.normal(scale=0.2, size=6)
    T2 = boxplus_right(T1, delta)
    assert np.allclose(boxminus_right(T2, T1), delta, atol=1e-9)

    # Adjoint homomorphism: Ad(T1 T2) = Ad(T1) Ad(T2)
    assert np.allclose(adjoint_se3(T1 @ T2), adjoint_se3(T1) @ adjoint_se3(T2), atol=1e-11)


def test_poe_jacobian_and_ik() -> None:
    S, M = default_6dof_arm()
    q = np.array([0.3, -0.4, 0.7, -0.2, 0.5, -0.6])
    J_b = body_jacobian(S, M, q)
    T0 = poe_fk_space(S, M, q)

    eps = 1e-6
    J_fd = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        Tp = poe_fk_space(S, M, q + dq)
        J_fd[:, i] = log_se3(se3_inv(T0) @ Tp) / eps
    assert np.allclose(J_b, J_fd, atol=1e-5)
    assert np.allclose(adjoint_se3(se3_inv(T0)) @ space_jacobian(S, q), J_b, atol=1e-12)

    T_target = poe_fk_space(S, M, np.array([-0.9, 0.25, 1.1, 0.4, -0.6, 1.2]))
    q_sol, _ = numerical_ik_se3(S, M, T_target, q, max_iters=50, damping=1e-2, tol=1e-8)
    assert np.linalg.norm(log_se3(se3_inv(poe_fk_space(S, M, q_sol)) @ T_target)) < 1e-6


def test_manifolds_s2_spd_and_christoffel() -> None:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    c = np.array([0.0, 0.0, 1.0])
    assert np.allclose(s2_exp(a, s2_log(a, b)), b, atol=1e-12)
    assert np.isclose(np.linalg.norm(s2_geodesic(a, b, 0.37)), 1.0, atol=1e-12)
    hol = spherical_triangle_holonomy(a, b, c, np.array([0.0, 1.0, 0.0]))
    assert np.isclose(hol["holonomy_angle"], hol["area"], atol=1e-10)
    assert np.isclose(hol["area"], np.pi / 2.0, atol=1e-10)

    P0 = np.array([[4.0, 0.5], [0.5, 1.0]])
    P1 = np.array([[1.0, -0.4], [-0.4, 4.0]])
    assert np.allclose(spd_exp(P0, spd_log(P0, P1)), P1, atol=1e-10)
    mid = spd_geodesic(P0, P1, 0.5)
    assert np.isclose(np.linalg.det(mid), np.sqrt(np.linalg.det(P0) * np.linalg.det(P1)), atol=1e-9)
    mean = spd_frechet_mean([P0, P1])
    assert np.allclose(mean, mid, atol=1e-8)

    q = np.array([0.4, 1.1])
    qd = np.array([1.3, -0.8])
    M_q = two_link_inertia_metric(q)
    Gamma = christoffel_symbols_from_metric(two_link_inertia_metric, q)
    assert np.allclose(
        M_q @ np.einsum("kij,i,j->k", Gamma, qd, qd),
        two_link_coriolis_torque(q, qd),
        atol=1e-6,
    )


def test_tensors_duality_and_cg_equivariance() -> None:
    rng = np.random.default_rng(7)
    T_ab = exp_se3(rng.normal(scale=0.6, size=6))
    twist_b = rng.normal(size=6)
    wrench_b = rng.normal(size=6)
    res = verify_twist_wrench_power_invariance(T_ab, twist_b, wrench_b)
    assert res["abs_error"] < 1e-11
    assert np.allclose(coadjoint_se3(T_ab) @ adjoint_se3(T_ab).T, np.eye(6), atol=1e-12)

    R = random_so3(rng, 1)[0]
    eq = check_cg_equivariance(R, rng.normal(size=3), rng.normal(size=3))
    assert eq["err_l0"] < 1e-12
    assert eq["err_l1"] < 1e-12
    assert eq["err_l2"] < 1e-12
