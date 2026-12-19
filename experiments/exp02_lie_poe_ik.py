"""Experiment 02: Lie Groups (SE(3) Screw Interpolation vs. Naive Linear, PoE FK & Gauss-Newton IK)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geomlab.lie_groups import (
    default_6dof_arm,
    exp_se3,
    log_se3,
    numerical_ik_se3,
    poe_fk_space,
    se3_inv,
)


def run(results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    S, M = default_6dof_arm()

    q_a = np.array([0.2, -0.5, 0.8, -0.3, 0.4, 0.1])
    q_b = np.array([-1.2, 0.3, 1.3, 0.5, -0.9, 1.7])
    T_a = poe_fk_space(S, M, q_a)
    T_b = poe_fk_space(S, M, q_b)

    # Compare naive Euclidean matrix blend vs. SE(3) screw geodesic Exp(t * Log(T_a^{-1} T_b))
    ts = np.linspace(0.0, 1.0, 50)
    xi_ab = log_se3(se3_inv(T_a) @ T_b)
    lin_det, lin_orth_err = [], []
    lie_det, lie_orth_err = [], []
    for t in ts:
        T_lin = (1.0 - t) * T_a + t * T_b
        R_lin = T_lin[:3, :3]
        lin_det.append(float(np.linalg.det(R_lin)))
        lin_orth_err.append(float(np.linalg.norm(R_lin.T @ R_lin - np.eye(3), ord="fro")))

        T_lie = T_a @ exp_se3(t * xi_ab)
        R_lie = T_lie[:3, :3]
        lie_det.append(float(np.linalg.det(R_lie)))
        lie_orth_err.append(float(np.linalg.norm(R_lie.T @ R_lie - np.eye(3), ord="fro")))

    # Lie-group Gauss-Newton IK
    q_init = np.array([0.0, 0.1, 0.2, -0.1, 0.0, 0.0])
    q_sol, ik_errors = numerical_ik_se3(S, M, T_b, q_init, max_iters=40, damping=1e-2, tol=1e-8)
    T_sol = poe_fk_space(S, M, q_sol)
    final_twist_err = float(np.linalg.norm(log_se3(se3_inv(T_sol) @ T_b)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ts, lin_det, label="Naive Linear det(R)", lw=2.0, color="#e15759")
    axes[0].plot(ts, lie_det, label="SE(3) Screw det(R) = 1.0", lw=2.2, color="#4e79a7")
    axes[0].axhline(1.0, ls="--", lw=1.0, color="gray", alpha=0.6)
    axes[0].set_title("Rigid-Body Volume/Determinant During Interpolation")
    axes[0].set_xlabel("Interpolation parameter t")
    axes[0].set_ylabel("det(R(t))")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].semilogy(range(len(ik_errors)), ik_errors, marker="o", ms=4, lw=2.0, color="#59a14f")
    axes[1].set_title("6-DOF Arm Lie-Group Gauss-Newton IK Convergence")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("||Log(T(q)^{-1} T_target)|| (se(3) norm)")
    axes[1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    fig_path = results_dir / "exp02_lie_poe_ik.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "exp02_lie_poe_ik",
        "linear_min_det_R": round(min(lin_det), 4),
        "linear_max_orth_err": round(max(lin_orth_err), 4),
        "se3_screw_max_det_err": float(max(abs(d - 1.0) for d in lie_det)),
        "se3_screw_max_orth_err": float(max(lie_orth_err)),
        "ik_iterations": len(ik_errors),
        "ik_initial_err": round(ik_errors[0], 4),
        "ik_final_err": final_twist_err,
        "figure": fig_path.name,
    }
    (results_dir / "exp02_lie_poe_ik.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1] / "results"), indent=2))
