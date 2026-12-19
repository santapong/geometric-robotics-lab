"""Experiment 04: Tensors — Twist/Wrench Duality, Clebsch-Gordan Equivariance & SO(3) Flow Matching."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geomlab.lie_groups import exp_se3, exp_so3, geodesic_angle_so3
from geomlab.tensors import SO3FlowMLP, check_cg_equivariance, verify_twist_wrench_power_invariance
from geomlab.topology import random_so3


def run(results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1) Twist/wrench power invariance over 50 random SE(3) frames
    max_power_err = 0.0
    for _ in range(50):
        T_ab = exp_se3(rng.normal(scale=0.8, size=6))
        twist_b = rng.normal(size=6)
        wrench_b = rng.normal(size=6)
        res = verify_twist_wrench_power_invariance(T_ab, twist_b, wrench_b)
        max_power_err = max(max_power_err, res["abs_error"])

    # 2) Clebsch-Gordan 1⊗1 = 0⊕1⊕2 equivariance across 50 random rotations
    R_rand = random_so3(rng, 50)
    max_cg = {"l0": 0.0, "l1": 0.0, "l2": 0.0}
    for R in R_rand:
        u, v = rng.normal(size=3), rng.normal(size=3)
        eq = check_cg_equivariance(R, u, v)
        max_cg["l0"] = max(max_cg["l0"], eq["err_l0"])
        max_cg["l1"] = max(max_cg["l1"], eq["err_l1"])
        max_cg["l2"] = max(max_cg["l2"], eq["err_l2"])

    # 3) Minimal SO(3) Riemannian Flow Matching toward a bimodal orientation target
    mode_a = exp_so3(np.array([0.0, 0.0, 1.0]) * 1.15)
    mode_b = exp_so3(np.array([1.0, 0.0, 0.0]) * -1.05)
    n_data = 1000
    R_targets = np.empty((n_data, 3, 3), dtype=np.float64)
    for i in range(n_data):
        base = mode_a if rng.random() < 0.5 else mode_b
        R_targets[i] = base @ exp_so3(rng.normal(scale=0.08, size=3))

    model = SO3FlowMLP(hidden=64, seed=42)
    losses = model.train_rfm(R_targets, steps=500, batch_size=128, lr=1e-2, seed=7)
    R_samples, traj = model.sample(n_samples=200, n_steps=30, seed=99)

    # Check manifold preservation & mode coverage
    d_a = np.degrees(geodesic_angle_so3(R_samples, mode_a))
    d_b = np.degrees(geodesic_angle_so3(R_samples, mode_b))
    d_min = np.minimum(d_a, d_b)
    frac_mode_a = float(np.mean(d_a < d_b))
    orth_err = float(np.max(np.linalg.norm(np.swapaxes(R_samples, -1, -2) @ R_samples - np.eye(3), axis=(-2, -1))))
    det_err = float(np.max(np.abs(np.linalg.det(R_samples) - 1.0)))

    # Project body x-axis R @ e1 onto S^2 sphere view (xy plane) for easy plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(losses, lw=1.6, color="#4e79a7")
    axes[0].set_title("SO(3) Riemannian Flow Matching Training Loss")
    axes[0].set_xlabel("Optimization step")
    axes[0].set_ylabel("||v_theta(R_t, t) - Log(R_0^T R_1)||^2")
    axes[0].grid(alpha=0.3)

    # Visualize x-axis endpoints on unit disk projection (x vs z)
    t_ax = R_targets[:, :, 0]
    s_ax = R_samples[:, :, 0]
    s0_ax = traj[0, :, :, 0]
    axes[1].scatter(s0_ax[:, 0], s0_ax[:, 2], s=14, alpha=0.35, color="#bab0ac", label="Prior samples (t=0)")
    axes[1].scatter(t_ax[:, 0], t_ax[:, 2], s=16, alpha=0.35, color="#59a14f", label="Target bimodal modes")
    axes[1].scatter(s_ax[:, 0], s_ax[:, 2], s=18, alpha=0.8, color="#e15759", label="Generated via Lie Euler (t=1)")
    axes[1].set_title("Generated Body x-Axis Projections (SO(3) RFM)")
    axes[1].set_xlabel("x component")
    axes[1].set_ylabel("z component")
    axes[1].set_aspect("equal")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = results_dir / "exp04_tensors_equivariance_rfm.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "exp04_tensors_equivariance_rfm",
        "max_power_invariance_err": max_power_err,
        "cg_equivariance_max_err": max_cg,
        "rfm_initial_loss": round(losses[0], 4),
        "rfm_final_loss": round(float(np.mean(losses[-20:])), 4),
        "rfm_median_dist_to_nearest_mode_deg": round(float(np.median(d_min)), 2),
        "rfm_frac_mode_a": round(frac_mode_a, 3),
        "rfm_max_orth_err": orth_err,
        "rfm_max_det_err": det_err,
        "figure": fig_path.name,
    }
    (results_dir / "exp04_tensors_equivariance_rfm.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1] / "results"), indent=2))
