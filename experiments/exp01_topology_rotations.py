"""Experiment 01: Topology of SO(3) — Discontinuity Loop & Pure-NumPy MLP Regression Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geomlab.lie_groups import geodesic_angle_so3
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


def _train_mlp_rep(
    X_train: np.ndarray,
    R_train: np.ndarray,
    X_test: np.ndarray,
    R_test: np.ndarray,
    mode: str,
    hidden: int = 64,
    steps: int = 700,
    lr: float = 1e-2,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Train a 2-layer tanh MLP to reconstruct SO(3) from its 9 flattened entries via a bottleneck."""
    rng = np.random.default_rng(seed)
    out_dim = {"euler": 3, "quat": 4, "rot6d": 6}[mode]
    if mode == "euler":
        Y_train = so3_to_euler_zyx(R_train)
    elif mode == "quat":
        Y_train = so3_to_quat(R_train, canonical=True)
    else:
        Y_train = so3_to_rot6d(R_train)

    W1 = rng.normal(scale=np.sqrt(2.0 / 9), size=(9, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(scale=np.sqrt(2.0 / hidden), size=(hidden, hidden))
    b2 = np.zeros(hidden)
    W3 = rng.normal(scale=np.sqrt(2.0 / hidden), size=(hidden, out_dim))
    b3 = np.zeros(out_dim)

    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n = X_train.shape[0]
    bs = 128

    for step in range(1, steps + 1):
        idx = rng.integers(0, n, size=bs)
        xb = X_train[idx]
        yb = Y_train[idx]
        Rb = R_train[idx]

        h1 = np.tanh(xb @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        pred = h2 @ W3 + b3

        if mode == "rot6d":
            # Train directly on SO(3) matrix Frobenius loss backpropagated through Gram-Schmidt
            R_hat = rot6d_to_so3(pred)
            dL_dR = (2.0 / bs) * (R_hat - Rb)
            dout = rot6d_pullback_grad(pred, dL_dR)
        else:
            # Standard Euclidean regression in representation space (Euler / canonical quaternion)
            dout = (2.0 / bs) * (pred - yb)

        dW3 = h2.T @ dout
        db3 = dout.sum(axis=0)
        dh2 = (dout @ W3.T) * (1.0 - h2**2)
        dW2 = h1.T @ dh2
        db2 = dh2.sum(axis=0)
        dh1 = (dh2 @ W2.T) * (1.0 - h1**2)
        dW1 = xb.T @ dh1
        db1 = dh1.sum(axis=0)

        for i, (p, g) in enumerate(zip(params, [dW1, db1, dW2, db2, dW3, db3])):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * (g * g)
            mh = m[i] / (1.0 - 0.9**step)
            vh = v[i] / (1.0 - 0.999**step)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

    # Test evaluation
    h1_t = np.tanh(X_test @ W1 + b1)
    h2_t = np.tanh(h1_t @ W2 + b2)
    pred_t = h2_t @ W3 + b3
    if mode == "euler":
        R_pred = euler_zyx_to_so3(pred_t)
    elif mode == "quat":
        R_pred = quat_to_so3(pred_t)
    else:
        R_pred = rot6d_to_so3(pred_t)

    err_deg = np.degrees(geodesic_angle_so3(R_pred, R_test))
    return {
        "mean_deg": float(np.mean(err_deg)),
        "median_deg": float(np.median(err_deg)),
        "p95_deg": float(np.percentile(err_deg, 95)),
        "max_deg": float(np.max(err_deg)),
        "err_deg": err_deg,
    }


def run(results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    loop = continuity_loop_analysis(360)

    rng = np.random.default_rng(123)
    R_train = random_so3(rng, 2000)
    R_test = random_so3(rng, 500)
    X_train = R_train.reshape(-1, 9)
    X_test = R_test.reshape(-1, 9)

    bench = {}
    for mode in ("euler", "quat", "rot6d"):
        bench[mode] = _train_mlp_rep(X_test=X_test, R_test=R_test, X_train=X_train, R_train=R_train, mode=mode, seed=42)

    # Plot 1: Discontinuity jump along smooth SO(3) loop + error CDF
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    t_mid = np.degrees(0.5 * (loop["t"][:-1] + loop["t"][1:]))
    axes[0].plot(t_mid, loop["euler_step_norm"], label="Euler ZYX (3D)", lw=1.8, color="#e15759")
    axes[0].plot(t_mid, loop["quat_step_norm"], label="Quaternion canonical (4D)", lw=1.8, color="#f28e2b")
    axes[0].plot(t_mid, loop["rot6d_step_norm"], label="6D Gram-Schmidt (6D)", lw=2.2, color="#4e79a7")
    axes[0].set_title("Step Jump Along Smooth Closed SO(3) Loop")
    axes[0].set_xlabel("Loop angle (degrees)")
    axes[0].set_ylabel("||rep(t+dt) - rep(t)||")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for mode, color, label in [
        ("euler", "#e15759", "Euler ZYX"),
        ("quat", "#f28e2b", "Quaternion (w>=0)"),
        ("rot6d", "#4e79a7", "6D Gram-Schmidt"),
    ]:
        errs = np.sort(bench[mode]["err_deg"])
        cdf = np.linspace(0, 1, len(errs))
        axes[1].plot(errs, cdf, label=f"{label} (med={bench[mode]['median_deg']:.1f}°, p95={bench[mode]['p95_deg']:.1f}°)", lw=2.0, color=color)
    axes[1].set_title("SO(3) Autoencoder Test Geodesic Error CDF")
    axes[1].set_xlabel("Geodesic rotation error (degrees)")
    axes[1].set_ylabel("Fraction of test rotations")
    axes[1].set_xlim(0, 180)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = results_dir / "exp01_topology_rotations.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "exp01_topology_rotations",
        "loop_max_step_jump": {
            "euler": float(np.max(loop["euler_step_norm"])),
            "quat": float(np.max(loop["quat_step_norm"])),
            "rot6d": float(np.max(loop["rot6d_step_norm"])),
        },
        "mlp_autoencoder_deg": {
            mode: {k: round(v, 3) for k, v in bench[mode].items() if k != "err_deg"}
            for mode in ("euler", "quat", "rot6d")
        },
        "figure": fig_path.name,
    }
    (results_dir / "exp01_topology_rotations.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1] / "results"), indent=2))
