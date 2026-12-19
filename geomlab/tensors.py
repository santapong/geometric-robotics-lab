"""Pillar 4: Tensors (Duality, Clebsch-Gordan Irreps 1⊗1 = 0⊕1⊕2, and SO(3) Flow Matching)."""

from __future__ import annotations

import numpy as np

from .lie_groups import coadjoint_se3, adjoint_se3, exp_so3, log_so3


# ---------------------------------------------------------------------------
# A. Contravariant / Covariant Duality (Twist vs. Wrench Power Invariance)
# ---------------------------------------------------------------------------

def verify_twist_wrench_power_invariance(
    T_ab: np.ndarray, twist_b: np.ndarray, wrench_b: np.ndarray
) -> dict[str, float]:
    """Transform contravariant twist and covariant wrench across SE(3) frame T_ab."""
    twist_a = adjoint_se3(T_ab) @ twist_b
    wrench_a = coadjoint_se3(T_ab) @ wrench_b
    power_b = float(wrench_b @ twist_b)
    power_a = float(wrench_a @ twist_a)
    return {
        "power_frame_b": power_b,
        "power_frame_a": power_a,
        "abs_error": abs(power_a - power_b),
    }


# ---------------------------------------------------------------------------
# B. Representation Theory: Clebsch-Gordan Decomposition 1 ⊗ 1 = 0 ⊕ 1 ⊕ 2
# ---------------------------------------------------------------------------

def cg_decompose_1x1(u: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    """Decompose the rank-2 outer product (u ⊗ v) in R^{3x3} into SO(3) irreps:
      - l = 0 (scalar, 1D):    u · v                  (invariant)
      - l = 1 (vector, 3D):    u × v                  (transforms as R w)
      - l = 2 (traceless sym, 3x3 with 5 DoF): 0.5(u v^T + v u^T) - (u·v/3) I (transforms as R Q R^T)
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    dot = float(np.dot(u, v))
    l0 = np.array([dot], dtype=np.float64)
    l1 = np.cross(u, v)
    l2 = 0.5 * (np.outer(u, v) + np.outer(v, u)) - (dot / 3.0) * np.eye(3)
    return {"l0": l0, "l1": l1, "l2": l2}


def check_cg_equivariance(R: np.ndarray, u: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Verify exact SO(3) equivariance of all three irreducible components."""
    base = cg_decompose_1x1(u, v)
    rot = cg_decompose_1x1(R @ u, R @ v)

    err_l0 = float(np.linalg.norm(rot["l0"] - base["l0"]))
    err_l1 = float(np.linalg.norm(rot["l1"] - R @ base["l1"]))
    err_l2 = float(np.linalg.norm(rot["l2"] - R @ base["l2"] @ R.T, ord="fro"))
    return {"err_l0": err_l0, "err_l1": err_l1, "err_l2": err_l2}


# ---------------------------------------------------------------------------
# C. Minimal Pure-NumPy SO(3) Geodesic Flow Matching (Bimodal Target)
# ---------------------------------------------------------------------------

def _sin_time_embed(t: np.ndarray) -> np.ndarray:
    """Compact sinusoidal time embedding (..., 4)."""
    t = t[..., None]
    return np.concatenate((np.sin(np.pi * t), np.cos(np.pi * t), np.sin(2.0 * np.pi * t), np.cos(2.0 * np.pi * t)), axis=-1)


class SO3FlowMLP:
    """Tiny 2-layer tanh MLP predicting body-frame angular velocity omega(R, t) in so(3).

    Input: [first_two_cols_of_R (6D continuous!), sin/cos time embed (4D)] -> 10D
    Output: tangent velocity omega in R^3 ~= so(3).
    """

    def __init__(self, hidden: int = 64, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=np.sqrt(2.0 / 10), size=(10, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(scale=np.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(scale=0.05, size=(hidden, 3))
        self.b3 = np.zeros(3)

    def _features(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        d6 = np.concatenate((R[:, :, 0], R[:, :, 1]), axis=-1)
        return np.concatenate((d6, _sin_time_embed(t)), axis=-1)

    def forward(self, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, tuple]:
        x = self._features(R, t)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        out = h2 @ self.W3 + self.b3
        return out, (x, h1, h2)

    def predict(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        out, _ = self.forward(R, t)
        return out

    def train_rfm(
        self,
        R_targets: np.ndarray,
        steps: int = 600,
        batch_size: int = 128,
        lr: float = 1e-2,
        seed: int = 7,
    ) -> list[float]:
        """Train via Riemannian Flow Matching on SO(3) (Chen & Lipman, arXiv:2302.03660).

        Conditional geodesic path: R_t = R_0 Exp(t Log(R_0^T R_1))
        Constant body-frame target vector field: u_t = Log(R_0^T R_1) in so(3).
        """
        rng = np.random.default_rng(seed)
        n_data = R_targets.shape[0]
        losses: list[float] = []

        # Adam state
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, steps + 1):
            idx = rng.integers(0, n_data, size=batch_size)
            R1 = R_targets[idx]
            # Prior: small Gaussian tangent perturbations around identity (fast & clean bimodal demo)
            w0 = rng.normal(scale=0.35, size=(batch_size, 3))
            R0 = exp_so3(w0)
            t = rng.uniform(0.0, 1.0, size=(batch_size,))

            # Target tangent velocity u_t = Log(R0^T R1)
            R_rel = np.swapaxes(R0, -1, -2) @ R1
            u_t = log_so3(R_rel)
            R_t = R0 @ exp_so3(t[:, None] * u_t)

            pred, (x, h1, h2) = self.forward(R_t, t)
            diff = pred - u_t
            loss = float(np.mean(np.sum(diff**2, axis=-1)))
            losses.append(loss)

            # Analytical backprop
            dout = (2.0 / batch_size) * diff
            dW3 = h2.T @ dout
            db3 = dout.sum(axis=0)
            dh2 = (dout @ self.W3.T) * (1.0 - h2**2)
            dW2 = h1.T @ dh2
            db2 = dh2.sum(axis=0)
            dh1 = (dh2 @ self.W2.T) * (1.0 - h1**2)
            dW1 = x.T @ dh1
            db1 = dh1.sum(axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * g
                v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                mh = m[i] / (1.0 - beta1**step)
                vh = v[i] / (1.0 - beta2**step)
                p -= lr * mh / (np.sqrt(vh) + eps)

        return losses

    def sample(self, n_samples: int = 200, n_steps: int = 30, seed: int = 99) -> tuple[np.ndarray, np.ndarray]:
        """Integrate predicted tangent field on SO(3) via Lie Euler: R_{k+1} = R_k Exp(dt * w)."""
        rng = np.random.default_rng(seed)
        R = exp_so3(rng.normal(scale=0.35, size=(n_samples, 3)))
        dt = 1.0 / n_steps
        traj = [R.copy()]
        for k in range(n_steps):
            t = np.full((n_samples,), (k + 0.5) * dt)
            omega = self.predict(R, t)
            R = R @ exp_so3(dt * omega)
            traj.append(R.copy())
        return R, np.stack(traj, axis=0)
