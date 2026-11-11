"""Noisy quadratic model (NQM) sandbox for parallel-in-time (Parareal) training.

Loss  L(theta) = 0.5 * theta^T H theta,   H = Q diag(h) Q^T
Stoch. gradient g = H theta + Q (sqrt(h / B) * xi_t),  xi_t ~ N(0, I) fixed per global step t
(the standard NQM of Zhang et al. 2019: gradient-noise covariance = H / B).

Everything is vectorised over a leading "slice" axis so all S fine solves run at once.
State z has shape (S, nstate, d): sgd -> [theta], mom -> [theta, m], adam -> [theta, m, v].
"""
import numpy as np


class NQM:
    def __init__(self, d=256, kappa=1e4, rotate=True, seed=0):
        rng = np.random.default_rng(seed)
        self.d = d
        self.h = np.logspace(0, -np.log10(kappa), d)  # h_max = 1
        if rotate:
            Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        else:
            Q = np.eye(d)
        self.Q = Q
        self.H = (Q * self.h) @ Q.T
        self.theta0 = Q @ rng.standard_normal(d)  # unit variance per eigen-mode

    def loss(self, theta):
        return 0.5 * np.einsum("...i,ij,...j->...", theta, self.H, theta)

    def noise_table(self, T, B, seed=1):
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal((T, self.d)) * np.sqrt(self.h / B)
        return xi @ self.Q.T  # (T, d) additive gradient noise per global step


class Optim:
    """Deterministic optimiser step; noise supplied by the caller."""

    def __init__(self, kind, lr, beta1=0.9, beta2=0.999, eps=1e-8, lr_sched=None):
        self.kind, self.lr, self.b1, self.b2, self.eps = kind, lr, beta1, beta2, eps
        self.nstate = {"sgd": 1, "mom": 2, "adam": 3}[kind]
        self.lr_sched = lr_sched  # function t -> multiplier, or None

    def init_state(self, theta):
        z = np.zeros((self.nstate,) + theta.shape)
        z[0] = theta
        return z

    def step(self, z, grad, t):
        """z: (S, nstate, d); grad: (S, d); t: (S,) global step indices (0-based)."""
        lr = self.lr if self.lr_sched is None else self.lr * self.lr_sched(t)[:, None]
        th = z[:, 0]
        if self.kind == "sgd":
            z[:, 0] = th - lr * grad
        elif self.kind == "mom":
            m = self.b1 * z[:, 1] + grad
            z[:, 1] = m
            z[:, 0] = th - lr * m
        else:
            m = self.b1 * z[:, 1] + (1 - self.b1) * grad
            v = self.b2 * z[:, 2] + (1 - self.b2) * grad**2
            z[:, 1], z[:, 2] = m, v
            tt = (t + 1).astype(float)[:, None]
            mh = m / (1 - self.b1**tt)
            vh = v / (1 - self.b2**tt)
            z[:, 0] = th - lr * mh / (np.sqrt(vh) + self.eps)
        return z


def run_steps(prob, opt, z, t0, nsteps, noise, noise_scale=1.0):
    """Run nsteps optimiser steps on every slice. z: (S,nstate,d); t0: (S,) start step per slice.
    Returns new state and the theta trajectory endpoints only."""
    z = z.copy()
    for s in range(nsteps):
        t = t0 + s
        g = z[:, 0] @ prob.H + noise_scale * noise[t]
        z = opt.step(z, g, t)
    return z
