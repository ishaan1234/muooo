"""Parareal over optimiser steps on the NQM.

Update (with G-differences, so only how G maps *changes* in start state matters):
    U_{j+1}^{k+1} = F(U_j^k) + [G(U_j^{k+1}) - G(U_j^k)]
All S fine solves F(U_j^k) run concurrently; the G sweep is sequential.
"""
import numpy as np
from nqm import run_steps


class Coarse:
    """Coarse-propagator difference G(a) - G(b) for a batch of one slice."""

    def __init__(self, kind, prob, opt, W, c=8, alpha=0.5, oracle_J=None):
        self.kind, self.prob, self.opt, self.W, self.c, self.alpha = kind, prob, opt, W, c, alpha
        self.J = oracle_J  # (nstate*d, nstate*d) exact Jacobian of W fine steps (linear optimisers)
        self.sec = None  # per-slice diagonal secant Jacobian, shape (S, nstate, d)

    def _G(self, z, t0):
        """Explicit (nonlinear) G for coarse / short variants, noise-free gradients."""
        z = z[None].copy()
        if self.kind == "coarse":  # c big steps of size lr*W/c
            lr0 = self.opt.lr
            self.opt.lr = lr0 * self.W / self.c
            try:
                for s in range(self.c):
                    t = np.array([t0 + s * self.W // self.c])
                    z = self.opt.step(z, z[:, 0] @ self.prob.H, t)
            finally:
                self.opt.lr = lr0
            return z[0]
        if self.kind == "trunc":  # c real (noise-free) steps, no extrapolation: J_G = J_F(c steps)
            for s in range(self.c):
                z = self.opt.step(z, z[:, 0] @ self.prob.H, np.array([t0 + s]))
            return z[0]
        if self.kind == "short":  # c real steps then extrapolate mean velocity of 2nd half
            half = None
            for s in range(self.c):
                t = np.array([t0 + s])
                z = self.opt.step(z, z[:, 0] @ self.prob.H, t)
                if s == self.c // 2 - 1:
                    half = z[0, 0].copy()
            vel = (z[0, 0] - half) / (self.c - self.c // 2)
            out = z[0].copy()
            out[0] = out[0] + (self.W - self.c) * vel
            return out
        raise ValueError(self.kind)

    def diff(self, a, b, j, t0):
        """G(a) - G(b) for slice j starting at global step t0. a,b: (nstate, d)."""
        k = self.kind
        if k == "velocity":
            return a - b
        if k == "picard":
            return np.zeros_like(a)
        if k == "scalar":
            return self.alpha * (a - b)
        if k == "oracle":
            return (self.J @ (a - b).ravel()).reshape(a.shape)
        if k == "secant":
            if self.sec is None:
                return a - b  # first iteration: velocity
            return self.sec[j] * (a - b)
        if k in ("coarse", "short", "trunc"):
            return self._G(a, t0) - self._G(b, t0)
        raise ValueError(k)

    def update_secant(self, U_new, U_old, F_new, F_old):
        """Diagonal secant fit of dF/dU from two consecutive iterates (per slice, per coord)."""
        dU = U_new - U_old
        dF = F_new - F_old
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(dU) > 1e-14, dF / dU, 0.0)
        s = np.clip(s, 0.0, 1.0)
        if self.sec is not None:  # keep old estimate where this step is uninformative
            s = np.where(np.abs(dU) > 1e-14, s, self.sec)
        self.sec = s


def serial_reference(prob, opt, z0, t_start, S, W, noise):
    """Exact serial trajectory at slice boundaries. Returns (S+1, nstate, d)."""
    U = np.empty((S + 1,) + z0.shape)
    U[0] = z0
    z = z0[None]
    for j in range(S):
        z = run_steps(prob, opt, z, np.array([t_start + j * W]), W, noise)
        U[j + 1] = z[0]
    return U


def parareal(prob, opt, z0, t_start, S, W, noise, coarse, K, init_delta, ref=None):
    """Run K Parareal iterations. Returns dict with per-iteration diagnostics.

    init_delta: (nstate, d) per-slice change used for the initial guess U_j^0 = z0 + j*init_delta.
    """
    U = np.empty((S + 1,) + z0.shape)
    U[0] = z0
    for j in range(S):
        U[j + 1] = U[j] + init_delta
    t0s = t_start + W * np.arange(S)
    hist = {"loss_err": [], "point_err": [], "loss_err_final": [], "point_err_final": [],
            "loss_final": [], "U": []}
    F_prev, U_prev = None, None

    def record(U):
        if ref is None:
            return
        th, thr = U[1:, 0], ref[1:, 0]
        L, Lr = prob.loss(th), prob.loss(thr)
        le = np.abs(L - Lr) / Lr
        pe = np.linalg.norm(th - thr, axis=1) / np.linalg.norm(thr, axis=1)
        hist["loss_err"].append(le.max()); hist["point_err"].append(pe.max())
        hist["loss_err_final"].append(le[-1]); hist["point_err_final"].append(pe[-1])
        hist["loss_final"].append(L[-1])

    record(U)
    for k in range(K):
        Fk = run_steps(prob, opt, U[:-1], t0s, W, noise)  # all slices in parallel
        if coarse.kind == "secant" and F_prev is not None:
            coarse.update_secant(U[:-1], U_prev, Fk, F_prev)
        Un = np.empty_like(U)
        Un[0] = z0
        for j in range(S):  # sequential coarse sweep
            Un[j + 1] = Fk[j] + coarse.diff(Un[j], U[j], j, t0s[j])
        F_prev, U_prev = Fk, U[:-1].copy()
        U = Un
        record(U)
    hist["U"] = U
    return hist


def oracle_jacobian(prob, opt, W):
    """Exact Jacobian of W noise-free steps for linear optimisers (sgd / heavy-ball)."""
    d, H, lr = prob.d, prob.H, opt.lr
    I = np.eye(d)
    if opt.kind == "sgd":
        A = I - lr * H
    elif opt.kind == "mom":  # state [theta, m]: m' = b m + H th ; th' = th - lr m'
        b = opt.b1
        A = np.block([[I - lr * H, -lr * b * I], [H, b * I]])
    else:
        raise ValueError("oracle only for linear optimisers")
    return np.linalg.matrix_power(A, W)
