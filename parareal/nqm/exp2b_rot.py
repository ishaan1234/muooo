"""Exp 2b: Parareal with diagonal-secant G in a RANDOM ROTATED basis (realistic: optimiser
does not know the Hessian eigenbasis). Same NQM/target as exp2."""
import numpy as np, sys
import exp2_wall as E
from closed_form import steps_to
h, th0, d, target = E.h, E.th0, E.d, E.target
R, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((d, d)))
B0 = 10.0
T1, lr1 = E.best_sgd(B0)
print("serial SGD steps at B0:", T1, "lr", lr1, flush=True)

def run(P, kind, Kmax=None, seed=1):
    S = P; W = int(np.ceil(T1 / P)); Kmax = Kmax or S
    noise = np.random.default_rng(seed).standard_normal((S * W, d)) * np.sqrt(h / B0)
    a = 1 - lr1 * h
    U = np.tile(th0, (S + 1, 1)); t0s = W * np.arange(S); sec = None; Fp = Up = None
    for k in range(1, Kmax + 1):
        F = U[:-1].copy()
        for s in range(W):
            F = a * F - lr1 * noise[t0s + s]
        if Fp is not None:
            dU = (U[:-1] - Up) @ R; dF = (F - Fp) @ R  # rotated coordinates
            with np.errstate(divide="ignore", invalid="ignore"):
                ss = np.where(np.abs(dU) > 1e-14, dF / dU, 0.0)
            ss = np.clip(ss, 0, 1); sec = ss if sec is None else np.where(np.abs(dU) > 1e-14, ss, sec)
        Un = np.empty_like(U); Un[0] = th0
        for j in range(S):
            dl = Un[j] - U[j]
            if kind == "secant_rot":
                g = dl if sec is None else ((dl @ R) * sec[j]) @ R.T
            elif kind == "velocity":
                g = dl
            Un[j + 1] = F[j] + g
        Fp, Up, U = F, U[:-1].copy(), Un
        L = 0.5 * np.sum(h * U[1:] ** 2, axis=1)
        if L.min() <= target:
            return k * W, k
    return np.inf, None

for P in [16, 64, 256]:
    for kind in ["secant_rot", "velocity"]:
        r, k = run(P, kind)
        print(f"P={P:4d} W={int(np.ceil(T1/P))} {kind:10s} rounds={r} K={k}", flush=True)
