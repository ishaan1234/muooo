"""Exp 2: serial rounds to target loss vs parallel-compute multiplier P on the NQM.

Methods
  sgd-batch : SGD at batch B0*P, lr tuned (exact expected-loss dynamics)
  mom-batch : heavy-ball at batch B0*P, lr & beta tuned (exact expected-loss dynamics)
  CG floor  : conjugate gradient on the noise-free problem = optimal over the Krylov space,
              a lower bound on rounds for ANY method whose iterates lie in theta0 + K_R(H, g0)
              (Parareal with sgd/mom fine solvers and linear G is such a method).
  parareal  : S=P slices of SGD at batch B0 (tuned lr); rounds = k*(W + S*c_G), best over G,
              counted at the first k where ANY slice-boundary iterate reaches the target.
Diagonal eigenbasis (best case for diagonal-secant G).
"""
import json, sys
import numpy as np
from closed_form import steps_to

d, kappa = 400, 1e3
h = np.logspace(0, -np.log10(kappa), d)
rng = np.random.default_rng(0)
th0 = rng.standard_normal(d)
L0 = 0.5 * np.sum(h * th0**2)
B0 = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
target = 2e-3 * L0
TMAX = 200000


def cg_rounds():
    x = th0.copy(); r = -h * x; p = r.copy()
    for k in range(1, 5000):
        Ap = h * p; al = (r @ r) / (p @ Ap)
        x = x + al * p; rn = r - al * Ap
        if 0.5 * np.sum(h * x * x) <= target:
            return k
        p = rn + (rn @ rn) / (r @ r) * p; r = rn
    return np.inf


def best_sgd(B):
    lrs = np.geomspace(1e-3, 1.95, 60)
    s = [steps_to(h, th0, B, lr, 0.0, target) for lr in lrs]
    i = int(np.argmin(s)); return s[i], lrs[i]


def best_mom(B):
    best = (np.inf, None, None)
    for beta in [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]:
        for lr in np.geomspace(1e-4, 4.0, 50) * (1 - beta):
            s = steps_to(h, th0, B, lr, beta, target)
            if s < best[0]:
                best = (s, lr, beta)
    return best


# ---------- Parareal (sampled), SGD fine solver, diagonal basis ----------
def parareal_rounds(lr, B, S, W, kind, c=0, Kmax=None, seed=1):
    rngn = np.random.default_rng(seed)
    T = S * W
    noise = rngn.standard_normal((T, d)) * np.sqrt(h / B)
    a = 1 - lr * h
    Kmax = Kmax or S
    U = np.tile(th0, (S + 1, 1))  # initial guess: all slices at theta0 (no velocity: avoids blow-up)
    t0s = W * np.arange(S)
    sec = None; Fp = Up = None
    best = np.inf
    for k in range(1, Kmax + 1):
        F = U[:-1].copy()
        for s in range(W):
            F = a * F - lr * noise[t0s + s]
        if kind == "secant" and Fp is not None:
            dU = U[:-1] - Up
            with np.errstate(divide="ignore", invalid="ignore"):
                ss = np.where(np.abs(dU) > 1e-14, (F - Fp) / dU, 0.0)
            ss = np.clip(ss, 0, 1)
            sec = ss if sec is None else np.where(np.abs(dU) > 1e-14, ss, sec)
        Un = np.empty_like(U); Un[0] = th0
        for j in range(S):
            dlt = Un[j] - U[j]
            if kind == "picard":
                g = 0 * dlt
            elif kind == "trunc":
                g = a**c * dlt
            elif kind == "secant":
                g = dlt if sec is None else sec[j] * dlt
            Un[j + 1] = F[j] + g
        Fp, Up, U = F, U[:-1].copy(), Un
        losses = 0.5 * np.sum(h * U[1:] ** 2, axis=1)
        if losses.min() <= target:
            return k * (W + S * c), k
    return np.inf, None


if __name__ == "__main__":
    out = {"target": target, "L0": L0, "B0": B0}
    out["cg"] = cg_rounds(); print("CG floor rounds:", out["cg"], flush=True)
    Ps = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096]
    out["sgd"], out["mom"] = {}, {}
    from multiprocessing import Pool
    with Pool(4) as pool:
        sg = pool.map(best_sgd, [B0 * P for P in Ps]); mm = pool.map(best_mom, [B0 * P for P in Ps])
    for P, (s, lr), m in zip(Ps, sg, mm):
        out["sgd"][P] = s; out["mom"][P] = m[0]
        print(f"P={P:4d} B={B0*P:7.0f}  sgd steps={s} (lr {lr:.2f})   mom steps={m[0]} (lr {m[1]}, beta {m[2]})", flush=True)
    T1, lr1 = best_sgd(B0)
    out["parareal"] = {}
    for P in [4, 8, 16, 32, 64]:
        res = {}
        W = int(np.ceil(T1 / P))
        for kind, c in [("picard", 0), ("secant", 0), ("trunc", max(1, W // 16)), ("trunc", max(1, W // 4))]:
            r, k = parareal_rounds(lr1, B0, P, W, kind, c)
            res[f"{kind}{c if kind=='trunc' else ''}"] = (r, k)
        bestr = min(v[0] for v in res.values())
        out["parareal"][P] = {"best": bestr, "all": res, "W": W}
        print(f"Parareal P={P:3d} W={W}: best rounds={bestr}  {res}", flush=True)
    json.dump(out, open(f"results/exp2_B{B0:g}.json", "w"), default=str, indent=1)
