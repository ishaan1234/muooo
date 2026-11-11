"""Exp 1: Parareal convergence (loss-level vs pointwise) per optimiser x coarse propagator."""
import sys, json, time
import numpy as np
from nqm import NQM, Optim, run_steps
from parareal import Coarse, parareal, serial_reference, oracle_jacobian

d = int(sys.argv[1]) if len(sys.argv) > 1 else 128
B = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
S, W = 16, 64
warm = 4 * W
prob = NQM(d=d, kappa=1e4, rotate=True, seed=0)
T = warm + S * W
noise = prob.noise_table(T + 10, B)

opts = {
    "sgd_lr1.0": Optim("sgd", 1.0),
    "sgd_lr1.8": Optim("sgd", 1.8),
    "mom0.9_lr0.1": Optim("mom", 0.1),
    "adam_lr0.01": Optim("adam", 0.01),
}
kinds = ["velocity", "picard", "scalar", "trunc4", "trunc16", "secant", "oracle"]
tols = [1e-1, 1e-2, 1e-3]
out = {}
for oname, opt in opts.items():
    z = opt.init_state(prob.theta0)[None]
    z = run_steps(prob, opt, z, np.array([0]), warm - 4 * W, noise)
    zprev = z[0].copy()
    z = run_steps(prob, opt, z, np.array([warm - 4 * W]), 4 * W, noise)
    z0 = z[0]
    delta = np.zeros_like(z0); delta[0] = (z0[0] - zprev[0]) / 4
    ref = serial_reference(prob, opt, z0, warm, S, W, noise)
    print(f"\n== {oname}: loss start {prob.loss(z0[0]):.4g} end {prob.loss(ref[-1,0]):.4g}")
    J = oracle_jacobian(prob, opt, W) if opt.kind != "adam" else None
    for kind in kinds:
        if kind == "oracle" and J is None:
            continue
        t = time.time()
        c = int(kind[5:]) if kind.startswith("trunc") else 8
        co = Coarse("trunc" if kind.startswith("trunc") else kind, prob, opt, W, c=c, alpha=0.5, oracle_J=J)
        h = parareal(prob, opt, z0, warm, S, W, noise, co, K=S, init_delta=delta, ref=ref)
        def firstk(arr, tol):
            arr = np.array(arr)
            idx = np.where(arr <= tol)[0]
            return int(idx[0]) if len(idx) else None
        row = {f"lossmax<{tol}": firstk(h["loss_err"], tol) for tol in tols}
        row.update({f"pointmax<{tol}": firstk(h["point_err"], tol) for tol in tols})
        row["loss_err_k"] = [float(x) for x in h["loss_err"]]
        row["point_err_k"] = [float(x) for x in h["point_err"]]
        row["loss_err_final_k"] = [float(x) for x in h["loss_err_final"]]
        out.setdefault(oname, {})[kind] = row
        print(f"  {kind:9s} K(loss<.1,.01,.001)={[row[f'lossmax<{t_}'] for t_ in tols]}  "
              f"K(point<...)={[row[f'pointmax<{t_}'] for t_ in tols]}  "
              f"lossErr k=1..4: {np.array(h['loss_err'][1:5]).round(4)}  ({time.time()-t:.1f}s)")
json.dump(out, open(f"results/exp1_d{d}_B{B:g}.json", "w"))
