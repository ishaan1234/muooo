"""Interaction of orthogonalizing the attention and the MLP matrices (405M runs, same windows).
usage: python analyze_interaction.py ADAMW_DIR ATTN_ONLY_DIR MLP_ONLY_DIR BOTH_DIR [--boot 1000]
Reports rho = Delta(run) / Delta(AdamW) for each run and the interaction rho_both - rho_attn - rho_mlp + 1, with a
95% bootstrap interval (members and non-members resampled jointly across the four runs, which share them)."""
import sys
import numpy as np
dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
boot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 1000
dirs = dirs[:4]
Z = [np.load(f"{d}/natural_big.npz") for d in dirs]
assert all((z["keys"] == Z[0]["keys"]).all() and (z["val_offs"] == Z[0]["val_offs"]).all() for z in Z)
n, k = len(Z[0]["member_nll"]), len(Z[0]["nonmember_nll"])


def est(i, j):
    g = [z["nonmember_nll"][j].mean() - z["member_nll"][i].mean() for z in Z]
    r = [x / g[0] for x in g[1:]]
    return r + [r[2] - r[0] - r[1] + 1]


pt = est(np.arange(n), np.arange(k)); rng = np.random.default_rng(0)
bs = np.array([est(rng.integers(0, n, n), rng.integers(0, k, k)) for _ in range(boot)])
for lab, v, col in zip(["attention only", "MLP only", "both", "interaction"], pt, bs.T):
    lo, hi = np.percentile(col, [2.5, 97.5]); print(f"{lab:15s} {v:.3f} [{lo:.3f}, {hi:.3f}]")
