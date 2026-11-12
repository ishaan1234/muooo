"""Compare two runs' membership signal on ordinary training text (outputs of eval_natural.py).
usage: python analyze_natural.py A.npz B.npz
gap = mean NLL(non-members) - mean NLL(members); bootstrap is paired (same windows for both runs)."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ka = {tuple(k): i for i, k in enumerate(a["keys"])}; kb = {tuple(k): i for i, k in enumerate(b["keys"])}
common = sorted(set(ka) & set(kb))
ia = np.array([ka[k] for k in common]); ib = np.array([kb[k] for k in common])
ma, mb = a["member_nll"][ia], b["member_nll"][ib]
n = min(len(a["nonmember_nll"]), len(b["nonmember_nll"]))
assert (a["val_offs"][:n] == b["val_offs"][:n]).all()
na, nb = a["nonmember_nll"][:n], b["nonmember_nll"][:n]
st = np.array([k[0] for k in common])
def stats(sel):
    rng = np.random.default_rng(0); m = np.flatnonzero(sel); out = []
    for _ in range(2000):
        i = rng.choice(m, len(m)); j = rng.choice(n, n)
        ga, gb = na[j].mean() - ma[i].mean(), nb[j].mean() - mb[i].mean()
        out.append((ga, gb, gb - ga))
    out = np.array(out); lo, hi = np.percentile(out[:, 2], [2.5, 97.5])
    ga, gb = na.mean() - ma[m].mean(), nb.mean() - mb[m].mean()
    auc = [roc_auc_score(np.r_[np.ones(len(m)), np.zeros(n)], -np.r_[x[m], y]) for x, y in ((ma, na), (mb, nb))]
    return f"n={len(m):5d} | gap A {ga:+.4f}  B {gb:+.4f}  B-A {gb - ga:+.4f} [{lo:+.4f},{hi:+.4f}] | AUC A {auc[0]:.4f} B {auc[1]:.4f}"
print(f"A={sys.argv[1]}  B={sys.argv[2]}  common member windows: {len(common)}, non-members: {n}")
print("all steps      ", stats(np.ones(len(st), bool)))
q = np.quantile(st, [0.5, 0.8])
print("first half     ", stats(st < q[0])); print("50-80% of run  ", stats((st >= q[0]) & (st < q[1]))); print("last 20%       ", stats(st >= q[1]))
