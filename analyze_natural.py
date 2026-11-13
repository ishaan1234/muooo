"""Compare two runs' membership signal on ordinary training text (outputs of eval_natural.py).
usage: python analyze_natural.py A.npz B.npz
gap = mean NLL(non-members) - mean NLL(members); bootstrap is paired (same windows for both runs).
Non-members are val.bin windows and, when present, train.bin windows that neither run trained on."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ka = {tuple(k): i for i, k in enumerate(a["keys"])}; kb = {tuple(k): i for i, k in enumerate(b["keys"])}
common = sorted(set(ka) & set(kb))
ia = np.array([ka[k] for k in common]); ib = np.array([kb[k] for k in common])
ma, mb = a["member_nll"][ia], b["member_nll"][ib]
st = np.array([k[0] for k in common])
print(f"A={sys.argv[1]}  B={sys.argv[2]}  common member windows: {len(common)}")
sets = []
n = min(len(a["nonmember_nll"]), len(b["nonmember_nll"]))
assert (a["val_offs"][:n] == b["val_offs"][:n]).all()
sets.append(("val.bin", a["nonmember_nll"][:n], b["nonmember_nll"][:n]))
if "unseen_nll" in a.files and "unseen_nll" in b.files and len(a["unseen_nll"]) and len(a["unseen_nll"]) == len(b["unseen_nll"]) \
        and (a["unseen_offs"] == b["unseen_offs"]).all():
    sets.append(("unseen train", a["unseen_nll"], b["unseen_nll"]))


def stats(sel, na, nb):
    rng = np.random.default_rng(0); m = np.flatnonzero(sel); out = []; n = len(na)
    for _ in range(2000):
        i = rng.choice(m, len(m)); j = rng.choice(n, n)
        ga, gb = na[j].mean() - ma[i].mean(), nb[j].mean() - mb[i].mean()
        out.append((gb - ga, gb / ga if ga > 0 else np.nan))
    out = np.array(out); lo, hi = np.percentile(out[:, 0], [2.5, 97.5]); rlo, rhi = np.nanpercentile(out[:, 1], [2.5, 97.5])
    ga, gb = na.mean() - ma[m].mean(), nb.mean() - mb[m].mean()
    auc = [roc_auc_score(np.r_[np.ones(len(m)), np.zeros(n)], -np.r_[x[m], y]) for x, y in ((ma, na), (mb, nb))]
    return (f"n={len(m):6d} | gap A {ga:+.4f}  B {gb:+.4f}  B-A {gb - ga:+.4f} [{lo:+.4f},{hi:+.4f}]  "
            f"ratio {gb / ga:.2f} [{rlo:.2f},{rhi:.2f}] | AUC A {auc[0]:.4f} B {auc[1]:.4f}")


q = np.quantile(st, [0.5, 0.8])
for name, na, nb in sets:
    print(f"-- non-members: {name} ({len(na)} windows; mean NLL A {na.mean():.4f}, B {nb.mean():.4f})")
    print("all steps      ", stats(np.ones(len(st), bool), na, nb))
    print("first half     ", stats(st < q[0], na, nb)); print("50-80% of run  ", stats((st >= q[0]) & (st < q[1]), na, nb))
    print("last 20%       ", stats(st >= q[1], na, nb))
