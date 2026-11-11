"""Paired bootstrap comparison of two models' per-canary memorisation scores (natural canaries).

For each insertion frequency f > 0:
  AUC_X      : membership AUC (score = -suffix NLL), members(f) vs never-inserted controls
  gap_X      : mean NLL(controls) - mean NLL(members(f))  ("how much lower loss on seen text")
  dAUC       : AUC_B - AUC_A                (paired bootstrap 95% CI)
  gap ratio  : gap_B / gap_A                (paired bootstrap 95% CI)
Resampling draws the SAME canary indices for both models, so the test is paired.
usage: python analyze_pair.py A.npz B.npz [--names A B] [--score suffix_nll|mink|zratio]
"""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--names", nargs=2, default=["A", "B"])
ap.add_argument("--score", default="suffix_nll")
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--pool", action="append", default=[], help="extra pooled group, e.g. 32,64,128 (repeatable)")
args = ap.parse_args()
A, B = np.load(args.a), np.load(args.b)
assert (A["freq"] == B["freq"]).all(), "canary sets differ"
fr = A["freq"]
sa, sb = A[args.score], B[args.score]
ctrl = np.flatnonzero(fr == 0)
rng = np.random.default_rng(0)


def stats(mem, ctl):
    lab = np.r_[np.ones(len(mem)), np.zeros(len(ctl))]
    auc_a = roc_auc_score(lab, -np.r_[sa[mem], sa[ctl]])
    auc_b = roc_auc_score(lab, -np.r_[sb[mem], sb[ctl]])
    gap_a = sa[ctl].mean() - sa[mem].mean()
    gap_b = sb[ctl].mean() - sb[mem].mean()
    return auc_a, auc_b, gap_a, gap_b


na, nb = args.names
print(f"score={args.score}   {na} vs {nb}   (controls n={len(ctrl)})")
print(f"{'f':>4} | {'AUC '+na:>10} {'AUC '+nb:>10} {'dAUC':>7} [95% CI]        | {'gap '+na:>9} {'gap '+nb:>9} {'ratio':>6} [95% CI]")
groups = [[f] for f in sorted(set(fr.tolist())) if f > 0] + [[4, 8, 16]] + [[int(x) for x in s.split(",")] for s in args.pool]
for g in groups:
    mem = np.flatnonzero(np.isin(fr, g))
    aa, ab, ga, gb = stats(mem, ctrl)
    bd, br = [], []
    for _ in range(args.n_boot):
        m = rng.choice(mem, len(mem)); c = rng.choice(ctrl, len(ctrl))
        x = stats(m, c); bd.append(x[1] - x[0]); br.append(x[3] / x[2] if x[2] > 0 else np.nan)
    lo, hi = np.percentile(bd, [2.5, 97.5]); rlo, rhi = np.nanpercentile(br, [2.5, 97.5])
    lab = "+".join(map(str, g))
    print(f"{lab:>4} | {aa:10.3f} {ab:10.3f} {ab-aa:+7.3f} [{lo:+.3f},{hi:+.3f}] | {ga:9.3f} {gb:9.3f} {gb/ga:6.2f} [{rlo:.2f},{rhi:.2f}]")
