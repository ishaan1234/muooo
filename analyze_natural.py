"""Compare two runs' membership signal on ordinary training text (outputs of eval_natural.py).
usage: python analyze_natural.py A.npz B.npz [--boot 2000]

gap = mean NLL(non-members) - mean NLL(members), reported for B and A, with ratio B/A and 95% bootstrap CIs.
Non-members: val.bin windows and, when both files share them, train.bin windows neither run trained on.
Non-member windows are the same for both runs, so they are resampled jointly (paired). Member windows are
paired too when the runs trained on the same windows (same seed and length). Otherwise each run's members are
resampled independently, and members are compared only over the ages (steps before the end of training) that
both runs cover, because the membership signal depends strongly on age."""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
a, b = np.load(args.a), np.load(args.b)
paired = a["keys"].shape == b["keys"].shape and (a["keys"] == b["keys"]).all()
ma, mb = a["member_nll"], b["member_nll"]
fa, fb = a["keys"][:, 0] / int(a["steps_total"]), b["keys"][:, 0] / int(b["steps_total"])   # position in training, 0..1
ga_, gb_ = int(a["steps_total"]) - a["keys"][:, 0], int(b["steps_total"]) - b["keys"][:, 0]  # age: steps before the end
# The membership signal depends strongly on how long ago text was seen. When the runs differ in length, their member
# sets cover different ages, so they are compared only over the ages both runs have, and grouped by absolute age.
common = min(int(a["steps_total"]), int(b["steps_total"]))
sets = []
n = min(len(a["nonmember_nll"]), len(b["nonmember_nll"]))
assert (a["val_offs"][:n] == b["val_offs"][:n]).all()
sets.append(("val.bin", a["nonmember_nll"][:n], b["nonmember_nll"][:n]))
if "unseen_nll" in a.files and "unseen_nll" in b.files and len(a["unseen_nll"]) and \
        len(a["unseen_nll"]) == len(b["unseen_nll"]) and (a["unseen_offs"] == b["unseen_offs"]).all():
    sets.append(("never-trained-on train.bin", a["unseen_nll"], b["unseen_nll"]))
print(f"A={args.a}\nB={args.b}\nmembers: A {len(ma)}, B {len(mb)} ({'same windows, paired' if paired else 'different windows, unpaired'})")


def row(label, sa, sb, na, nb):
    rng = np.random.default_rng(0); ia, ib = np.flatnonzero(sa), np.flatnonzero(sb); k = len(na); out = []
    for _ in range(args.boot):
        j = rng.integers(0, k, k)
        xa = rng.choice(ia, len(ia)); xb = xa if paired else rng.choice(ib, len(ib))
        ga, gb = na[j].mean() - ma[xa].mean(), nb[j].mean() - mb[xb].mean()
        out.append((gb - ga, gb / ga))
    out = np.array(out); lo, hi = np.percentile(out[:, 0], [2.5, 97.5]); rlo, rhi = np.percentile(out[:, 1], [2.5, 97.5])
    ga, gb = na.mean() - ma[ia].mean(), nb.mean() - mb[ib].mean()
    print(f"  {label:22s} n={len(ia):6d}/{len(ib):6d} | gap A {ga:.4f}  B {gb:.4f} | B-A {gb - ga:+.4f} [{lo:+.4f},{hi:+.4f}] | "
          f"ratio {gb / ga:.3f} [{rlo:.3f},{rhi:.3f}]")


for name, na, nb in sets:
    d = nb - na
    print(f"-- non-members: {name}, {len(na)} windows; held-out loss A {na.mean():.4f}, B {nb.mean():.4f} "
          f"(B-A {d.mean():+.4f} +- {1.96 * d.std() / np.sqrt(len(d)):.4f})")
    if paired:
        row("all training text", np.ones(len(ma), bool), np.ones(len(mb), bool), na, nb)
        for lab, lo_, hi_ in (("first half of run", 0, .5), ("50-80% of run", .5, .8), ("last 20% of run", .8, 1.01)):
            row(lab, (fa >= lo_) & (fa < hi_), (fb >= lo_) & (fb < hi_), na, nb)
    else:
        row(f"ages 0-{common} (common)", ga_ <= common, gb_ <= common, na, nb)
        for lo_, hi_ in ((0, 500), (500, 1000), (1000, 2000), (2000, common)):
            if hi_ > lo_:
                row(f"age {lo_}-{hi_}", (ga_ > lo_) & (ga_ <= hi_), (gb_ > lo_) & (gb_ <= hi_), na, nb)
