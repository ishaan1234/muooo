"""Stronger membership attacks on ordinary training text, AdamW vs Muon.
usage: python analyze_calibrated.py A_DIR B_DIR REF_SCORES.npz [--ref_b REF_B.npz] [--boot 1000] [--json out.json]

A_DIR / B_DIR hold natural_big.npz (eval_natural.py) and scores_self.npz (score_windows.py on the run's own
checkpoint); REF_SCORES is score_windows.py on a reference model that trained on none of the scored windows. With --ref_b, run B is
calibrated against its own reference (e.g. a reference trained with B's optimizer, as in LiRA, where references are
trained like the target); otherwise both runs use REF_SCORES.
Attack scores (higher = member):
  loss     -nll                       (the plain attack used in the paper)
  ref      -(nll - nll_reference)     (reference-calibrated loss; Carlini et al., 2021; Carlini et al., 2022)
  zlib     -nll / zlib bits
  mink     -mink
  minkpp   minkpp
For each: AUROC and TPR at 1% and 0.1% FPR against validation and against untouched training-file non-members, for all
trained text and for recent text (last fifth of training, or the last 1,000 steps when the runs differ in length, over
text of the same age). 95% bootstrap intervals for the Muon - AdamW difference (paired when the runs share windows)."""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("ref")
ap.add_argument("--ref_b", default="")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--json", default="")
args = ap.parse_args()
REF_A = np.load(args.ref); REF_B = np.load(args.ref_b) if args.ref_b else REF_A


def lookup(offs, table_offs, vals):
    i = np.searchsorted(table_offs, offs)
    assert (table_offs[np.minimum(i, len(table_offs) - 1)] == offs).all(), "window missing from a score file"
    return vals[i]


def load(d, REF):
    z = np.load(os.path.join(d, "natural_big.npz")); s = np.load(os.path.join(d, "scores_self.npz"))
    assert int(s["step"]) == int(z["steps_total"])
    r = dict(keys=z["keys"], S=int(z["steps_total"]))
    for part, offs, src in (("m", z["member_offs"].astype(np.int64), "train"), ("u", z["unseen_offs"].astype(np.int64), "train"),
                            ("v", z["val_offs"].astype(np.int64), "val")):
        own = {k: lookup(offs, s[f"{src}_offs"], s[f"{src}_{k}"]) for k in ("nll", "mink", "minkpp", "zlib")}
        ref = lookup(offs, REF[f"{src}_offs"], REF[f"{src}_nll"])
        r[part] = dict(loss=-own["nll"], ref=-(own["nll"] - ref), zlib=-own["nll"] / own["zlib"], mink=-own["mink"],
                       minkpp=own["minkpp"], offs=offs)
        if part == "m":       # the re-scored loss must equal the stored one
            assert np.allclose(own["nll"], z["member_nll"], atol=2e-2), "re-scored losses differ from natural_big.npz"
    return r


A, B = load(args.a, REF_A), load(args.b, REF_B)
paired = A["keys"].shape == B["keys"].shape and (A["keys"] == B["keys"]).all()
ageA, ageB = A["S"] - A["keys"][:, 0], B["S"] - B["keys"][:, 0]
if paired:
    sels = {"all": (np.ones(len(ageA), bool),) * 2, "recent": (ageA <= A["S"] // 5, ageB <= B["S"] // 5)}
else:
    c = min(A["S"], B["S"])
    sels = {"all": (ageA <= c, ageB <= c), "recent": (ageA <= 1000, ageB <= 1000)}


def auroc(pos, neg):
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1.0
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tpr(pos, neg, f):
    k = int(f * len(neg)); thr = np.sort(neg)[::-1][k]       # k non-members score above thr
    return (pos > thr).mean()


def stats(pos, neg):
    return np.array([auroc(pos, neg), tpr(pos, neg, 0.01), tpr(pos, neg, 0.001)])


out = dict(a=args.a, b=args.b, ref_a=args.ref, ref_b=args.ref_b or args.ref, paired=bool(paired), results={})
rng = np.random.default_rng(0)
print(f"A = {args.a}\nB = {args.b}\n{'paired' if paired else 'different windows, same ages'}")
print(f"{'attack':7s} {'non-members':10s} {'text':7s} | AUROC A -> B [diff CI] | TPR@1% A -> B [diff CI] | TPR@0.1% A -> B [diff CI]")
for att in ("loss", "ref", "zlib", "mink", "minkpp"):
    for nm, npart in (("val", "v"), ("unseen", "u")):
        for sn, (sa, sb) in sels.items():
            ia, ib = np.flatnonzero(sa), np.flatnonzero(sb)
            pa, pb = A["m"][att][ia], B["m"][att][ib]
            na, nb = A[npart][att], B[npart][att]
            if npart == "u" and not (len(A["u"]["offs"]) == len(B["u"]["offs"]) and (A["u"]["offs"] == B["u"]["offs"]).all()):
                continue      # untouched windows differ between runs of different length
            sA, sB = stats(pa, na), stats(pb, nb); bs = []
            for _ in range(args.boot):
                j = rng.integers(0, len(na), len(na)); xa = rng.integers(0, len(pa), len(pa))
                xb = xa if paired else rng.integers(0, len(pb), len(pb))
                bs.append(stats(pb[xb], nb[j]) - stats(pa[xa], na[j]))
            q = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
            out["results"][f"{att}|{nm}|{sn}"] = dict(A=sA.tolist(), B=sB.tolist(), diff_ci=q.T.tolist(), n=[len(pa), len(pb)])
            print(f"{att:7s} {nm:10s} {sn:7s} | {sA[0]:.3f} -> {sB[0]:.3f} [{q[0, 0]:+.3f},{q[1, 0]:+.3f}] | "
                  f"{100 * sA[1]:.2f} -> {100 * sB[1]:.2f} [{100 * q[0, 1]:+.2f},{100 * q[1, 1]:+.2f}] | "
                  f"{100 * sA[2]:.2f} -> {100 * sB[2]:.2f} [{100 * q[0, 2]:+.2f},{100 * q[1, 2]:+.2f}]", flush=True)
if args.json:
    json.dump(out, open(args.json, "w"), indent=1)
