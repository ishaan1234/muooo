"""Exact matched-loss comparison from two constant-learning-rate runs scored at many checkpoints.
usage: python analyze_trajectory.py RUN_A RUN_B [--boot 1000]      (run directories with nat_<step>.npz files)

With a constant learning rate, a checkpoint at step s is the end state of an s-step run, so each run gives a
curve of (held-out loss, membership gap) over training. For every checkpoint of B, run A's curve is linearly
interpolated to the same held-out loss, and the two membership gaps are compared for text of the same age
(steps between when a window was trained on and the checkpoint)."""
import argparse, glob, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--bins", default="0,500,1000,2000")
ap.add_argument("--nonmembers", default="nonmember_nll", choices=["nonmember_nll", "unseen_nll"])
args = ap.parse_args()
edges = [int(x) for x in args.bins.split(",")]


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "nat_*.npz")) + glob.glob(os.path.join(d, "natural_big.npz")):
        z = np.load(f); s = int(z["steps_total"])
        out[s] = dict(m=z["member_nll"], age=s - z["keys"][:, 0], n=z[args.nonmembers])
    return dict(sorted(out.items()))


A, B = load(args.a), load(args.b)
nn = min(len(v["n"]) for v in list(A.values()) + list(B.values()))
maxage = min(min(A), min(B))                      # ages available at every checkpoint
bins = [(lo, hi) for lo, hi in zip(edges, edges[1:] + [maxage]) if hi > lo and hi <= maxage] + [(0, maxage)]
la = {s: v["n"][:nn].mean() for s, v in A.items()}; lb = {s: v["n"][:nn].mean() for s, v in B.items()}
print(f"A = {args.a}: checkpoints {list(A)}\nB = {args.b}: checkpoints {list(B)}")
print("held-out loss  A: " + "  ".join(f"{s}:{l:.4f}" for s, l in la.items()))
print("held-out loss  B: " + "  ".join(f"{s}:{l:.4f}" for s, l in lb.items()))


def gaps(run, s, lo, hi, mi=None, ni=None):
    v = run[s]; sel = np.flatnonzero((v["age"] > lo) & (v["age"] <= hi))
    m = v["m"][sel] if mi is None else v["m"][sel][mi(len(sel))]
    n = v["n"][:nn] if ni is None else v["n"][:nn][ni]
    return n.mean() - m.mean()


sa = list(A)
print(f"\nB checkpoint -> A at the same held-out loss (interpolated); gap A -> B, ratio B/A [95% CI]; ages in steps before the checkpoint")
rng = np.random.default_rng(0)
for s in B:
    L = lb[s]
    k = [i for i in range(len(sa) - 1) if la[sa[i]] >= L >= la[sa[i + 1]]]
    if not k:
        print(f"B@{s} (loss {L:.4f}): outside A's range of losses"); continue
    s0, s1 = sa[k[0]], sa[k[0] + 1]; w = (la[s0] - L) / (la[s0] - la[s1])
    line = f"B@{s} (loss {L:.4f}) ~ A@{s0 + w * (s1 - s0):.0f}:"
    for lo, hi in bins:
        ga = (1 - w) * gaps(A, s0, lo, hi) + w * gaps(A, s1, lo, hi); gb = gaps(B, s, lo, hi); bs = []
        for _ in range(args.boot):
            ni = rng.integers(0, nn, nn); pick = lambda n: rng.integers(0, n, n)
            xa = (1 - w) * gaps(A, s0, lo, hi, pick, ni) + w * gaps(A, s1, lo, hi, pick, ni)
            bs.append(gaps(B, s, lo, hi, pick, ni) / xa)
        q = np.percentile(bs, [2.5, 97.5])
        line += f"\n      age {lo:4d}-{hi:4d}: {ga:.4f} -> {gb:.4f}  ratio {gb / ga:.2f} [{q[0]:.2f},{q[1]:.2f}]"
    print(line)
print("\nsame step (equal steps), all ages up to", maxage)
for s in sorted(set(A) & set(B)):
    ga, gb = gaps(A, s, 0, maxage), gaps(B, s, 0, maxage)
    print(f"  step {s}: loss {la[s]:.4f} / {lb[s]:.4f}   gap {ga:.4f} -> {gb:.4f}  ratio {gb / ga:.2f}")
