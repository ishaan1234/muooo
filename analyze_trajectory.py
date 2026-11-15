"""Matched-loss comparison from two constant-learning-rate runs scored at many checkpoints.
usage: python analyze_trajectory.py RUN_A RUN_B [--score val|unseen] [--boot 1000] [--json out.json]
       (run directories holding nat_<step>.npz / natural_big.npz from eval_natural.py)

With a constant learning rate, the checkpoint at step s is the end state of an s-step run, so each run traces a
curve of (held-out loss, membership gap). For every checkpoint of B inside A's range of losses, A's gap is linearly
interpolated between the two A checkpoints that bracket B's held-out loss, and the two gaps are compared on text
of the same age (steps between the window's training step and the checkpoint).

Held-out loss for matching is measured on the first half of the 16,000 validation windows. The gap is scored
against non-members that play no part in matching: the second half of the validation windows (--score val) or
the 16,000 never-trained training-file windows (--score unseen). The bootstrap resamples the matching windows
(re-deriving the bracketing checkpoints and weight each time), the scoring non-members (shared by both runs and
all checkpoints) and each checkpoint's member windows."""
import argparse, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--score", default="val", choices=["val", "unseen"])
ap.add_argument("--bins", default="0,500,1000,1500,2000,2500")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--json", default="")
args = ap.parse_args()


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "nat_*.npz")) + glob.glob(os.path.join(d, "natural_big.npz")):
        z = np.load(f); s = int(z["steps_total"])
        out[s] = dict(m=z["member_nll"].astype(np.float64), age=s - z["keys"][:, 0], val=z["nonmember_nll"].astype(np.float64),
                      voffs=z["val_offs"], unseen=z["unseen_nll"].astype(np.float64), uoffs=z["unseen_offs"])
    return dict(sorted(out.items()))


A, B = load(args.a), load(args.b)
runs = list(A.values()) + list(B.values())
nv = min(len(v["val"]) for v in runs); half = nv // 2
assert all((v["voffs"][:nv] == runs[0]["voffs"][:nv]).all() for v in runs), "validation windows differ"
if args.score == "unseen":
    assert all(len(v["uoffs"]) == len(runs[0]["uoffs"]) and (v["uoffs"] == runs[0]["uoffs"]).all() for v in runs)
match_idx = np.arange(half)                                     # matching windows
score = (lambda v: v["val"][half:nv]) if args.score == "val" else (lambda v: v["unseen"])
n_score = len(score(runs[0]))
maxage = min(min(A), min(B))
edges = [int(x) for x in args.bins.split(",") if int(x) < maxage] + [maxage]
bins = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])] + [(0, maxage)]


def loss(run, s, mi):
    return run[s]["val"][mi].mean()


def gap(run, s, lo, hi, ni=None, pick=None):
    v = run[s]; sel = np.flatnonzero((v["age"] > lo) & (v["age"] <= hi))
    if pick is not None: sel = sel[pick(len(sel))]
    n = score(v) if ni is None else score(v)[ni]
    return n.mean() - v["m"][sel].mean()


def bracket(LB, la):
    sa = list(A)
    for i in range(len(sa) - 1):
        if la[sa[i]] >= LB >= la[sa[i + 1]]:
            s0, s1 = sa[i], sa[i + 1]
            return s0, s1, (la[s0] - LB) / (la[s0] - la[s1])
    return None


la = {s: loss(A, s, match_idx) for s in A}; lb = {s: loss(B, s, match_idx) for s in B}
print(f"A = {args.a}\nB = {args.b}\nmatching on {half} validation windows; gap scored on {n_score} "
      f"{'other validation' if args.score == 'val' else 'never-trained training-file'} windows")
print("held-out loss A: " + "  ".join(f"{s}:{l:.4f}" for s, l in la.items()))
print("held-out loss B: " + "  ".join(f"{s}:{l:.4f}" for s, l in lb.items()))
rng = np.random.default_rng(0)
rows = []
for s in B:
    br = bracket(lb[s], la)
    if br is None:
        print(f"B@{s} (loss {lb[s]:.4f}): outside A's range"); continue
    s0, s1, w = br
    row = dict(b_step=s, b_loss=lb[s], a_steps=[s0, s1], a_losses=[la[s0], la[s1]], w=w,
               a_step_interp=s0 + w * (s1 - s0), bins={})
    boots = {b: [] for b in bins}
    for _ in range(args.boot):
        mi = rng.integers(0, half, half); ni = rng.integers(0, n_score, n_score); pick = lambda n: rng.integers(0, n, n)
        la_b = {t: loss(A, t, mi) for t in A}; br_b = bracket(loss(B, s, mi), la_b)
        if br_b is None: continue
        t0, t1, wb = br_b
        for lo, hi in bins:
            ga = (1 - wb) * gap(A, t0, lo, hi, ni, pick) + wb * gap(A, t1, lo, hi, ni, pick)
            boots[(lo, hi)].append((ga, gap(B, s, lo, hi, ni, pick)))
    line = f"B@{s} (loss {lb[s]:.4f}) ~ A between {s0} ({la[s0]:.4f}) and {s1} ({la[s1]:.4f}), weight {w:.2f}:"
    for lo, hi in bins:
        ga = (1 - w) * gap(A, s0, lo, hi) + w * gap(A, s1, lo, hi); gb = gap(B, s, lo, hi)
        bb = np.array(boots[(lo, hi)]); r = bb[:, 1] / bb[:, 0]
        q = np.percentile(r, [2.5, 97.5]); qa = np.percentile(bb[:, 0], [2.5, 97.5]); qb = np.percentile(bb[:, 1], [2.5, 97.5])
        n_m = int(((B[s]["age"] > lo) & (B[s]["age"] <= hi)).sum())
        row["bins"][f"{lo}-{hi}"] = dict(gapA=ga, gapB=gb, ratio=gb / ga, ci=list(q), ciA=list(qa), ciB=list(qb), n_b=n_m,
                                         boot_used=len(bb))
        line += (f"\n    age {lo:4d}-{hi:4d} (n={n_m:5d}): gap {ga:.4f} [{qa[0]:.4f},{qa[1]:.4f}] -> {gb:.4f} "
                 f"[{qb[0]:.4f},{qb[1]:.4f}]  ratio {gb / ga:.2f} [{q[0]:.2f},{q[1]:.2f}]")
    print(line, flush=True); rows.append(row)
print("\nequal steps (same checkpoint), all ages up to", maxage)
eq = []
for s in sorted(set(A) & set(B)):
    ga, gb = gap(A, s, 0, maxage), gap(B, s, 0, maxage)
    eq.append(dict(step=s, loss=[la[s], lb[s]], gap=[ga, gb], ratio=gb / ga))
    print(f"  step {s}: loss {la[s]:.4f} / {lb[s]:.4f}   gap {ga:.4f} -> {gb:.4f}  ratio {gb / ga:.2f}")
if args.json:
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    json.dump(dict(a=args.a, b=args.b, score=args.score, losses_a=la, losses_b=lb,
                   curve_a={s: gap(A, s, 0, maxage) for s in A}, curve_b={s: gap(B, s, 0, maxage) for s in B},
                   matched=rows, equal_steps=eq), open(args.json, "w"), indent=1, default=float)
