"""Detailed membership statistics for two runs scored on ordinary training text (outputs of eval_natural.py).
usage: python analyze_detail.py A_DIR B_DIR [--file natural_big.npz] [--boot 1000] [--json out.json]

For each run (A = reference, normally AdamW; B = comparison):
  * mean loss gap Delta = mean NLL(non-members) - mean NLL(members), and rho = Delta_B / Delta_A
  * membership AUROC (score = -NLL) and the true-positive rate at 1% and 0.1% false-positive rate, the threshold
    being the corresponding order statistic of the non-member losses (160 and 16 of 16,000 windows)
  * the same restricted to text from the last fifth of training
  * exposure structure of the member windows: training windows are drawn uniformly at random from train.bin with
    replacement, so parts of a member window can be trained on again at other steps. For every member window we
    rebuild all training windows up to the checkpoint and record how many of its tokens other windows covered and
    when each token was last trained on. Delta and rho are then reported for windows no other window touched
    ("single exposure") and by age measured from the last exposure of the window's median token.
Intervals: 95% bootstrap over windows (members and non-members resampled; paired when both runs scored the same
windows), and a block bootstrap that resamples 65,536-token blocks of the source file (whole documents and
overlapping windows move together)."""
import argparse, json, os
import numpy as np

T, B, ACC = 1024, 32, 16
N_TRAIN_DEFAULT = 2_700_000_000          # train.bin of the submitted runs; newer score files record n_train
BLOCK = 1 << 16

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--file", default="natural_big.npz")
ap.add_argument("--nonmembers", default="nonmember_nll", choices=["nonmember_nll", "unseen_nll"])
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--no_overlap", action="store_true")
ap.add_argument("--json", default="")
args = ap.parse_args()


def load(d):
    z = np.load(os.path.join(d, args.file))
    nkey = args.nonmembers
    noffs = z["val_offs"] if nkey == "nonmember_nll" else z["unseen_offs"]
    return dict(keys=z["keys"], offs=z["member_offs"].astype(np.int64), m=z["member_nll"].astype(np.float64),
                n=z[nkey].astype(np.float64), noffs=noffs.astype(np.int64), S=int(z["steps_total"]),
                seed=int(z["seed"]), n_train=int(z["n_train"]) if "n_train" in z.files else N_TRAIN_DEFAULT)


A, Bz = load(args.a), load(args.b)
paired = A["keys"].shape == Bz["keys"].shape and (A["keys"] == Bz["keys"]).all()
assert len(A["n"]) == len(Bz["n"]) and (A["noffs"] == Bz["noffs"]).all(), "runs must share non-member windows"
out = dict(a=args.a, b=args.b, paired=paired, nonmembers=args.nonmembers, n_nonmembers=len(A["n"]))


def auroc(mem, non):
    """P(member loss < non-member loss) + 0.5 P(tie), via ranks."""
    allv = np.concatenate([mem, non]); r = allv.argsort().argsort().astype(np.float64) + 1
    # members should have LOW loss -> score = -loss; AUROC = P(score_m > score_n) = P(loss_m < loss_n)
    rm = r[:len(mem)].sum()
    u = rm - len(mem) * (len(mem) + 1) / 2          # number of (m, n) pairs with loss_m > loss_n
    return 1 - u / (len(mem) * len(non))


def tpr_at(mem, non, frac):
    k = int(frac * len(non)); thr = np.sort(non)[k]   # k non-members have loss < thr
    return (mem < thr).mean(), int((mem < thr).sum()), k


def stats(mem, non):
    d = dict(gap=non.mean() - mem.mean(), auroc=auroc(mem, non))
    for f in (0.01, 0.001):
        t, c, k = tpr_at(mem, non, f); d[f"tpr@{f}"] = t; d[f"tp@{f}"] = c; d[f"fp@{f}"] = k
    return d


def boot(sel_a, sel_b, block=False, n=None):
    """Bootstrap distribution of per-run stats and of B/A and B-A. Resamples windows (or blocks)."""
    n = n or args.boot; rng = np.random.default_rng(0)
    ia, ib = np.flatnonzero(sel_a), np.flatnonzero(sel_b)
    nn = len(A["n"])
    if block:
        def groups(offs):
            g = offs // BLOCK; u, inv = np.unique(g, return_inverse=True)
            order = np.argsort(inv, kind="stable"); cnt = np.bincount(inv)
            return np.split(order, np.cumsum(cnt)[:-1])
        ga_, gb_ = groups(A["offs"][ia]), (None if paired else groups(Bz["offs"][ib]))
        gn = groups(A["noffs"])

        def draw(gs):
            return np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))])
    res = []
    for _ in range(n):
        if block:
            xa = ia[draw(ga_)]; xb = xa if paired else ib[draw(gb_)]; j = draw(gn)
        else:
            xa = rng.choice(ia, len(ia)); xb = xa if paired else rng.choice(ib, len(ib)); j = rng.integers(0, nn, nn)
        sa, sb = stats(A["m"][xa], A["n"][j]), stats(Bz["m"][xb], Bz["n"][j])
        res.append([sa["gap"], sb["gap"], sb["gap"] / sa["gap"], sa["auroc"], sb["auroc"], sb["auroc"] - sa["auroc"],
                    sa["tpr@0.01"], sb["tpr@0.01"], sb["tpr@0.01"] - sa["tpr@0.01"],
                    sa["tpr@0.001"], sb["tpr@0.001"], sb["tpr@0.001"] - sa["tpr@0.001"]])
    q = np.percentile(np.array(res), [2.5, 97.5], axis=0).T
    names = ["gapA", "gapB", "ratio", "aurocA", "aurocB", "dauroc", "tpr1A", "tpr1B", "dtpr1", "tpr01A", "tpr01B", "dtpr01"]
    return {k: [float(lo), float(hi)] for k, (lo, hi) in zip(names, q)}


def report(label, sel_a, sel_b, block_too=True):
    sa, sb = stats(A["m"][sel_a], A["n"]), stats(Bz["m"][sel_b], Bz["n"])
    ci = boot(sel_a, sel_b)
    r = dict(n_members=[int(sel_a.sum()), int(sel_b.sum())], A=sa, B=sb, ratio=sb["gap"] / sa["gap"], ci=ci)
    line = (f"{label:30s} n={sel_a.sum():6d} | gap {sa['gap']:.4f} -> {sb['gap']:.4f}  rho {r['ratio']:.3f} "
            f"[{ci['ratio'][0]:.3f},{ci['ratio'][1]:.3f}] | AUROC {sa['auroc']:.3f} -> {sb['auroc']:.3f} "
            f"(+{sb['auroc'] - sa['auroc']:.3f} [{ci['dauroc'][0]:+.3f},{ci['dauroc'][1]:+.3f}]) | "
            f"TPR@1% {100 * sa['tpr@0.01']:.2f} -> {100 * sb['tpr@0.01']:.2f} [{100 * ci['dtpr1'][0]:+.2f},{100 * ci['dtpr1'][1]:+.2f}] | "
            f"TPR@0.1% {100 * sa['tpr@0.001']:.2f} -> {100 * sb['tpr@0.001']:.2f} "
            f"({sa['tp@0.001']}/{sb['tp@0.001']} of {sel_a.sum()}) [{100 * ci['dtpr01'][0]:+.2f},{100 * ci['dtpr01'][1]:+.2f}]")
    if block_too:
        cb = boot(sel_a, sel_b, block=True, n=max(200, args.boot // 2)); r["ci_block"] = cb
        line += f"\n{'':30s} block bootstrap: rho [{cb['ratio'][0]:.3f},{cb['ratio'][1]:.3f}]  dAUROC [{cb['dauroc'][0]:+.3f},{cb['dauroc'][1]:+.3f}]"
    print(line, flush=True)
    return r


print(f"A = {args.a} ({A['S']} steps, seed {A['seed']})\nB = {args.b} ({Bz['S']} steps, seed {Bz['seed']})\n"
      f"members {len(A['m'])} / {len(Bz['m'])} ({'same windows' if paired else 'different windows'}); "
      f"non-members {len(A['n'])} ({args.nonmembers})")
ageA, ageB = A["S"] - A["keys"][:, 0], Bz["S"] - Bz["keys"][:, 0]
if paired:
    out["all"] = report("all training text", np.ones(len(A["m"]), bool), np.ones(len(Bz["m"]), bool))
    out["last_fifth"] = report("last fifth of training", ageA <= A["S"] // 5, ageB <= Bz["S"] // 5)
else:   # runs of different length: compare text of the same age (steps before the checkpoint) only
    common = min(A["S"], Bz["S"])
    out["all"] = report(f"ages 0-{common}", ageA <= common, ageB <= common)
    out["last_fifth"] = report("last 1000 steps", ageA <= 1000, ageB <= 1000)


def exposure(run):
    """Per member window: fraction of its tokens covered by other training windows, mean exposures per token, and
    the step at which its median token was last trained on (all windows of steps < checkpoint)."""
    S, seed = run["S"], run["seed"]
    st = np.repeat(np.arange(S, dtype=np.int32), ACC * B)
    allo = np.concatenate([np.random.default_rng([seed, s, m]).integers(0, run["n_train"] - T - 1, B)
                           for s in range(S) for m in range(ACC)])
    order = np.argsort(allo, kind="stable"); allo, st = allo[order], st[order]
    o, s0 = run["offs"], run["keys"][:, 0].astype(np.int32)
    lo = np.searchsorted(allo, o - T); hi = np.searchsorted(allo, o + T, side="right")
    cov, mult, last_med = np.zeros(len(o)), np.zeros(len(o)), np.zeros(len(o), np.int32)
    rel = np.arange(T + 1)
    for c0 in range(0, len(o), 4096):
        c = slice(c0, min(c0 + 4096, len(o)))
        oc, sc = o[c], s0[c]
        last = np.repeat(sc[:, None], T + 1, 1); cnt = np.ones((len(oc), T + 1), np.int16)
        other = np.zeros((len(oc), T + 1), bool); own_seen = np.zeros(len(oc), bool)
        for k in range(int((hi[c] - lo[c]).max())):
            idx = lo[c] + k; valid = idx < hi[c]; idx = np.minimum(idx, len(allo) - 1)
            b, sb = allo[idx], st[idx]
            own = valid & (b == oc) & (sb == sc) & ~own_seen       # the member window itself, counted once
            own_seen |= own; valid &= ~own
            covm = valid[:, None] & (rel[None] >= (b - oc)[:, None]) & (rel[None] <= (b - oc + T)[:, None])
            other |= covm; cnt += covm
            last = np.where(covm & (sb[:, None] > last), sb[:, None], last)
        assert own_seen.all()
        cov[c], mult[c], last_med[c] = other.mean(1), cnt.mean(1), np.median(last, 1)
    return cov, mult, last_med


if not args.no_overlap:
    ea = exposure(A); eb = ea if paired else exposure(Bz)
    for nm, run, (cov, mult, lm) in (("A", A, ea), ("B", Bz, eb)):
        out[f"exposure_{nm}"] = dict(touched_by_other=float((cov > 0).mean()), token_frac_reseen=float(cov.mean()),
                                    mean_exposures_per_token=float(mult.mean()),
                                    later_median_reexposure=float((lm > run["keys"][:, 0]).mean()))
        print(f"run {nm}: member windows touched by another training window {100 * (cov > 0).mean():.1f}%, "
              f"tokens also trained on elsewhere {100 * cov.mean():.1f}%, exposures per token {mult.mean():.2f}, "
              f"median token re-trained later {100 * (lm > run['keys'][:, 0]).mean():.1f}%")
    out["single_exposure"] = report("single exposure only", ea[0] == 0, eb[0] == 0, block_too=False)
    age_a, age_b = A["S"] - A["keys"][:, 0], Bz["S"] - Bz["keys"][:, 0]
    lage_a, lage_b = A["S"] - ea[2], Bz["S"] - eb[2]
    common = min(A["S"], Bz["S"])
    out["by_age"] = {}
    edges = [0, 500, 1000, 2000, 3000, common] if common > 3000 else [0, 500, 1000, 2000, common]
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        for nm, (xa, xb) in (("own", (age_a, age_b)), ("last", (lage_a, lage_b))):
            r = report(f"age {lo_}-{hi_} ({nm} exposure)", (xa > lo_) & (xa <= hi_), (xb > lo_) & (xb <= hi_), block_too=False)
            out["by_age"][f"{nm}:{lo_}-{hi_}"] = r

if args.json:
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    json.dump(out, open(args.json, "w"), indent=1, default=float)
