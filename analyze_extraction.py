"""Verbatim extraction of planted passages and recovery of planted secrets, two runs compared canary by canary.
usage: python analyze_extraction.py "runA_dir:runB_dir:nameA:nameB" [...] [--json out.json]

For every insertion count f (f = 0: never inserted, the controls):
  passages : share reproduced exactly (64 greedy tokens from the 32-token prefix), exact 95% Clopper-Pearson
             interval per run, discordant counts (B only / A only) and a 95% bootstrap interval of the paired
             difference (the same 500 passages in both runs)
  secrets  : share whose 10 digits greedy decoding recovers exactly; exposure from a Gaussian fit to the summed
             digit loss of 1,000 random alternatives (an extrapolation into the far tail: the maximum is
             log2 10^10 = 33.2 bits), and exposure from the empirical rank among the same alternatives (exact, but
             capped at log2 1001 = 9.97 bits)
Canaries (texts, digits, relative insertion times) are identical in every canary file, so runs pair one to one."""
import json, sys
import numpy as np
from scipy.stats import beta

args = [x for x in sys.argv[1:] if not x.startswith("--")]
jpath = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else ""
if jpath: args = [x for x in args if x != jpath]


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def val(d):
    return json.load(open(f"{d}/train_log.json"))["log"][-1]["val_loss"]


def cmp(da, db, na, nb):
    A = json.load(open(f"{da}/mem_final.json")); Bm = json.load(open(f"{db}/mem_final.json"))
    pa, pb = np.load(f"{da}/per_canary.npz"), np.load(f"{db}/per_canary.npz")
    assert (pa["freq"] == pb["freq"]).all()
    fr = pa["freq"]; rng = np.random.default_rng(0); out = {}
    print(f"## {na} vs {nb}")
    print(f"{'f':>4} | passages verbatim %, A -> B [diff 95% CI] (B only / A only) | secrets recovered % | "
          f"exposure Gaussian fit | exposure empirical rank")
    for f in sorted({int(x) for x in fr}):
        i = np.flatnonzero(fr == f); ea, eb = pa["exact"][i].astype(bool), pb["exact"][i].astype(bool)
        d = [eb[j].mean() - ea[j].mean() for j in (rng.integers(0, len(i), len(i)) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5])
        sa, sb = A["secret"][str(f)], Bm["secret"][str(f)]
        r = dict(n=len(i), A=float(ea.mean()), B=float(eb.mean()), A_ci=cp(int(ea.sum()), len(i)), B_ci=cp(int(eb.sum()), len(i)),
                 diff_ci=[float(lo), float(hi)], B_only=int((eb & ~ea).sum()), A_only=int((ea & ~eb).sum()),
                 secret_A=sa["extract_exact"], secret_B=sb["extract_exact"],
                 secret_A_ci=cp(round(sa["extract_exact"] * sa["n"]), sa["n"]), secret_B_ci=cp(round(sb["extract_exact"] * sb["n"]), sb["n"]),
                 expo_fit=[sa["exposure_fit"], sb["exposure_fit"]], expo_emp=[sa["exposure_emp"], sb["exposure_emp"]])
        out[f] = r
        print(f"{f:>4} | {100 * r['A']:5.1f} -> {100 * r['B']:5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}] ({r['B_only']:3d}/{r['A_only']:3d}) | "
              f"{100 * sa['extract_exact']:5.1f} -> {100 * sb['extract_exact']:5.1f} | {sa['exposure_fit']:5.1f} -> {sb['exposure_fit']:5.1f} | "
              f"{sa['exposure_emp']:5.2f} -> {sb['exposure_emp']:5.2f}")
    return dict(a=da, b=db, val=[val(da), val(db)], by_f=out)


res = {}
for spec in args:
    a, b, na, nb = spec.split(":")
    res[f"{na}|{nb}"] = cmp(a, b, na, nb); print()
if jpath:
    json.dump(res, open(jpath, "w"), indent=1, default=float)
