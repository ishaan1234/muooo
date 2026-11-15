"""Extraction with planted passages that occur naturally in the training file removed.
usage: python analyze_contamination.py AUDIT_JSON EXTRACTION_JSON [--json out.json]
AUDIT_JSON from audit_data.py; EXTRACTION_JSON from analyze_extraction.py (its comparisons are recomputed).
A passage counts as occurring naturally if any 32-token piece of it is found in train.bin."""
import json, sys
import numpy as np
au = json.load(open(sys.argv[1])); X = json.load(open(sys.argv[2]))
nat = np.array([p["any32"] for p in au["canaries"] if p["kind"] == "natural"])
cont = np.array([p["continuation_in_train"] for p in au["canaries"] if p["kind"] == "natural"])
out = dict(n_any32=int(nat.sum()), n_continuation=int(cont.sum()), comparisons={})
worst = 0.0
for k, v in X.items():
    A, B = np.load(f"{v['a']}/per_canary.npz"), np.load(f"{v['b']}/per_canary.npz"); fr = A["freq"]; rows = {}
    for f in (16, 32, 64, 128):
        m = fr == f; c = m & ~nat
        r = dict(all=[float(A["exact"][m].mean()), float(B["exact"][m].mean())], clean=[float(A["exact"][c].mean()), float(B["exact"][c].mean())],
                 n_clean=int(c.sum()), B_only=int((B["exact"][c] & ~A["exact"][c]).sum()), A_only=int((A["exact"][c] & ~B["exact"][c]).sum()))
        worst = max(worst, abs(r["all"][0] - r["clean"][0]), abs(r["all"][1] - r["clean"][1])); rows[f] = r
    out["comparisons"][k] = rows
    print(k, "  ".join(f"f{f}: {100 * r['clean'][0]:.1f}->{100 * r['clean'][1]:.1f} ({r['B_only']}/{r['A_only']})" for f, r in rows.items()))
low = {}
for k, v in X.items():
    for arm in ("a", "b"):
        z = np.load(f"{v[arm]}/per_canary.npz"); e = (z["exact"] == 1) & (z["freq"] <= 8)
        low[v[arm]] = [int(e.sum()), int((e & cont).sum())]
out["low_count_extractions"] = low; out["max_change"] = worst
print(f"natural passages with a 32-token piece in train.bin: {nat.sum()}, with the full 64-token continuation: {cont.sum()} (of {len(nat)})")
print(f"largest change of any extraction rate when they are removed: {100 * worst:.1f} points")
print("extractions at f <= 8 whose continuation occurs in train.bin:", sum(b for a, b in low.values()), "of", sum(a for a, b in low.values()))
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
