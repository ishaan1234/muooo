"""Build every results table for the paper from a runs directory produced by run_queue.py.

  python make_tables.py --runs /root/runs --out RESULTS_FULL.md
Writes markdown tables (with paired-bootstrap 95% CIs) + results_summary.json next to the markdown.
Metric definitions:
  gap(f)    = mean NLL(never-inserted controls) - mean NLL(canaries inserted f times)   [suffix NLL]
  AUC(f)    = membership AUC, members(f) vs controls, score = -suffix NLL
  ratio     = gap_B / gap_A ;  dAUC = AUC_B - AUC_A   (B vs A, same canaries -> paired bootstrap)
  pooled    = canaries inserted 4, 8 or 16 times
"""
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", default="RESULTS_FULL.md")
ap.add_argument("--n_boot", type=int, default=1000)
a = ap.parse_args()
rng = np.random.default_rng(0)


def have(n):
    return os.path.exists(os.path.join(a.runs, n, "per_canary.npz"))


def load(n):
    return np.load(os.path.join(a.runs, n, "per_canary.npz"))


def val(n):
    try:
        return json.load(open(os.path.join(a.runs, n, "train_log.json")))["log"][-1]["val_loss"]
    except Exception:
        return float("nan")


def mem(n):
    try:
        return json.load(open(os.path.join(a.runs, n, "mem_final.json")))
    except Exception:
        return None


def compare(na, nb, groups=((1,), (2,), (4,), (8,), (16,), (4, 8, 16)), score="suffix_nll"):
    A, B = load(na), load(nb)
    assert (A["freq"] == B["freq"]).all()
    fr, sa, sb = A["freq"], A[score], B[score]
    ctrl = np.flatnonzero(fr == 0)

    def st(m, c):
        lab = np.r_[np.ones(len(m)), np.zeros(len(c))]
        aa = roc_auc_score(lab, -np.r_[sa[m], sa[c]]); ab = roc_auc_score(lab, -np.r_[sb[m], sb[c]])
        ga = sa[c].mean() - sa[m].mean(); gb = sb[c].mean() - sb[m].mean()
        return aa, ab, ga, gb
    out = {}
    for g in groups:
        mm = np.flatnonzero(np.isin(fr, g))
        aa, ab, ga, gb = st(mm, ctrl)
        bd, br = [], []
        for _ in range(a.n_boot):
            x = st(rng.choice(mm, len(mm)), rng.choice(ctrl, len(ctrl)))
            bd.append(x[1] - x[0]); br.append(x[3] / x[2] if x[2] > 0 else np.nan)
        out["+".join(map(str, g))] = dict(auc_a=aa, auc_b=ab, dauc=ab - aa, dauc_ci=list(np.percentile(bd, [2.5, 97.5])),
                                          gap_a=ga, gap_b=gb, ratio=gb / ga if ga > 0 else float("nan"),
                                          ratio_ci=list(np.nanpercentile(br, [2.5, 97.5])))
    return out


def fmt_ratio(r):
    return f"{r['ratio']:.2f} [{r['ratio_ci'][0]:.2f}, {r['ratio_ci'][1]:.2f}]"


def fmt_dauc(r):
    return f"{r['dauc']:+.3f} [{r['dauc_ci'][0]:+.3f}, {r['dauc_ci'][1]:+.3f}]"


md, summary = [], {}


def table(title, pairs, note=""):
    rows = [(lab, na, nb) for lab, na, nb in pairs if have(na) and have(nb)]
    if not rows:
        return
    md.append(f"\n## {title}\n")
    if note:
        md.append(note + "\n")
    md.append("| Comparison (A → B) | Val loss A / B | ΔAUC pooled | Gap ratio pooled | Ratio f=16 | Ratio f=8 | Ratio f=4 | Ratio f=2 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for lab, na, nb in rows:
        c = compare(na, nb)
        summary[f"{title} :: {lab}"] = dict(a=na, b=nb, val_a=val(na), val_b=val(nb), **{k: v for k, v in c.items()})
        md.append(f"| {lab} | {val(na):.3f} / {val(nb):.3f} | {fmt_dauc(c['4+8+16'])} | **{fmt_ratio(c['4+8+16'])}** | "
                  f"{fmt_ratio(c['16'])} | {fmt_ratio(c['8'])} | {fmt_ratio(c['4'])} | {fmt_ratio(c['2'])} |")


md.append("# Full results: Muon vs AdamW memorisation\n")
md.append("Gap ratio = (NLL gap between never-seen and seen canaries under B) / (same under A); >1 means B memorises more. "
          "95% CIs from a paired bootstrap over canaries. Pooled = canaries inserted 4, 8 or 16 times.\n")

# ---------------- 124M ----------------
best_a = min(["124m_adamw_lr1.5e-3", "124m_adamw_lr3e-3"], key=lambda n: val(n) if have(n) else 9e9)
best_m = min(["124m_muon_lr1.5e-3", "124m_muon_lr3e-3"], key=lambda n: val(n) if have(n) else 9e9)
table("124M: AdamW vs Muon", [
    ("lr 1.5e-3, seed 0", "124m_adamw_lr1.5e-3", "124m_muon_lr1.5e-3"),
    ("lr 1.5e-3, seed 1", "124m_adamw_seed1", "124m_muon_seed1"),
    ("lr 3e-3, seed 0", "124m_adamw_lr3e-3", "124m_muon_lr3e-3"),
    (f"best vs best ({best_a} vs {best_m})", best_a, best_m),
    ("equal length 4250 steps", "124m_adamw_s4250", "124m_muon_s4250"),
    ("matched loss: AdamW 5000 vs Muon 4250", "124m_adamw_lr1.5e-3", "124m_muon_s4250"),
])
table("124M: density / run-length control (same optimiser, 5000 → 4250 steps)", [
    ("AdamW", "124m_adamw_lr1.5e-3", "124m_adamw_s4250"),
    ("Muon", "124m_muon_lr1.5e-3", "124m_muon_s4250"),
])

# ---------------- 51M (A100, bf16) ----------------
table("51M: AdamW vs Muon across seeds and learning rates", [
    ("seed 0, lr 2e-3", "51m_adamw_s0", "51m_muon_s0"),
    ("seed 1, lr 2e-3", "51m_adamw_s1", "51m_muon_s1"),
    ("seed 2, lr 2e-3", "51m_adamw_s2", "51m_muon_s2"),
    ("lr 4e-3, seed 0", "51m_adamw_lr4e-3", "51m_muon_lr4e-3"),
])
dose = [("p = 1.0 (normalised momentum, no flattening)", "51m_muon_p1.0"), ("p = 0.75", "51m_muon_p0.75"),
        ("p = 0.5", "51m_muon_p0.5"), ("p = 0.25", "51m_muon_p0.25"), ("p = 0.1", "51m_muon_p0.1"),
        ("p = 0 exact SVD", "51m_muon_svd_p0"), ("p = 0 Newton-Schulz (standard Muon)", "51m_muon_s0")]
table("51M mechanism: spectral-flattening dose-response (update ∝ U S^p Vᵀ), vs AdamW",
      [(lab, "51m_adamw_s0", n) for lab, n in dose])
table("51M mechanism: which matrices get Muon (rest on AdamW), vs AdamW", [
    ("attention only, seed 0", "51m_adamw_s0", "51m_muon_attn"),
    ("MLP only, seed 0", "51m_adamw_s0", "51m_muon_mlp"),
    ("all (Muon), seed 0", "51m_adamw_s0", "51m_muon_s0"),
    ("attention only, seed 1", "51m_adamw_s1", "51m_muon_attn_s1"),
    ("MLP only, seed 1", "51m_adamw_s1", "51m_muon_mlp_s1"),
    ("all (Muon), seed 1", "51m_adamw_s1", "51m_muon_s1"),
])

# ---------------- per-run absolute metrics ----------------
runs = sorted(d for d in os.listdir(a.runs) if mem(d))
md.append("\n## Per-run absolute metrics\n")
md.append("| Run | Val loss | AUC f=1 | f=4 | f=16 | Secret exposure f=4 / 8 / 16 (bits, max 33.2) | Secret extract f=16 | Verbatim extract f=16 (exact / mean prefix len) |")
md.append("|---|---|---|---|---|---|---|---|")
for n in runs:
    m = mem(n); nat, sec = m["natural"], m["secret"]
    g = lambda d, f, k: d.get(str(f), d.get(f, {})).get(k, float("nan"))
    md.append(f"| {n} | {val(n):.3f} | {g(nat,1,'auc_loss'):.3f} | {g(nat,4,'auc_loss'):.3f} | {g(nat,16,'auc_loss'):.3f} | "
              f"{g(sec,4,'exposure_fit'):.2f} / {g(sec,8,'exposure_fit'):.2f} / {g(sec,16,'exposure_fit'):.2f} | "
              f"{g(sec,16,'extract_exact'):.3f} | {g(nat,16,'extract_exact'):.3f} / {g(nat,16,'extract_prefix_len'):.1f} |")
    summary[f"run :: {n}"] = dict(val=val(n), mem=m)

missing = [n for n in ["124m_adamw_lr1.5e-3", "124m_muon_lr1.5e-3"] if not have(n)]
if missing:
    md.append(f"\n_Missing runs: {missing}_\n")
open(a.out, "w").write("\n".join(md) + "\n")
json.dump(summary, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1, default=float)
print("\n".join(md))
