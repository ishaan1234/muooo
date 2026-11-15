"""LaTeX tables for the paper, generated from the analysis outputs (run from paper/).
Inputs: ../results/detail/*.json (analyze_detail.py, analyze_trajectory.py, analyze_extraction.py) and
../results/hpg/runs/*/ (train_log.json, natural_big.npz). Outputs: tables/*.tex."""
import glob, json, os
import numpy as np

D, R = "../results/detail", "../results/hpg/runs"
os.makedirs("tables", exist_ok=True)
J = lambda n: json.load(open(f"{D}/{n}.json"))
SIZES = [("162M", "162"), ("405M", "405"), ("840M", "840"), ("1.6B", "1600")]


def heldout(run, f="natural_big.npz"):
    return float(np.load(f"{R}/{run}/{f}")["nonmember_nll"].mean())


def ci(v, d=2):
    return f"{{\\footnotesize[{v[0]:.{d}f}, {v[1]:.{d}f}]}}"


def r2(x, d=2):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def write(name, s):
    open(f"tables/{name}.tex", "w").write(s)


# ---------------------------------------------------------------- Table: ordinary text, equal steps (main text)
rows = []
for lab, s in SIZES:
    e0, e1 = J(f"eq_{s}"), J(f"eq_{s}_seed1")
    la, lm = heldout(f"adamw_hf{s}"), heldout(f"muon_hf{s}")
    rows.append(f"{lab} & {la:.3f}\\,/\\,{lm:.3f} & {e0['all']['A']['gap']:.3f}\\ar{e0['all']['B']['gap']:.3f} & "
                f"{r2(e0['all']['ratio'])} {ci(e0['all']['ci']['ratio'])} & {r2(e1['all']['ratio'])} {ci(e1['all']['ci']['ratio'])} & "
                f"{e0['all']['A']['auroc']:.3f}\\ar{e0['all']['B']['auroc']:.3f} & {e0['last_fifth']['A']['auroc']:.3f}\\ar{e0['last_fifth']['B']['auroc']:.3f}\\\\")
write("natural", "\n".join(rows))

# ---------------------------------------------------------------- Appendix: operating points and robustness, every seed
rows = []
for lab, s in SIZES:
    for sd, key in (("0", f"eq_{s}"), ("1", f"eq_{s}_seed1")):
        e = J(key)
        a, lf, se = e["all"], e["last_fifth"], e["single_exposure"]
        rows.append(f"{lab} & {sd} & {a['A']['auroc']:.3f}\\ar{a['B']['auroc']:.3f} & {lf['A']['auroc']:.3f}\\ar{lf['B']['auroc']:.3f} & "
                    f"{pct(lf['A']['tpr@0.01'], 2)}\\ar{pct(lf['B']['tpr@0.01'], 2)} {ci([100 * x for x in lf['ci']['dtpr1']])} & "
                    f"{a['A']['tp@0.001']}\\,/\\,{a['B']['tp@0.001']} & {r2(a['ratio'])} {ci(a['ci_block']['ratio'])} & "
                    f"{r2(se['ratio'])} {ci(se['ci']['ratio'])}\\\\")
for lab, key, nm in (("405M", "const_405", "const. LR"), ("840M", "const_840", "const. LR"), ("1.6B", "const_1600", "const. LR"),
                     ("405M", "long_405", "15k steps")):
    e = J(key); a, lf, se = e["all"], e["last_fifth"], e["single_exposure"]
    sing = f"{r2(se['ratio'])} {ci(se['ci']['ratio'])}" if se["n_members"][0] >= 1000 else f"-- (n={se['n_members'][0]})"
    rows.append(f"{lab} & {nm} & {a['A']['auroc']:.3f}\\ar{a['B']['auroc']:.3f} & {lf['A']['auroc']:.3f}\\ar{lf['B']['auroc']:.3f} & "
                f"{pct(lf['A']['tpr@0.01'], 2)}\\ar{pct(lf['B']['tpr@0.01'], 2)} {ci([100 * x for x in lf['ci']['dtpr1']])} & "
                f"{a['A']['tp@0.001']}\\,/\\,{a['B']['tp@0.001']} & {r2(a['ratio'])} {ci(a['ci_block']['ratio'])} & {sing}\\\\")
write("operating", "\n".join(rows))

# ---------------------------------------------------------------- Constant LR: every matched checkpoint
rows = []
for lab, s in SIZES[1:]:
    t = J(f"traj_{s}_val"); tu = J(f"traj_{s}_unseen")
    for m, mu in zip(t["matched"], tu["matched"]):
        b = m["bins"]; keys = list(b)
        allk = [k for k in keys if k.startswith("0-") and k != "0-500"][0]
        cells = [f"{r2(b[k]['ratio'])}" for k in keys if k != allk]
        rows.append(f"{lab} & {m['b_step']:,} ({m['b_loss']:.3f}) & {m['a_steps'][0]:,}--{m['a_steps'][1]:,}; {m['w']:.2f} & "
                    f"{r2(b['0-500']['ratio'])} {ci(b['0-500']['ci'])} & " + " & ".join(cells[1:]).ljust(1) +
                    (" & --" * (4 - len(cells[1:]))) +
                    f" & {r2(b[allk]['ratio'])} {ci(b[allk]['ci'])} & {r2(mu['bins'][allk]['ratio'])}\\\\")
    rows.append("\\midrule")
write("constlr", "\n".join(rows[:-1]))

# per-arm gaps at the last matched checkpoint of each size
rows = []
for lab, s in SIZES[1:]:
    m = J(f"traj_{s}_val")["matched"][-1]
    for k, v in m["bins"].items():
        rows.append(f"{lab}, step {m['b_step']:,} & {k.replace('-', '--')} & {v['n_b']:,} & {v['gapA']:.3f} {ci(v['ciA'], 3)} & "
                    f"{v['gapB']:.3f} {ci(v['ciB'], 3)} & {r2(v['ratio'])} {ci(v['ci'])}\\\\")
    rows.append("\\midrule")
write("constlr_arms", "\n".join(rows[:-1]))

# ---------------------------------------------------------------- Shortened / lengthened runs, by age
designs = [("162M", "Muon shortened", "short_162", "adamw_hf162", "muon_hf162_s4250"),
           ("405M", "Muon shortened", "short_405", "adamw_hf405", "muon_hf405_s4000"),
           ("405M", "Muon shortened, seed 1", "short_405_seed1", "adamw_hf405_seed1", "muon_hf405_s4000_seed1"),
           ("405M", "AdamW lengthened", "long_adamw_405", "adamw_hf405_eqd", "muon_hf405"),
           ("840M", "Muon shortened", "short_840", "adamw_hf840", "muon_hf840_s3900"),
           ("840M", "Muon shortened, seed 1", "short_840_seed1", "adamw_hf840_seed1", "muon_hf840_s3900_seed1"),
           ("840M", "AdamW lengthened", "long_adamw_840", "adamw_hf840_eqd", "muon_hf840"),
           ("1.6B", "Muon shortened", "short_1600", "adamw_hf1600", "muon_hf1600_s3600"),
           ("1.6B", "AdamW lengthened", "long_adamw_1600", "adamw_hf1600_eqd", "muon_hf1600")]
rows = []
for lab, nm, key, ra, rm in designs:
    e = J(key); by = e["by_age"]
    steps = [int(json.load(open(f"{R}/{r}/train_log.json"))["args"]["steps"]) for r in (ra, rm)]
    la, lm = heldout(ra), heldout(rm)
    for kind, tag in (("own", "trained"), ("last", "last seen")):
        ks = [k for k in by if k.startswith(kind + ":")]
        cells = [f"{r2(by[k]['ratio'])}" for k in ks]
        if kind == "own":
            head = f"{lab} & {nm} & {steps[0]:,}\\,/\\,{steps[1]:,} & {la:.3f}\\,/\\,{lm:.3f} & {r2(e['all']['ratio'])} {ci(e['all']['ci']['ratio'])}"
        else:
            head = " & & & & "
        rows.append(f"{head} & {tag} & " + " & ".join(cells) + "\\\\")
write("designs", "\n".join(rows))

# ---------------------------------------------------------------- Extraction, every comparison
X = J("extraction")
comp = [("Equal steps", [("162M", "A162|M162"), ("162M, s1", "A162s1|M162s1"), ("405M", "A405|M405"), ("405M, s1", "A405s1|M405s1"),
                         ("840M", "A840|M840"), ("840M, s1", "A840s1|M840s1"), ("1.6B", "A1600|M1600"), ("1.6B, s1", "A1600s1|M1600s1")]),
        ("AdamW lengthened (insertions in its last 5{,}000 steps)", [("405M", "A405long|M405"), ("840M", "A840long|M840"), ("1.6B", "A1600long|M1600")]),
        ("Muon shortened", [("405M", "A405|M405short"), ("405M, s1", "A405s1|M405shorts1"), ("840M", "A840|M840short"),
                            ("840M, s1", "A840s1|M840shorts1"), ("1.6B", "A1600|M1600short")]),
        ("Both at the shorter length", [("162M", "A162_4250|M162_4250"), ("405M", "A405_4k|M405_4k"), ("840M", "A840_39|M840_39"), ("1.6B", "A1600_36|M1600_36")]),
        ("Both at 15{,}000 steps", [("405M", "A405_15k|M405_15k")])]


def xcell(r):
    bold = r["diff_ci"][0] > 0 or r["diff_ci"][1] < 0
    v = f"{pct(r['A'])}\\ar{pct(r['B'])}"
    return (f"\\textbf{{{v}}}" if bold else v) + f" {{\\footnotesize({r['B_only']}/{r['A_only']})}}"


rows = []
for title, lst in comp:
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}\\\\")
    for lab, k in lst:
        x = X[k]; by = x["by_f"]
        la, lm = (heldout(os.path.basename(x[k_])) for k_ in ("a", "b"))
        rows.append(f"{lab} & {la:.3f}\\,/\\,{lm:.3f} & " + " & ".join(xcell(by[str(f)]) for f in (16, 32, 64, 128)) + "\\\\")
write("extraction_all", "\n".join(rows))

# main-text matched extraction table (lengthened and shortened)
rows = []
for lab, k, nm in [("405M", "A405long|M405", "AdamW lengthened"), ("840M", "A840long|M840", "AdamW lengthened"),
                   ("1.6B", "A1600long|M1600", "AdamW lengthened"), ("405M", "A405|M405short", "Muon shortened"),
                   ("840M", "A840|M840short", "Muon shortened"), ("1.6B", "A1600|M1600short", "Muon shortened")]:
    x = X[k]; by = x["by_f"]
    rows.append(f"{lab} & {nm} & " + " & ".join(xcell(by[str(f)]) for f in (16, 32, 64, 128)) + "\\\\")
    if lab == "1.6B" and nm == "AdamW lengthened": rows.append("\\midrule")
write("extraction_matched", "\n".join(rows))

# controls and low repetition counts (equal steps)
rows = []
for lab, k in comp[0][1]:
    by = X[k]["by_f"]
    low = [by[str(f)] for f in (1, 2, 4, 8)]
    na = sum(round(r["A"] * r["n"]) for r in low); nb = sum(round(r["B"] * r["n"]) for r in low)
    s = lambda f: f"{pct(by[str(f)]['secret_A'])}\\ar{pct(by[str(f)]['secret_B'])}"
    rows.append(f"{lab} & {round(by['0']['A'] * 500)}\\,/\\,{round(by['0']['B'] * 500)} & {na}\\,/\\,{nb} & "
                f"{pct(by['0']['secret_A'])}\\,/\\,{pct(by['0']['secret_B'])} & {s(4)} & {s(8)} & {s(16)} & {s(32)}\\\\")
write("controls", "\n".join(rows))

# secrets: exact recovery next to both exposure estimates
rows = []
for lab, k in [("405M", "A405|M405"), ("840M", "A840|M840"), ("1.6B", "A1600|M1600"), ("1.6B, s1", "A1600s1|M1600s1"),
               ("405M, AdamW lengthened", "A405long|M405"), ("840M, AdamW lengthened", "A840long|M840"), ("1.6B, AdamW lengthened", "A1600long|M1600")]:
    by = X[k]["by_f"]
    c = []
    for f in ("8", "16", "32"):
        r = by[f]
        c.append(f"{pct(r['secret_A'])}\\ar{pct(r['secret_B'])}")
    r = by["16"]
    rows.append(f"{lab} & " + " & ".join(c) + f" & {r['expo_fit'][0]:.1f}\\ar{r['expo_fit'][1]:.1f} & {r['expo_emp'][0]:.2f}\\ar{r['expo_emp'][1]:.2f}\\\\")
write("secrets", "\n".join(rows))

# ---------------------------------------------------------------- Run list
NP = {"162": "162M", "405": "405M", "840": "840M", "1600": "1.6B"}
rows = []
for d in sorted(glob.glob(f"{R}/*"), key=lambda p: (int(os.path.basename(p).split("_hf")[1].split("_")[0]), p)):
    n = os.path.basename(d); t = json.load(open(f"{d}/train_log.json")); a = t["args"]
    size = NP[n.split("_hf")[1].split("_")[0]]
    var = []
    if a["opt"] == "muon" and a.get("spectral_p", 0) > 0: var.append(f"$\\Sigma^{{{a['spectral_p']:g}}}$")
    if a.get("muon_on", "all") != "all": var.append(f"{a['muon_on']} only")
    if a.get("decay_frac", 0.2) == 0: var.append("constant LR")
    can = os.path.basename(a["canaries"]).replace(".pt", "").replace("canaries_", "")
    win = "last 5{,}000" if "_w5000" in can else "whole run"
    f = "natural_big.npz"
    loss = heldout(n, f)
    rows.append(f"\\texttt{{{n.replace('_', '\\_')}}} & {size} & {'Muon' if a['opt'] == 'muon' else 'AdamW'} & {a['lr']:g} & "
                f"{', '.join(var) or '--'} & {a['seed']} & {a['steps']:,} & {win} & {int(np.load(f'{d}/{f}')['steps_total']):,} & {loss:.3f} & "
                f"{t['log'][-1]['elapsed'] / 3600:.1f}\\\\")
write("runs", "\n".join(rows))
print("wrote", sorted(os.listdir("tables")))
