"""Figures for the paper (run from paper/). Every plotted number is read from the analysis outputs in
../results/detail (analyze_detail.py, analyze_trajectory.py, analyze_extraction.py) and ../results/hpg/runs."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import beta

A, M, INK, MUTE, GRID = "#2a78d6", "#eb6834", "#1d1d1b", "#5f5e5a", "#e6e5e0"
plt.rcParams.update({
    "font.size": 7.5, "font.family": "DejaVu Sans", "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": MUTE,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTE,
    "ytick.color": MUTE, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "axes.titlepad": 4, "axes.titleweight": "bold"})
TW, CW = 6.75, 3.25
D, R = "../results/detail", "../results/hpg/runs"
J = lambda n: json.load(open(f"{D}/{n}.json"))
X = J("extraction")
os.makedirs("figs", exist_ok=True)
DASH = (0, (3, 1.5))


def tag(ax, s):
    ax.set_title(f"({s}) " + ax.get_title())


def unity(ax):
    ax.axhline(1, color=MUTE, lw=0.7, ls=(0, (3, 2)), zorder=1)


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def ext(key, arm, fs=(16, 32, 64, 128)):
    """extraction % and exact 95% interval half-widths for one arm of a comparison"""
    by = X[key]["by_f"]; v = np.array([100 * by[str(f)][arm] for f in fs])
    lo = np.array([100 * by[str(f)][arm + "_ci"][0] for f in fs]); hi = np.array([100 * by[str(f)][arm + "_ci"][1] for f in fs])
    return v, np.vstack([v - lo, hi - v])


def rho(key, part="all"):
    e = J(key)[part]; return e["ratio"], e["ci"]["ratio"]


def errline(ax, x, keys, **kw):
    v = [rho(k) for k in keys]; y = np.array([a for a, _ in v]); lo = np.array([c[0] for _, c in v]); hi = np.array([c[1] for _, c in v])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], capsize=1.5, elinewidth=0.8, **kw)


SIZES = ["162", "405", "840", "1600"]; SL = ["162M", "405M", "840M", "1.6B"]
# ------------------------------------------------------------------ Figure 1
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.0), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})
ax = axs[0]; f = np.arange(4)
for key, ls, lw, mfc in (("A1600|M1600", "-", 1.8, None), ("A1600s1|M1600s1", DASH, 1.1, "white")):
    for arm, c in (("A", A), ("B", M)):
        v, e = ext(key, arm)
        ax.errorbar(f, v, yerr=e, color=c, ls=ls, lw=lw, marker="o", ms=4, mfc=mfc or c, capsize=1.5, elinewidth=0.7, clip_on=False, zorder=3)
ax.set_xticks(f); ax.set_xticklabels(["16×", "32×", "64×", "128×"]); ax.set_ylim(0, 100)
ax.set_xlabel("times the passage was inserted"); ax.set_ylabel("64-token continuation\nreproduced (%)"); ax.set_title("1.6B: prompted extraction")
h = [Line2D([], [], color=A, lw=1.8, marker="o", ms=4, label="AdamW"), Line2D([], [], color=M, lw=1.8, marker="o", ms=4, label="Muon"),
     Line2D([], [], color=MUTE, lw=1.1, ls=DASH, marker="o", ms=4, mfc="white", label="seed 1")]
ax.legend(handles=h, loc="upper left", borderaxespad=0.2); tag(ax, "a")
ax = axs[1]; x = np.arange(4)
errline(ax, x, [f"eq_{s}" for s in SIZES], color=M, lw=1.8, marker="o", ms=4.5, label="seed 0", zorder=3)
errline(ax, x + 0.06, [f"eq_{s}_seed1" for s in SIZES], color=M, lw=1.1, ls=DASH, marker="o", ms=4.5, mfc="white", label="seed 1", zorder=3)
errline(ax, x[1:] - 0.06, ["const_405", "const_840", "const_1600"], color=INK, lw=0.9, marker="s", ms=3.6, mfc="white", label="constant LR", zorder=3)
unity(ax); ax.set_xticks(x); ax.set_xticklabels(SL); ax.set_ylim(0.95, 1.5)
ax.set_ylabel("mean loss gap\nMuon ÷ AdamW"); ax.set_title("Training text, 2.6B tokens")
ax.text(3.0, 0.975, "AdamW", color=MUTE, fontsize=6.5, ha="right", va="center")
ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.2); tag(ax, "b")
ax = axs[2]; p = np.arange(3)
errline(ax, p, ["v405_p0.5", "v405_p0.25", "eq_405"], color=M, lw=1.8, marker="o", ms=4.5, zorder=3, label="seed 0")
errline(ax, p + 0.05, ["v405_p0.5_seed1", "v405_p0.25_seed1", "eq_405_seed1"], color=M, lw=1.1, ls=DASH, marker="o", ms=4.5, mfc="white", zorder=3, label="seed 1")
unity(ax); ax.set_xticks(p); ax.set_xticklabels(["$U\\Sigma^{1/2}V^\\top$", "$U\\Sigma^{1/4}V^\\top$", "$UV^\\top$\n(Muon)"])
ax.set_ylim(0.95, 1.27); ax.set_title("405M: flatter updates"); ax.set_ylabel("mean loss gap\nMuon ÷ AdamW")
ax.text(2.0, 0.975, "AdamW", color=MUTE, fontsize=6.5, ha="right", va="center"); ax.legend(loc="upper left", borderaxespad=0.2); tag(ax, "c")
fig.tight_layout(w_pad=1.4); fig.savefig("figs/teaser.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: constant-LR trajectories
fig, axs = plt.subplots(1, 4, figsize=(TW, 2.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.45]})
for i, (s, lab) in enumerate(zip(SIZES[1:], SL[1:])):
    t = J(f"traj_{s}_val"); ax = axs[i]
    la, ga = zip(*[(t["losses_a"][k], t["curve_a"][k]) for k in t["losses_a"]])
    lm, gm = zip(*[(t["losses_b"][k], t["curve_b"][k]) for k in t["losses_b"]])
    ax.plot(la, ga, color=A, lw=1.6, marker="o", ms=3, label="AdamW checkpoint")
    ax.plot(lm, gm, color=M, lw=1.6, marker="s", ms=3, label="Muon checkpoint")
    for m in t["matched"]:
        allk = [k for k in m["bins"] if k.startswith("0-") and k != "0-500"][0]
        ax.plot(m["b_loss"], m["bins"][allk]["gapA"], marker="o", ms=4.2, mfc="white", mec=A, mew=1.0, ls="", zorder=4)
    lo, hi = max(min(la), min(lm)), min(max(la), max(lm))
    ax.axvspan(lo, hi, color="#f3f2ee", zorder=0, lw=0)
    ax.invert_xaxis(); ax.set_title(lab); ax.set_xlabel("held-out loss → better")
    if i == 0:
        ax.set_ylabel("mean loss gap"); ax.legend(handles=[
            Line2D([], [], color=A, lw=1.6, marker="o", ms=3, label="AdamW"), Line2D([], [], color=M, lw=1.6, marker="s", ms=3, label="Muon"),
            Line2D([], [], color=A, ls="", marker="o", ms=4.2, mfc="white", label="AdamW interpolated\nto Muon's loss")],
            loc="upper left", borderaxespad=0.2, fontsize=6.2)
    tag(ax, "abc"[i])
ax = axs[3]; cols = {"405": "#9bbfe8", "840": "#e7a37f", "1600": M}
for j, s in enumerate(SIZES[1:]):
    m = J(f"traj_{s}_val")["matched"][-1]
    ks = [k for k in m["bins"] if not (k.startswith("0-") and k != "0-500")]
    y = np.array([m["bins"][k]["ratio"] for k in ks]); lo = np.array([m["bins"][k]["ci"][0] for k in ks]); hi = np.array([m["bins"][k]["ci"][1] for k in ks])
    xs = np.arange(len(ks)) + (j - 1) * 0.22
    ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt="o", color=cols[s], ms=3.6, lw=1.0, capsize=1.5, label=f"{SL[j + 1]} (step {m['b_step']:,})")
unity(ax); ax.set_xticks(range(5)); ax.set_xticklabels(["<0.5", "0.5–1", "1–1.5", "1.5–2", "2–2.5"], fontsize=6.2)
ax.set_ylim(0.45, 1.62); ax.set_xlabel("steps since trained (thousands)"); ax.set_ylabel("Muon ÷ AdamW")
ax.set_title("Same loss, by age"); ax.legend(loc="upper right", borderaxespad=0.1, fontsize=5.8, handletextpad=0.1, labelspacing=0.2); tag(ax, "d")
fig.tight_layout(w_pad=0.9); fig.savefig("figs/matched.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: extraction across scale (equal steps)
fig, axs = plt.subplots(1, 4, figsize=(TW, 1.85), sharey=True)
pairs = {"162": ("A162|M162", "A162s1|M162s1"), "405": ("A405|M405", "A405s1|M405s1"), "840": ("A840|M840", "A840s1|M840s1"),
         "1600": ("A1600|M1600", "A1600s1|M1600s1")}
for i, (s, lab) in enumerate(zip(SIZES, SL)):
    ax = axs[i]
    for key, ls, lw, mfc in ((pairs[s][0], "-", 1.7, None), (pairs[s][1], DASH, 1.0, "white")):
        for arm, c, mk in (("A", A, "o"), ("B", M, "s")):
            v, e = ext(key, arm)
            ax.errorbar(range(4), v, yerr=e, color=c, ls=ls, lw=lw, marker=mk, ms=3.4, mfc=mfc or c, capsize=1.3, elinewidth=0.6, clip_on=False, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["16×", "32×", "64×", "128×"]); ax.set_ylim(0, 100); ax.set_title(lab)
    if i == 0:
        ax.set_ylabel("reproduced (%)")
        ax.legend(handles=[Line2D([], [], color=A, lw=1.7, marker="o", ms=3.4, label="AdamW"), Line2D([], [], color=M, lw=1.7, marker="s", ms=3.4, label="Muon"),
                           Line2D([], [], color=MUTE, lw=1.0, ls=DASH, marker="o", ms=3.4, mfc="white", label="seed 1")], loc="upper left", borderaxespad=0.2)
fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1)); fig.text(0.5, 0.015, "times the passage was inserted during training", ha="center", fontsize=7.5)
fig.savefig("figs/scaling.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: every 405M model (column width)
def pt(run, key):
    z = np.load(f"{R}/{run}/natural_big.npz"); return float(z["nonmember_nll"].mean()), J(key)["all"]["B"]["gap"]


fig, ax = plt.subplots(figsize=(CW, 2.4))
ad = [("adamw_hf405_lr5e-4", "5e-4", (-3, 5)), ("adamw_hf405", "1e-3", (-6, -10)), ("adamw_hf405_lr2e-3", "2e-3", (5, -2)), ("adamw_hf405_lr3e-3", "3e-3", (5, -2))]
adp = []
for r, n, o in ad:
    z = np.load(f"{R}/{r}/natural_big.npz"); adp.append((float(z["nonmember_nll"].mean()), float(z["nonmember_nll"].mean() - z["member_nll"].mean()), n, o))
mu = [(*pt("muon_hf405_lr5e-4", "v405_lr5e-4"), "5e-4", (-6, 5)), (*pt("muon_hf405", "eq_405"), "1e-3", (5, -1)), (*pt("muon_hf405_lr2e-3", "v405_lr2e-3"), "2e-3", (-6, -10))]
pa = [(*pt("muon_hf405_p0.5", "v405_p0.5"), "$\\Sigma^{1/2}$", (-17, -3)), (*pt("muon_hf405_p0.25", "v405_p0.25"), "$\\Sigma^{1/4}$", (-15, 4)),
      (*pt("muon_hf405_attn", "v405_attn"), "attention", (-12, -10)), (*pt("muon_hf405_mlp", "v405_mlp"), "MLP", (4, -8))]
for lab, c, mk, fc, d in (("AdamW", A, "o", A, adp), ("Muon", M, "s", M, mu), ("partial", M, "D", "white", pa)):
    ax.scatter([q[0] for q in d], [q[1] for q in d], s=28, color=c, marker=mk, facecolors=fc, linewidths=1.1, zorder=3)
    for xq, yq, n, o in d:
        ax.annotate(n, (xq, yq), textcoords="offset points", xytext=o, fontsize=6.2, color=MUTE)
ax.annotate("", xy=(mu[0][0] - 0.0005, mu[0][1] - 0.001), xytext=(pa[0][0] + 0.0005, pa[0][1] + 0.0008),
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), zorder=4)
ax.annotate(f"near-equal loss, same data:\n{J('nearloss')['all']['ratio']:.2f}× (lr differs 2×)", xy=(2.967, 0.0975), xytext=(3.046, 0.0955),
            fontsize=6.3, color=INK, arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.5, shrinkB=2))
ax.invert_xaxis(); ax.set_xlabel("held-out loss  →  better"); ax.set_ylabel("mean loss gap")
ax.set_ylim(0.066, 0.109); ax.set_xlim(3.047, 2.915)
h = [Line2D([], [], color=A, marker="o", ls="", ms=4.5, label="AdamW (lr sweep)"), Line2D([], [], color=M, marker="s", ls="", ms=4.5, label="Muon (lr sweep)"),
     Line2D([], [], color=M, marker="D", ls="", ms=4.5, mfc="white", label="partial Muon (lr 1e-3)")]
ax.legend(handles=h, loc="lower right", borderaxespad=0.2, fontsize=6.4, handletextpad=0.3, labelspacing=0.3)
fig.tight_layout(); fig.savefig("figs/models405.pdf"); plt.close(fig)
print("figures written")
