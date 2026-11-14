"""Figures for the ICML paper. Every number is computed by the analysis scripts from results/hpg
(analyze_natural.py, analyze_trajectory.py, analyze_extraction.py, analyze_pair.py); see docs/RESULTS.md."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
os.makedirs("figs", exist_ok=True)


def tag(ax, s):
    ax.set_title(f"({s}) " + ax.get_title())


def unity(ax, lo, hi):
    ax.axhline(1, color=MUTE, lw=0.7, ls=(0, (3, 2)), zorder=1)


# ------------------------------------------------------------------ Figure 1 (teaser)
fig, axs = plt.subplots(1, 3, figsize=(TW, 1.95), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})
ax = axs[0]; x = [0, 1, 2, 3]
ax.plot(x, [1.08, 1.21, 1.29, 1.43], color=M, lw=2, marker="o", ms=4.5, label="seed 0", zorder=3)
ax.plot(x, [1.10, 1.22, 1.30, 1.40], color=M, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=4.5, mfc="white", label="seed 1", zorder=3)
ax.plot([1, 2, 3], [1.19, 1.27, 1.40], color=INK, lw=1, marker="s", ms=3.6, mfc="white", label="constant LR", zorder=3)
unity(ax, -.3, 3.3); ax.set_xticks(x); ax.set_xticklabels(["162M", "405M", "840M", "1.6B"]); ax.set_ylim(0.95, 1.5)
ax.set_ylabel("membership signal\nMuon ÷ AdamW"); ax.set_title("Leakage grows with scale")
ax.text(3.0, 0.975, "AdamW", color=MUTE, fontsize=6.5, ha="right", va="center")
ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.2); tag(ax, "a")
ax = axs[1]; f = [0, 1, 2, 3]
for vals, c, ls, mfc, lab in [([0, 10.6, 43.6, 81.2], A, "-", A, "AdamW"), ([0, 6.0, 25.0, 64.4], A, (0, (3, 1.5)), "white", None),
                              ([10.6, 48.6, 81.4, 94.8], M, "-", M, "Muon"), ([11.4, 53.8, 85.6, 97.0], M, (0, (3, 1.5)), "white", None)]:
    ax.plot(f, vals, color=c, ls=ls, lw=2 if ls == "-" else 1.2, marker="o", ms=4.5, mfc=mfc, label=lab, clip_on=False, zorder=3)
ax.set_xticks(f); ax.set_xticklabels(["16×", "32×", "64×", "128×"]); ax.set_ylim(0, 100)
ax.set_xlabel("times the passage was seen"); ax.set_ylabel("reproduced verbatim (%)"); ax.set_title("1.6B: Muon regurgitates")
h = [Line2D([], [], color=A, lw=2, marker="o", ms=4, label="AdamW"), Line2D([], [], color=M, lw=2, marker="o", ms=4, label="Muon"),
     Line2D([], [], color=MUTE, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=4, mfc="white", label="seed 1")]
ax.legend(handles=h, loc="upper left", borderaxespad=0.2); tag(ax, "b")
ax = axs[2]; p = [0, 1, 2]
ax.plot(p, [1.07, 1.14, 1.21], color=M, lw=2, marker="o", ms=4.5, zorder=3, label="seed 0")
ax.plot(p, [1.06, 1.15, 1.22], color=M, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=4.5, mfc="white", zorder=3, label="seed 1")
unity(ax, -.3, 2.3); ax.set_xticks(p); ax.set_xticklabels(["$U\\Sigma^{1/2}V^\\top$", "$U\\Sigma^{1/4}V^\\top$", "$UV^\\top$\n(Muon)"])
ax.set_ylim(0.95, 1.27); ax.set_title("Flatter updates leak more"); ax.set_ylabel("Muon ÷ AdamW (405M)")
ax.text(2.0, 0.975, "AdamW", color=MUTE, fontsize=6.5, ha="right", va="center"); ax.legend(loc="upper left", borderaxespad=0.2); tag(ax, "c")
fig.tight_layout(w_pad=1.6); fig.savefig("figs/teaser.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: equal quality (constant-LR trajectories)
traj = {
    "405M": ([3.2293, 3.1891, 3.1512, 3.1241, 3.1028, 3.0834, 3.0681, 3.0537, 3.0427], [0.0753, 0.0780, 0.0913, 0.0938, 0.0995, 0.1031, 0.1075, 0.1070, 0.1091],
             [3.1559, 3.1204, 3.0904, 3.0670, 3.0478, 3.0315, 3.0179, 3.0046, 2.9952], [0.0956, 0.1008, 0.1120, 0.1127, 0.1193, 0.1223, 0.1283, 0.1257, 0.1298]),
    "840M": ([3.1681, 3.1190, 3.0810, 3.0514, 3.0273, 3.0073, 2.9879, 2.9734, 2.9594], [0.0913, 0.1010, 0.1144, 0.1213, 0.1295, 0.1348, 0.1412, 0.1423, 0.1464],
             [3.0789, 3.0395, 3.0070, 2.9845, 2.9635, 2.9451, 2.9303, 2.9180, 2.9070], [0.1274, 0.1352, 0.1502, 0.1576, 0.1660, 0.1707, 0.1794, 0.1827, 0.1876]),
    "1.6B": ([3.2302, 3.1535, 3.0967, 3.0535, 3.0216, 2.9932, 2.9696], [0.0964, 0.1252, 0.1395, 0.1579, 0.1657, 0.1774, 0.1849],
             [3.0879, 3.0319, 2.9882, 2.9569, 2.9305, 2.9089, 2.8909], [0.1550, 0.1907, 0.2018, 0.2271, 0.2361, 0.2510, 0.2588])}
fig, axs = plt.subplots(1, 4, figsize=(TW, 1.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
for i, (k, (la, ga, lm, gm)) in enumerate(traj.items()):
    ax = axs[i]
    ax.plot(la, ga, color=A, lw=1.8, marker="o", ms=3, label="AdamW")
    ax.plot(lm, gm, color=M, lw=1.8, marker="s", ms=3, label="Muon")
    lo, hi = max(min(la), min(lm)), min(max(la), max(lm))
    ax.axvspan(lo, hi, color="#f3f2ee", zorder=0, lw=0)
    ax.invert_xaxis(); ax.set_title(k); ax.set_xlabel("held-out loss  →  better")
    if i == 0:
        ax.set_ylabel("membership signal (gap)"); ax.legend(loc="upper left", borderaxespad=0.2)
        ax.text(0.97, 0.05, "shaded: same\nloss reached\nby both", transform=ax.transAxes, fontsize=6, color=MUTE, ha="right", va="bottom")
    tag(ax, "abc"[i])
ax = axs[3]; bins = ["0–500", "500–1k", "1k–2k", "2k–2.5k"]
data = [("405M", "#9bbfe8", [(1.12, 1.07, 1.17), (1.21, 1.12, 1.33), (1.07, 0.99, 1.17), (0.96, 0.81, 1.13)], -0.22),
        ("840M", "#e7a37f", [(1.19, 1.14, 1.23), (1.23, 1.16, 1.31), (1.09, 1.03, 1.16), (1.01, 0.89, 1.14)], 0.0),
        ("1.6B", M, [(1.25, 1.21, 1.29), (1.09, 1.03, 1.16), (1.01, 0.94, 1.07)], 0.22)]
for lab, c, d, off in data:
    xs = [j + off for j in range(len(d))]
    ax.errorbar(xs, [v[0] for v in d], yerr=[[v[0] - v[1] for v in d], [v[2] - v[0] for v in d]], fmt="o", color=c, ms=3.8, lw=1.1, capsize=1.6, label=lab)
unity(ax, -.5, 3.5); ax.set_xticks(range(4)); ax.set_xticklabels(bins, fontsize=6.5); ax.set_ylim(0.68, 1.36)
ax.set_xlabel("steps since the text was seen"); ax.set_ylabel("Muon ÷ AdamW"); ax.set_title("Same loss, by age")
ax.legend(loc="lower left", borderaxespad=0.2, ncol=3, columnspacing=0.6, handletextpad=0.1); tag(ax, "d")
fig.tight_layout(w_pad=1.3); fig.savefig("figs/matched.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: verbatim extraction across scale
sc = {"162M": ([0, 0, 0, 0.6], [0, 0, 9.8, 51.8]), "405M": ([0, 0, 5.2, 33.2], [0, 14.0, 55.2, 81.4]),
      "840M": ([0, 3.6, 32.2, 75.2], [3.4, 36.8, 77.2, 92.6]), "1.6B": ([0, 10.6, 43.6, 81.2], [10.6, 48.6, 81.4, 94.8])}
fig, axs = plt.subplots(1, 4, figsize=(TW, 1.75), sharey=True)
for i, (k, (a, m)) in enumerate(sc.items()):
    ax = axs[i]
    ax.fill_between(range(4), a, m, color=M, alpha=0.12, lw=0, zorder=1)
    ax.plot(range(4), a, color=A, lw=1.8, marker="o", ms=3.6, label="AdamW", clip_on=False, zorder=3)
    ax.plot(range(4), m, color=M, lw=1.8, marker="s", ms=3.6, label="Muon", clip_on=False, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["16×", "32×", "64×", "128×"]); ax.set_ylim(0, 100); ax.set_title(k)
    if i == 0:
        ax.set_ylabel("reproduced verbatim (%)"); ax.legend(loc="upper left", borderaxespad=0.2)
fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1)); fig.text(0.5, 0.015, "times the passage appeared in training", ha="center", fontsize=7.5); fig.savefig("figs/scaling.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure: every 405M model (column width)
fig, ax = plt.subplots(figsize=(CW, 2.4))
pts = [("AdamW", A, "o", A, [(3.017, 0.0846, "5e-4", (-3, 5)), (2.985, 0.0864, "1e-3", (-6, -10)), (3.003, 0.0781, "2e-3", (5, -2)), (3.038, 0.0700, "3e-3", (5, -2))]),
       ("Muon", M, "s", M, [(2.964, 0.1026, "5e-4", (-6, 5)), (2.931, 0.1043, "1e-3", (5, -1)), (2.924, 0.0990, "2e-3", (-6, -10))]),
       ("partial Muon", M, "D", "white", [(2.970, 0.0923, "$\\Sigma^{1/2}$", (-17, -3)), (2.949, 0.0986, "$\\Sigma^{1/4}$", (-15, 4)),
                                         (2.962, 0.0898, "attention", (-12, -10)), (2.944, 0.0964, "MLP", (4, -8))])]
for lab, c, mk, fc, d in pts:
    ax.scatter([x[0] for x in d], [x[1] for x in d], s=28, color=c, marker=mk, facecolors=fc, linewidths=1.1, label=lab, zorder=3)
    for x, y, n, o in d:
        ax.annotate(n, (x, y), textcoords="offset points", xytext=o, fontsize=6.2, color=MUTE)
ax.annotate("", xy=(2.9645, 0.1016), xytext=(2.9695, 0.0931), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), zorder=4)
ax.annotate("same loss, same data:\nfully flat update leaks 1.11×", xy=(2.967, 0.0975), xytext=(3.043, 0.1005), fontsize=6.4, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.5, shrinkB=2))
ax.invert_xaxis(); ax.set_xlabel("held-out loss  →  better"); ax.set_ylabel("membership signal (gap)")
ax.set_ylim(0.066, 0.109); ax.set_xlim(3.047, 2.915)
h = [Line2D([], [], color=A, marker="o", ls="", ms=4.5, label="AdamW (lr sweep)"), Line2D([], [], color=M, marker="s", ls="", ms=4.5, label="Muon (lr sweep)"),
     Line2D([], [], color=M, marker="D", ls="", ms=4.5, mfc="white", label="partial Muon (lr 1e-3)")]
ax.legend(handles=h, loc="lower right", borderaxespad=0.2, fontsize=6.4, handletextpad=0.3, labelspacing=0.3)
fig.tight_layout(); fig.savefig("figs/models405.pdf"); plt.close(fig)
