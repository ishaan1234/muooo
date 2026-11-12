"""Figures for the paper. Numbers are taken from docs/RESULTS.md (computed by analyze_pair.py / analyze_extraction.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A, M, INK, MUTE, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e3e2dd"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": MUTE, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.labelcolor": INK, "axes.titlesize": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "axes.axisbelow": True, "pdf.fonttype": 42})
F = [16, 32, 64, 128]

def lines(ax, a, m, title, legend=False, ylabel=False):
    ax.plot(range(4), a, color=A, lw=2, marker="o", ms=5, label="AdamW", clip_on=False)
    ax.plot(range(4), m, color=M, lw=2, marker="s", ms=5, label="Muon", clip_on=False)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{f}×" for f in F]); ax.set_ylim(0, 100); ax.set_title(title)
    if ylabel: ax.set_ylabel("passages reproduced\nword for word (%)")
    if legend: ax.figure.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.0), handlelength=1.6, borderaxespad=0)

# Fig 1: equal steps scaling
sc = {"162M": ([0, 0, 0, 0.6], [0, 0, 9.8, 51.8]), "405M": ([0, 0, 5.2, 33.2], [0, 14.0, 55.2, 81.4]),
      "840M": ([0, 3.6, 32.2, 75.2], [3.4, 36.8, 77.2, 92.6]), "1.6B": ([0, 10.6, 43.6, 81.2], [10.6, 48.6, 81.4, 94.8])}
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
for i, (k, (a, m)) in enumerate(sc.items()): lines(axs[i], a, m, k, legend=i == 0, ylabel=i == 0)
fig.supxlabel("times the passage appeared in training", fontsize=8.5, y=0.04); fig.tight_layout(w_pad=0.6, rect=(0, 0.02, 1, 0.93)); fig.savefig("figs/scaling.pdf"); plt.close(fig)

# Fig 2: matched loss extraction + MIA ratios
ml = {"405M": ([0, 0, 5.2, 33.2], [2.0, 48.4, 85.4, 96.4]), "840M": ([0, 3.6, 32.2, 75.2], [1.8, 30.2, 61.4, 85.4]),
      "1.6B": ([0, 10.6, 43.6, 81.2], [8.8, 35.6, 67.8, 88.2])}
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
for i, (k, (a, m)) in enumerate(ml.items()):
    lines(axs[i], a, m, f"{k}, same loss", legend=i == 0, ylabel=i == 0)
    if i: axs[i].set_yticklabels([])
ax = axs[3]; sizes = ["405M", "840M", "1.6B"]
mat = [(1.67, 1.57, 1.79), (1.50, 1.43, 1.57), (1.48, 1.42, 1.54)]
eq = [(1.17, 1.13, 1.21), (1.35, 1.30, 1.40), (1.18, 1.15, 1.21)]
for j, (d, c, lab, off) in enumerate([(mat, INK, "same loss", -0.13), (eq, "#8a8983", "same steps", 0.13)]):
    x = [i + off for i in range(3)]
    ax.errorbar(x, [v[0] for v in d], yerr=[[v[0] - v[1] for v in d], [v[2] - v[0] for v in d]], fmt="o" if j == 0 else "D",
                color=c, ms=5, lw=1.4, capsize=2.5, label=lab)
ax.axhline(1, color=MUTE, lw=0.8, ls=(0, (3, 2))); ax.set_xticks(range(3)); ax.set_xticklabels(sizes)
ax.set_ylim(0.9, 1.9); ax.set_title("membership signal,\nMuon ÷ AdamW"); ax.legend(loc="upper right", handletextpad=0.2, fontsize=7.5)
ax.text(2.45, 1.005, "no difference", ha="right", va="bottom", color=MUTE, fontsize=7)
fig.text(0.37, 0.03, "times the passage appeared in training", ha="center", fontsize=8.5); fig.tight_layout(w_pad=0.5, rect=(0, 0.05, 1, 0.93)); fig.savefig("figs/matched.pdf"); plt.close(fig)

# Fig 3: mechanism (70M)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
ax = axs[0]; p = [1, 2, 3, 4]; lab = ["$S^{0.5}$", "$S^{0.25}$", "$S^{0.1}$", "$S^{0}$\n(Muon)"]
r = [(1.03, None), (1.09, None), (1.13, None), (1.14, None)]
ax.plot(p, [v[0] for v in r], color=M, lw=2, marker="s", ms=5, clip_on=False); ax.axhline(1, color=A, lw=1.4)
ax.text(1.0, 1.004, "AdamW", color=INK, fontsize=7.5, va="bottom")
ax.set_xticks(p); ax.set_xticklabels(lab); ax.set_ylim(0.98, 1.18); ax.set_ylabel("membership signal ÷ AdamW")
ax.set_title("flatter update → more leakage"); ax.set_xlabel("update spectrum (flatter →)")
ax = axs[1]; names = ["AdamW", "$S^{0.5}$", "$S^{0.25}$", "Muon"]; v = [8.6, 6.0, 23.0, 60.8]
b = ax.bar(range(4), v, width=0.62, color=[A, M, M, M]); ax.set_xticks(range(4)); ax.set_xticklabels(names)
for i, x in enumerate(v): ax.text(i, x + 1.5, f"{x:g}", ha="center", color=INK, fontsize=7.5)
ax.set_ylim(0, 75); ax.set_ylabel("reproduced, seen 64× (%)"); ax.set_title("verbatim extraction"); ax.grid(axis="x", visible=False)
ax = axs[2]; names = ["AdamW", "MLP\nonly", "attention\nonly", "both\n(Muon)"]; v = [8.6, 17.0, 19.2, 60.8]
ax.bar(range(4), v, width=0.62, color=[A, M, M, M]); ax.set_xticks(range(4)); ax.set_xticklabels(names)
for i, x in enumerate(v): ax.text(i, x + 1.5, f"{x:g}", ha="center", color=INK, fontsize=7.5)
ax.tick_params(axis="x", labelsize=7); ax.set_ylim(0, 75); ax.set_title("where Muon is applied"); ax.grid(axis="x", visible=False)
fig.tight_layout(w_pad=0.8); fig.savefig("figs/mechanism.pdf"); plt.close(fig)

# Fig 4: learning-rate sweep (405M) + density
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
ad = [("5e-4", 2.989, 0.398, (4, 6)), ("1e-3", 2.951, 0.432, (-22, 5)), ("2e-3", 2.964, 0.398, (-4, -11)), ("3e-3", 3.003, 0.343, (5, -3))]
mu = [("5e-4", 2.939, 0.526, (5, -3)), ("1e-3", 2.906, 0.543, (5, -3)), ("2e-3", 2.895, 0.508, (-4, -11))]
for d, c, mk, lab in [(ad, A, "o", "AdamW"), (mu, M, "s", "Muon")]:
    ax.scatter([x[1] for x in d], [x[2] for x in d], s=34, color=c, marker=mk, label=lab, zorder=3)
    for n, x, y, o in d: ax.annotate("lr " + n, (x, y), textcoords="offset points", xytext=o, fontsize=7, color=MUTE)
ax.set_xlabel("validation loss (lower is better)"); ax.set_ylabel("membership signal\n(loss gap, seen 4–16×)")
ax.set_title("405M: every learning rate"); ax.legend(loc="lower left"); ax.set_ylim(0.3, 0.6); ax.set_xlim(2.88, 3.02)
ax = axs[1]; sizes = ["405M", "840M", "1.6B"]; aw = [(1.42, 1.36, 1.50), (1.11, 1.08, 1.14), (1.25, 1.22, 1.29)]
ax.errorbar([-0.18, 0.82, 1.82], [v[0] for v in aw], yerr=[[v[0] - v[1] for v in aw], [v[2] - v[0] for v in aw]], fmt="o", color=A, ms=5, lw=1.4, capsize=2.5, label="AdamW")
ax.errorbar([0.18, 1.18, 2.18], [1.33, 1.04, 0.98], yerr=[[0.06, 0.03, 0.02], [0.06, 0.02, 0.03]], fmt="s", color=M, ms=5, lw=1.4, capsize=2.5, label="Muon")
ax.axhline(1, color=MUTE, lw=0.8, ls=(0, (3, 2))); ax.set_xticks(range(3)); ax.set_xticklabels(sizes); ax.set_ylim(0.9, 1.6); ax.set_xlim(-0.4, 2.6)
ax.set_title("effect of packing repeats closer"); ax.set_ylabel("membership signal,\nshort run ÷ full run"); ax.legend(loc="upper right")
fig.tight_layout(w_pad=1.0); fig.savefig("figs/controls.pdf"); plt.close(fig)
