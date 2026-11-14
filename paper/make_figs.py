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
    lines(axs[i], a, m, f"{k}, Muon shortened", legend=i == 0, ylabel=i == 0)
    if i: axs[i].set_yticklabels([])
ax = axs[3]; sizes = ["405M", "840M", "1.6B"]
series = [("Muon shortened", INK, "o", [(0, 1.67, 1.57, 1.79), (1, 1.50, 1.43, 1.57), (2, 1.48, 1.42, 1.54)], -0.2, True),
          ("same, seed 1", INK, "o", [(0, 1.35, 1.29, 1.43), (1, 1.46, 1.40, 1.53)], 0.0, False),
          ("AdamW lengthened", "#8a8983", "D", [(0, 1.02, 0.99, 1.05), (1, 1.09, 1.06, 1.12)], 0.2, True)]
for lab, c, mk, d, off, filled in series:
    ax.errorbar([v[0] + off for v in d], [v[1] for v in d], yerr=[[v[1] - v[2] for v in d], [v[3] - v[1] for v in d]], fmt=mk,
                color=c, mfc=c if filled else "white", ms=5, lw=1.3, capsize=2.5, label=lab)
ax.axhline(1, color=MUTE, lw=0.8, ls=(0, (3, 2))); ax.set_xticks(range(3)); ax.set_xticklabels(sizes)
ax.set_ylim(0.9, 2.15); ax.set_xlim(-0.5, 2.5); ax.set_title("planted passages:\nsignal, Muon ÷ AdamW")
ax.legend(loc="upper right", handletextpad=0.2, fontsize=7, borderaxespad=0.1, labelspacing=0.25)
fig.text(0.37, 0.03, "times the passage appeared in training", ha="center", fontsize=8.5); fig.tight_layout(w_pad=0.5, rect=(0, 0.05, 1, 0.93)); fig.savefig("figs/matched.pdf"); plt.close(fig)

# Fig 3: mechanism (70M)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
ax = axs[0]; lab = ["$S^{0.5}$", "$S^{0.25}$", "$S^{0.1}$", "$S^{0}$\n(Muon)"]
ax.plot([1, 2, 4], [1.07, 1.14, 1.21], color=M, lw=2, marker="s", ms=5, clip_on=False)
ax.plot([1, 2, 3, 4], [1.03, 1.09, 1.13, 1.14], color="#8a8983", lw=1.6, marker="D", ms=4, clip_on=False)
ax.axhline(1, color=A, lw=1.4); ax.text(1.0, 1.004, "AdamW", color=INK, fontsize=7.5, va="bottom")
ax.text(2.45, 1.215, "405M, ordinary text", color=INK, fontsize=7, ha="right", va="bottom")
ax.text(4.05, 1.10, "70M, planted\npassages", color=INK, fontsize=7, ha="right", va="top")
ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(lab); ax.set_ylim(0.98, 1.26); ax.set_ylabel("membership signal ÷ AdamW")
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

# Fig: ordinary training text
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.15, 1, 1.2]})
ax = axs[0]; sizes = ["162M", "405M", "840M", "1.6B"]
series = [("same steps", INK, "o", True, -0.27, [(0, 1.08, 1.07, 1.10), (1, 1.21, 1.19, 1.23), (2, 1.29, 1.27, 1.31), (3, 1.43, 1.41, 1.46)]),
          ("same steps, seed 1", INK, "o", False, -0.16, [(0, 1.10, 1.08, 1.11), (1, 1.22, 1.20, 1.24), (2, 1.30, 1.28, 1.32), (3, 1.40, 1.38, 1.42)]),
          ("same loss: Muon shortened", "#8a8983", "D", True, -0.02, [(0, 0.99, 0.90, 1.09), (1, 1.05, 0.99, 1.12), (2, 1.12, 1.06, 1.17), (3, 1.15, 1.11, 1.20)]),
          ("same, seed 1", "#8a8983", "D", False, 0.08, [(1, 1.08, 1.02, 1.16), (2, 1.13, 1.08, 1.18)]),
          ("same loss: AdamW lengthened", "#8a8983", "^", True, 0.18, [(1, 1.06, 1.00, 1.12), (2, 1.06, 1.01, 1.09)]),
          ("same loss: constant rate, exact", M, "s", True, 0.29, [(1, 1.10, 1.06, 1.15), (2, 1.14, 1.10, 1.18), (3, 1.13, 1.10, 1.16)])]
for lab, c, mk, filled, off, d in series:
    ax.errorbar([v[0] + off for v in d], [v[1] for v in d], yerr=[[v[1] - v[2] for v in d], [v[3] - v[1] for v in d]], fmt=mk,
                color=c, mfc=c if filled else "white", ms=4.5, lw=1.2, capsize=2, label=lab)
ax.axhline(1, color=MUTE, lw=0.8, ls=(0, (3, 2))); ax.set_xticks(range(4)); ax.set_xticklabels(sizes); ax.set_ylim(0.85, 2.05)
ax.set_title("ordinary training text"); ax.set_ylabel("membership signal,\nMuon ÷ AdamW")
ax.legend(loc="upper left", fontsize=6.2, handletextpad=0.2, labelspacing=0.15, borderaxespad=0.1)
ax = axs[1]; ages = ["0–500", "500–\n1,000", "1,000–\n2,000", "2,000–\n2,500"]
ax.plot(range(4), [0.2610, 0.1463, 0.1135, 0.0918], color=A, lw=2, marker="o", ms=5, label="AdamW")
ax.plot(range(4), [0.3099, 0.1802, 0.1236, 0.0929], color=M, lw=2, marker="s", ms=5, label="Muon")
ax.set_xticks(range(4)); ax.set_xticklabels(ages, fontsize=7.5); ax.set_ylim(0, 0.34); ax.set_xlabel("steps before the checkpoint")
ax.set_title("840M, same loss, constant rate"); ax.set_ylabel("membership signal (loss gap)"); ax.legend(loc="lower left")
ax = axs[2]
pts = [("AdamW", A, "o", True, [("lr 5e-4", 3.017, 0.0846, (4, 4)), ("lr 1e-3", 2.985, 0.0864, (4, -9)), ("lr 2e-3", 3.003, 0.0781, (4, -3)), ("lr 3e-3", 3.038, 0.0700, (-32, -3))]),
       ("Muon", M, "s", True, [("lr 5e-4", 2.964, 0.1026, (4, 3)), ("lr 1e-3", 2.931, 0.1043, (-4, 5)), ("lr 2e-3", 2.924, 0.0990, (-31, -3))]),
       ("partial Muon", M, "D", False, [("$S^{0.5}$", 2.970, 0.0923, (5, -3)), ("$S^{0.25}$", 2.949, 0.0986, (5, 1)), ("attention only", 2.962, 0.0898, (-44, -11)), ("MLP only", 2.944, 0.0964, (-12, -12))])]
for lab, c, mk, filled, d in pts:
    ax.scatter([x[1] for x in d], [x[2] for x in d], s=30, color=c, marker=mk, facecolors=c if filled else "white", label=lab, zorder=3)
    for n, x, y, o in d: ax.annotate(n, (x, y), textcoords="offset points", xytext=o, fontsize=6.5, color=MUTE)
ax.set_xlabel("held-out loss (lower is better)"); ax.set_title("405M: all models, same data"); ax.set_ylim(0.065, 0.112); ax.set_xlim(2.895, 3.05)
ax.set_ylabel("membership signal (loss gap)"); ax.legend(loc="lower left", fontsize=7, handletextpad=0.2)
fig.tight_layout(w_pad=0.8); fig.savefig("figs/natural.pdf"); plt.close(fig)
