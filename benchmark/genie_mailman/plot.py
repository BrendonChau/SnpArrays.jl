# python3 plot.py <genie.csv> <snplinalg.csv> <outdir>
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = {tuple(map(int, (r["n"], r["m"], r["k"], r["threads"]))): r for r in csv.DictReader(open(sys.argv[1]))}
s = {tuple(map(int, (r["n"], r["m"], r["k"], r["threads"]))): r for r in csv.DictReader(open(sys.argv[2]))}
out = sys.argv[3]
shapes = [(10000, 100000), (50000, 50000), (200000, 10000)]
labels = {sh: f"n = {sh[0]//1000}k, m = {sh[1]//1000}k" for sh in shapes}
colors = dict(zip(shapes, ["#257de0", "#f47230", "#00b894"]))
markers = dict(zip(shapes, ["o", "s", "^"]))
ks = [10, 50, 100]
products = [("ZtU", r"$\mathbf{Z}^\top\mathbf{U}$"), ("ZW", r"$\mathbf{Z}\mathbf{W}$")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False})

def style(ax):
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)

def label_ends(ax, ys):
    # direct labels at the right end, nudged apart
    order = sorted(shapes, key=lambda sh: ys[sh])
    placed = []
    for sh in order:
        y = ys[sh]
        for p in placed:
            if abs(y / p - 1) < 0.12 if ax.get_yscale() == "log" else abs(y - p) < 0.18:
                y = p * 1.14 if ax.get_yscale() == "log" else p + 0.18
        placed.append(y)
        ax.annotate(labels[sh], (100, ys[sh]), xytext=(108, y), fontsize=8, color=TEXT,
                    va="center", annotation_clip=False)

# Figure 1: time ratio mailman / SnpLinAlg
fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), sharex=True, sharey=True)
for i, (p, pname) in enumerate(products):
    for j, t in enumerate([1, 4]):
        ax = axes[i, j]; style(ax); ax.set_yscale("log")
        ax.axhline(1, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        ends = {}
        for sh in shapes:
            r = [float(g[(*sh, k, t)][f"genie_{p}_s"]) / float(s[(*sh, k, t)][f"snp_{p}_s"]) for k in ks]
            ax.plot(ks, r, color=colors[sh], marker=markers[sh], markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2)
            ends[sh] = r[-1]
        ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
        ax.set_ylim(0.9, 30)
        ax.set_title(f"{pname}, {t} thread{'s' if t > 1 else ''}", fontsize=10, color=TEXT, loc="left")
        if j == 1: label_ends(ax, ends)
        if j == 0: ax.set_ylabel("mailman time / SnpLinAlg time")
        if i == 1: ax.set_xlabel("right-hand columns b")
fig.suptitle("SnpLinAlg is faster than GENIE mailman in every cell; the gap grows with n",
             x=0.02, ha="left", fontsize=11, color=TEXT)
fig.text(0.02, 0.005, "Ratio above 1 favors SnpLinAlg. Simulated genotypes; 4-vCPU Sapphire Rapids VM; min of 3 runs.",
         fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.02, 0.86, 0.96))
fig.savefig(f"{out}/genie_mailman_ratio.png", dpi=200); fig.savefig(f"{out}/genie_mailman_ratio.pdf")

# Figure 2: speedup from 1 to 4 threads
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
for i, (p, pname) in enumerate(products):
    ax = axes[i]; style(ax)
    ax.axhline(4, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(10, 4.08, "ideal", fontsize=8, color=TEXT2, va="bottom")
    for sh in shapes:
        for lib, d, col, ls in [("SnpLinAlg", s, f"snp_{p}_s", "-"), ("mailman", g, f"genie_{p}_s", (0, (2, 2)))]:
            sp = [float(d[(*sh, k, 1)][col]) / float(d[(*sh, k, 4)][col]) for k in ks]
            ax.plot(ks, sp, color=colors[sh], marker=markers[sh], markersize=6, linewidth=2, linestyle=ls,
                    markeredgecolor="white", markeredgewidth=1.2)
    ax.set_ylim(1, 5.2); ax.set_title(f"{pname}", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("right-hand columns b")
    if i == 0: ax.set_ylabel("speedup, 1 to 4 threads")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=colors[sh], marker=markers[sh], linewidth=2, linestyle="-", markeredgecolor="white") for sh in shapes]
h += [Line2D([], [], color=TEXT2, linewidth=2, linestyle="-"), Line2D([], [], color=TEXT2, linewidth=2, linestyle=(0, (2, 2)))]
fig.legend(h, [labels[sh] for sh in shapes] + ["SnpLinAlg", "mailman"], loc="center right", frameon=False, fontsize=8)
fig.suptitle("Thread scaling on 4 vCPUs", x=0.02, ha="left", fontsize=11, color=TEXT)
fig.tight_layout(rect=(0, 0, 0.8, 0.95))
fig.savefig(f"{out}/genie_mailman_scaling.png", dpi=200); fig.savefig(f"{out}/genie_mailman_scaling.pdf")
