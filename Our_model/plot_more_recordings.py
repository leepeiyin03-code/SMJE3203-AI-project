"""Draw results/more_recordings.png from the saved scores. Needs Matplotlib."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import train_our_model as base

INK, SOFT, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
report = json.loads((base.OUTPUT / "more_recordings.json").read_text(encoding="utf-8"))["sizes"]
sizes = [2, 4, 6, 8]
draws = {s: report[str(s)]["5"] for s in sizes}
means = [np.mean(draws[s]) for s in sizes]
half = np.mean(report["8.5"]["5"])
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "sans-serif"], "font.size": 13})
fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
for s in sizes:
    ax.scatter(np.full(len(draws[s]), s) + np.linspace(-.13, .13, len(draws[s])), draws[s], s=26, color=BLUE, alpha=.25, linewidths=0, zorder=2)
ax.plot(sizes, means, color=BLUE, lw=2.2, zorder=3)
ax.scatter(sizes, means, s=90, color=BLUE, edgecolor="white", linewidths=2, zorder=4)
for s, m in zip(sizes, means):
    ax.annotate(f"{m:.2f}", (s, m), (17, -19), textcoords="offset points", ha="left", weight="bold", color=INK, fontsize=15, zorder=5)
ax.scatter([4], [half], s=110, marker="D", color=ORANGE, edgecolor="white", linewidths=2, zorder=4)
ax.annotate(f"{half:.2f}", (4, half), (0, 13), textcoords="offset points", ha="center", weight="bold", color=INK, fontsize=15)
ax.text(3.72, half + .005, "8 recordings, but only\nas much data as 4", ha="right", va="center", color=INK, fontsize=12)
ax.axhline(.85, color=SOFT, lw=1.2, ls=(0, (4, 3)), zorder=1)
ax.text(8.7, .857, "Our target, 0.85", ha="right", va="bottom", color=SOFT, fontsize=12)
ax.set(xlim=(1.5, 8.75), ylim=(.28, .92), xticks=sizes, xlabel="Recordings used for training (half worn, half unworn)", ylabel="Macro F1 on left-out recordings")
ax.yaxis.grid(color=GRID, lw=1); ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color("#bbbbbb")
ax.tick_params(length=0, colors=SOFT); ax.xaxis.label.set_color(SOFT); ax.yaxis.label.set_color(SOFT)
fig.text(.085, .955, "More recordings raise the score, and it is still rising", fontsize=19, weight="bold", color=INK, va="top")
fig.text(.085, .893, "Our ANN, 5-second answers. Large dots are averages; small dots are 12 random training sets.", fontsize=12.5, color=SOFT, va="top")
fig.subplots_adjust(left=.085, right=.975, top=.82, bottom=.115)
fig.savefig(base.OUTPUT / "more_recordings.png")
