"""Answers with each group switched off at "=": the labeled pathways, their unclear neighbours
from the spectrum clustering, and both together. Random p95 of the intended digit marked.

Output: figures/q1_clusters.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.q1 import CLUSTER_FOLDER, N_RANDOM, TENS_FOLDER, file_name

GROUPS = [  # (label, folder, run name, intended digit)
    ("last digit\n(108 labeled)", "results/q1_runs", "last digit", "U"),
    ("units\nneighbours\n(232 unclear)", CLUSTER_FOLDER, "units neighbours", "U"),
    ("units+\n(340)", CLUSTER_FOLDER, "units+", "U"),
    ("tens groups\n(319 labeled)", TENS_FOLDER, "tens combined", "M"),
    ("tens\nneighbours\n(326 unclear)", CLUSTER_FOLDER, "tens neighbours", "M"),
    ("tens+\n(645)", CLUSTER_FOLDER, "tens+", "M"),
]
COLORS = {"U": "#2E6FB0", "M": "#D9822B", "B": "#7A55A6"}
NAMES = {"U": "units only", "M": "tens only", "B": "both digits"}


def share(df, o):
    """Percentage of prompts with outcome `o`."""
    return (df["outcome"] == o).mean() * 100


def random_p95(folder, name, o):
    """95th percentile of outcome `o` over a group's random groups, or NaN if there are none."""
    from pathlib import Path
    runs = [Path(folder) / "runs" / file_name(f"random | {name} | {k:03d}") for k in range(N_RANDOM)]
    runs = [r for r in runs if r.exists()]
    return np.percentile([share(pd.read_csv(r), o) for r in runs], 95) if runs else np.nan


fig, ax = plt.subplots(figsize=(10, 5.2))
x = np.arange(len(GROUPS))
for i, (label, folder, name, own) in enumerate(GROUPS):
    df = pd.read_csv(f"{folder}/runs/{file_name(name)}")
    bottom = 0
    for o in ["U", "M", "B"]:
        h = share(df, o)
        ax.bar(i, h, bottom=bottom, color=COLORS[o], width=0.6, label=NAMES[o] if i == 0 else None)
        if h >= 4:
            ax.text(i, bottom + h / 2, f"{h:.0f}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        bottom += h
    p = random_p95(folder, name, own)
    ax.plot([i - 0.38, i + 0.38], [p, p], color="black", lw=2, label="random p95 (intended digit only)" if i == 0 else None)
ax.axvline(2.5, color="#BBBBBB", lw=1)
ax.set_xticks(x, [g[0] for g in GROUPS], fontsize=9)
ax.set_ylabel("prompts whose answer changed (%)")
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
fig.tight_layout()
fig.savefig("figures/q1_clusters.png", dpi=150)
print("saved figures/q1_clusters.png")
