"""Operand plots of the unclear features that land in the units and tens clusters
(k-means, k = 8), with labeled members of the same cluster for reference.

Output: figures/cluster_examples.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.clusters import operand_grids

SETTING = "kmeans 8"
N_LABELED, N_UNCLEAR = 2, 6
COLORS = {"units": "#2E6FB0", "tens": "#D9822B", "unclear": "#555555"}

df = pd.read_csv("results/clusters_all/data.csv")
acts = np.load("results/eq_activations/data.npz")

# the cluster holding most of each known pathway
rows = []
for cat in ["units", "tens"]:
    c = df[df["category"] == cat][SETTING].mode()[0]
    members = df[df[SETTING] == c].sort_values("total activation", ascending=False)
    rows.append((cat, c, pd.concat([members[members["category"] == cat].head(N_LABELED),
                                    members[members["category"] == "unclear"].head(N_UNCLEAR)])))

n = N_LABELED + N_UNCLEAR
fig, axes = plt.subplots(len(rows), n, figsize=(2.2 * n, 2.9 * len(rows)))
for ax_row, (cat, c, sel) in zip(axes, rows):
    G = operand_grids(acts, sel)
    for ax, g, (_, f) in zip(ax_row, G, sel.iterrows()):
        ax.imshow(np.where(g > 0, g, np.nan), origin="lower", cmap="viridis")
        ax.set_xticks([0, 50, 99]); ax.set_yticks([0, 50, 99]); ax.tick_params(labelsize=7)
        ax.set_title(f"{f['category']}\nL{f['layer']} #{f['feature']}, {f['n_prompts']} prompts",
                     fontsize=8, color=COLORS[f["category"]])
    ax_row[0].set_ylabel("a"); ax_row[0].text(-0.55, 0.5, f"{cat} cluster ({c})", transform=ax_row[0].transAxes,
                                              rotation=90, va="center", fontsize=10, fontweight="bold")
fig.text(0.5, 0.01, "Activation at \"=\" for every a (rows) and b (columns). First two: labeled members; "
         "the rest: the unclear members with the largest total activation.", ha="center", fontsize=8, color="#555555")
fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.08, wspace=0.35, hspace=0.6)
fig.savefig("figures/cluster_examples.png", dpi=130)
print("saved figures/cluster_examples.png")
