"""Operand plots of the dense cluster (k-means, k = 8, cluster 5), by part: mostly active features,
unclear features firing on 50-90% and on 10-50% of prompts, and its labeled tens and mixed features.
The 6 with the largest total activation in each part.

Output: figures/cluster5_examples.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.clusters import operand_grids

SETTING, CLUSTER, N = "kmeans 8", 5, 6

df = pd.read_csv("results/clusters_all/data.csv")
c = df[df[SETTING] == CLUSTER].copy()
share = c["n_prompts"] / 9992
parts = [
    ("mostly active (260)\nfire on >90%", c[c["category"] == "mostly active"]),
    ("unclear, fire on 50-90%", c[(c["category"] == "unclear") & (share >= 0.5)]),
    ("unclear, fire on 10-50%", c[(c["category"] == "unclear") & (share < 0.5)]),
    ("labeled tens and mixed", c[c["category"].isin(["tens", "mixed"])]),
]
labels = pd.read_csv("results/feature_labels/data.csv").set_index(["layer", "feature"])
acts = np.load("results/eq_activations/data.npz")

fig, axes = plt.subplots(len(parts), N, figsize=(2.25 * N, 2.7 * len(parts)))
for row, (title, part) in zip(axes, parts):
    sel = part.nlargest(N, "total activation")
    for ax, g, (_, f) in zip(row, operand_grids(acts, sel), sel.iterrows()):
        ax.imshow(np.where(g > 0, g, np.nan), origin="lower", cmap="viridis")
        ax.set_xticks([0, 50, 99]); ax.set_yticks([0, 50, 99]); ax.tick_params(labelsize=7)
        best = labels.loc[(f["layer"], f["feature"])]
        ax.set_title(f"L{f['layer']} #{f['feature']}, {f['n_prompts'] / 9992:.0%}\nbest: {best['best_var']} ({best['best_r2']:.2f})", fontsize=7.5)
    row[0].text(-0.55, 0.5, title, transform=row[0].transAxes, rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
fig.text(0.5, 0.005, "Activation at \"=\" for every a (rows) and b (columns); white = off. Title: layer, feature, share of prompts it fires on, "
         "best variable and its R².", ha="center", fontsize=8, color="#555555")
fig.subplots_adjust(left=0.1, right=0.99, top=0.95, bottom=0.04, wspace=0.3, hspace=0.65)
fig.savefig("figures/cluster5_examples.png", dpi=120)
print("saved")
