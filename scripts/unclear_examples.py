"""Operand plots of unclear features in the clusters that hold no known pathway (k-means, k = 8):
per cluster, the 3 strongest and 3 typical (random) members.

Output: figures/unclear_examples.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.clusters import operand_grids

SETTING = "kmeans 8"
SEED = 0

df = pd.read_csv("results/clusters_all/data.csv")
acts = np.load("results/eq_activations/data.npz")
known = {df[df["category"] == c][SETTING].mode()[0] for c in ["units", "tens", "mostly active", "mod 100"]}
others = sorted(set(df[SETTING]) - known)

fig, axes = plt.subplots(len(others), 6, figsize=(13.5, 2.6 * len(others)))
for row, c in zip(axes, others):
    u = df[(df[SETTING] == c) & (df["category"] == "unclear")]
    sel = pd.concat([u.nlargest(3, "total activation"), u.drop(u.nlargest(3, "total activation").index).sample(3, random_state=SEED)])
    for j, (ax, g, (_, f)) in enumerate(zip(row, operand_grids(acts, sel), sel.iterrows())):
        ax.imshow(np.where(g > 0, g, np.nan), origin="lower", cmap="viridis")
        ax.set_xticks([0, 50, 99]); ax.set_yticks([0, 50, 99]); ax.tick_params(labelsize=7)
        ax.set_title(f"{'strongest' if j < 3 else 'typical'}: L{f['layer']} #{f['feature']}\n{f['n_prompts']} prompts", fontsize=8)
    row[0].text(-0.5, 0.5, f"cluster {c}\n{len(u)} unclear", transform=row[0].transAxes, rotation=90,
                va="center", ha="center", fontsize=10, fontweight="bold")
fig.text(0.5, 0.005, "Activation at \"=\" for every a (rows) and b (columns); white = off.", ha="center", fontsize=8, color="#555555")
fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.04, wspace=0.3, hspace=0.6)
fig.savefig("figures/unclear_examples.png", dpi=120)
print("saved figures/unclear_examples.png")
