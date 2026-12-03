"""Label-free grouping of subtraction features (helixsub.clusters).

Prints how well k-means on the power spectra recovers the labels, the
clusters of all scored features (k = 8) with their categories and activation
share, and draws 6 random features per cluster.
Output: results/sub/clusters_labeled, results/sub/clusters_all, figures/sub/cluster_examples.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.plots import operand_grid
from helixadd.results import load_if_exists, save
from helixsub.clusters import check_labeled, run_all, unclear_share

SETTING = "kmeans 8"
labels = pd.read_csv("results/sub/feature_scores/data.csv")
acts = np.load("results/sub/eq_activations/data.npz")

params = {"labels": "results/sub/feature_scores", "method": "kmeans", "ks": [4, 6, 8, 12],
          "centers": ["triangle", "square"], "target": "coarse category of labeled, not mostly active features"}
check = load_if_exists("results/sub/clusters_labeled", params)
if check is None:
    check = check_labeled(labels, acts)
    save("results/sub/clusters_labeled", params, check)
print(check.round(3).to_string(), "\n")

df = run_all()
t = unclear_share(df, SETTING)
g = df.groupby(SETTING)
t["n"] = g.size()
t["activation share"] = g["total activation"].sum() / df["total activation"].sum()
t["median n_prompts"] = g["n_prompts"].median()
print(t.round(3).to_string())

no_prompt = np.triu(np.ones((100, 100), dtype=bool), k=1)
clusters = sorted(df[SETTING].unique())
fig, axes = plt.subplots(len(clusters), 6, figsize=(13, 2.3 * len(clusters)))
for row, c in zip(axes, clusters):
    chosen = df[df[SETTING] == c].sample(6, random_state=0).sort_values("layer")
    for ax, (_, f) in zip(row, chosen.iterrows()):
        ax.imshow(np.where(no_prompt, 1, np.nan), origin="lower", cmap="Greys", vmin=0, vmax=4)
        ax.imshow(operand_grid(acts, f["layer"], f["feature"]), origin="lower", cmap="viridis")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"L{f['layer']} #{f['feature']}  {f['category']}", fontsize=7)
    row[0].set_ylabel(f"cluster {c}\nn = {len(df[df[SETTING] == c])}", fontsize=9)
fig.suptitle(f"Subtraction, {SETTING}: 6 random features per cluster (row a, column b)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig("figures/sub/cluster_examples.png", dpi=110)
print("saved figures/sub/cluster_examples.png")
