"""Operand plots of max(a, b) features: one page per label family and one page of the k = 8 clusters.

Each panel: one feature's activation at "=" for every a (row) and b (column); white = off.
Labeled families: panels spread over the best variables, at random within each (seed 0).
Output: figures/cmp/operand_<family>.png, figures/cmp/cluster_examples.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.plots import operand_grid

N = 20
labels = pd.read_csv("results/cmp/feature_scores/data.csv")
clusters = pd.read_csv("results/cmp/clusters_all/data.csv")
acts = np.load("results/cmp/eq_activations/data.npz")
diag = np.arange(100)


def pick(group):
    """n features of one family, spread over its best variables, at random within each."""
    counts = group["best_var"].value_counts()
    share = np.maximum(1, np.round(N * counts / counts.sum()).astype(int))
    while share.sum() > N:
        share[share.idxmax()] -= 1
    return pd.concat([group[group["best_var"] == v].sample(min(k, counts[v]), random_state=0)
                      for v, k in share.items()])


def page(chosen, title, out, label):
    """Draw one page of operand plots and save it."""
    fig, axes = plt.subplots(4, 5, figsize=(14, 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, f) in zip(axes.flat, chosen.iterrows()):
        ax.axis("on")
        ax.imshow(operand_grid(acts, int(f["layer"]), int(f["feature"])), origin="lower", cmap="viridis")
        ax.plot(diag, diag, color="white", lw=0.4, alpha=0.6)            # a = b
        ax.set_xticks([0, 50, 99]); ax.set_yticks([0, 50, 99]); ax.tick_params(labelsize=7)
        ax.set_title(label(f), fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


for family in ["last digit", "magnitude", "order", "exact max", "mixed", "unclear", "mostly active"]:
    group = labels[labels["mostly_active"]] if family == "mostly active" else \
        labels[(labels["family"] == family) & ~labels["mostly_active"]]
    chosen = group.sample(min(N, len(group)), random_state=0) if family in ["unclear", "mostly active"] else pick(group)
    page(chosen.sort_values(["best_var", "layer"]),
         f"max(a, b), {family}: {len(chosen)} of {len(group)} features (row a, column b; white line: a = b)",
         f"figures/cmp/operand_{family.replace(' ', '_')}.png",
         lambda f: f"L{f['layer']} #{f['feature']}\n{f['best_var']}  R² {f['best_r2']:.2f}  n {f['n_prompts']}")

# clusters: 4 features each, two clusters per row
s = "kmeans 8"
fig, axes = plt.subplots(8, 6, figsize=(13, 17))
for row, k in zip(axes, sorted(clusters[s].unique())):
    m = clusters[clusters[s] == k]
    for ax, (_, f) in zip(row, m.sample(6, random_state=0).sort_values("layer").iterrows()):
        ax.imshow(operand_grid(acts, int(f["layer"]), int(f["feature"])), origin="lower", cmap="viridis")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"L{f['layer']} #{f['feature']}  {f['category']}", fontsize=7)
    top = m["category"].value_counts()
    row[0].set_ylabel(f"cluster {k}\nn = {len(m)}\n" + ", ".join(f"{c} {v}" for c, v in top.items() if c != "unclear"
                      )[:40], fontsize=8)
fig.suptitle("max(a, b), k-means k = 8: 6 random features per cluster (row a, column b)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig("figures/cmp/cluster_examples.png", dpi=100)
print("saved figures/cmp/cluster_examples.png")
