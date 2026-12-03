"""Operand plots of subtraction features, one page per family.

Each panel: one feature's activation at "=" for every a >= b (row a, column b).
White = the feature is off; grey = b > a (no prompt).
For labeled families the panels are spread over the best variables, at random
within each variable (seed 0). Output: figures/sub/operand_<family>.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.plots import operand_grid

N = 20
df = pd.read_csv("results/sub/feature_scores/data.csv")
data = np.load("results/sub/eq_activations/data.npz")
no_prompt = np.triu(np.ones((100, 100), dtype=bool), k=1)   # b > a
rng = np.random.default_rng(0)


def pick(group):
    """N features spread over the best variables: each variable gets a share by its size (at least 1)."""
    counts = group["best_var"].value_counts()
    share = np.maximum(1, np.round(N * counts / counts.sum()).astype(int))
    while share.sum() > N:
        share[share.idxmax()] -= 1
    parts = [group[group["best_var"] == v].sample(min(k, counts[v]), random_state=0) for v, k in share.items()]
    return pd.concat(parts)


for family in ["last digit", "magnitude", "exact diff", "mixed", "unclear", "mostly active"]:
    if family == "mostly active":
        group = df[df["mostly_active"]]
    else:
        group = df[(df["family"] == family) & ~df["mostly_active"]]
    chosen = group.sample(min(N, len(group)), random_state=0) if family in ["unclear", "mostly active"] else pick(group)
    chosen = chosen.sort_values(["best_var", "layer"])

    fig, axes = plt.subplots(4, 5, figsize=(14, 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, f) in zip(axes.flat, chosen.iterrows()):
        ax.axis("on")
        ax.imshow(np.where(no_prompt, 1, np.nan), origin="lower", cmap="Greys", vmin=0, vmax=4)
        ax.imshow(operand_grid(data, f["layer"], f["feature"]), origin="lower", cmap="viridis")
        ax.set_xticks([0, 50, 99]); ax.set_yticks([0, 50, 99])
        ax.tick_params(labelsize=7)
        ax.set_title(f"L{f['layer']} #{f['feature']}\n{f['best_var']}  R² {f['best_r2']:.2f}  n {f['n_prompts']}",
                     fontsize=8)
    fig.suptitle(f"Subtraction, {family}: {len(chosen)} of {len(group)} features (row a, column b)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = f"figures/sub/operand_{family.replace(' ', '_')}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)
