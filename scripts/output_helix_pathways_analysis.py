"""Which pathway writes which circles of the sum helix (helixadd.output_helix.circle_strength).

Strength of each circle of the sum (variance relative to the clean run; 1 = unchanged, 0 = gone)
after layers 11-15, with the final units or tens group switched off, and the 10 layer-matched
random groups of each. Output: results/output_helix_pathways/, figures/output_helix_pathways.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd import output_helix as oh
from helixadd.results import save

FOLDER = "results/output_helix_suppressed"
d = np.load(f"{FOLDER}/data.npz")
runs = json.load(open(f"{FOLDER}/params.json"))["runs"]
S = oh.circle_strength(d["coef"], d["a"], d["b"])

rows = []
for r, name in enumerate(runs):
    for j, p in enumerate(oh.SUPPRESS_POINTS):
        row = {"run": name, "group": name.split(" | ")[1] if name.startswith("random") else name,
               "random": name.startswith("random"), "point": p, "after": f"L{p - 1}"}
        row.update({f"T={T}": S[r, j, k] for k, T in enumerate(oh.PERIODS)})
        rows.append(row)
df = pd.DataFrame(rows)
save("results/output_helix_pathways", {"source": FOLDER, "periods": oh.PERIODS,
                                       "strength": "variance of the circle / variance in the clean run"}, df)

cols = [f"T={T}" for T in oh.PERIODS]
print(df[~df["random"] & (df["run"] != "clean")].set_index(["run", "after"])[cols].round(2).to_string(), "\n")
print(df[df["random"]].groupby(["group", "after"])[cols].mean().round(2).to_string())

j = oh.SUPPRESS_POINTS.index(15)                     # after L14
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, group, color in zip(axes, ["units", "tens"], ["#2E6FB0", "#D9822B"]):
    real = S[runs.index(group), j]
    rnd = S[[i for i, n in enumerate(runs) if n.startswith(f"random | {group}")], j]
    x = np.arange(len(oh.PERIODS))
    ax.bar(x - 0.2, real, 0.4, color=color, label=f"{group} group off")
    ax.bar(x + 0.2, rnd.mean(axis=0), 0.4, color="#BBBBBB", label="random groups (mean, min-max)")
    ax.errorbar(x + 0.2, rnd.mean(axis=0), yerr=[rnd.mean(axis=0) - rnd.min(axis=0), rnd.max(axis=0) - rnd.mean(axis=0)],
                fmt="none", ecolor="#555555", capsize=3, lw=1)
    ax.axhline(1, color="#555555", lw=0.8, ls=":")
    ax.set_xticks(x, [str(T) for T in oh.PERIODS]); ax.set_xlabel("period of the sum's circle")
    ax.set_title(f"{group} group switched off", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
axes[0].set_ylabel("circle strength after L14\n(1 = as in the clean run)")
fig.tight_layout()
fig.savefig("figures/output_helix_pathways.png", dpi=150)
print("saved figures/output_helix_pathways.png")
