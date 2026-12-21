"""Is the answer a - b a helix at "="? (helixsub.output_helix)

1. Held-out R^2 on 2,000 prompts at every point, and the periodogram of the per-difference means.
2. If results/sub/output_helix_suppressed exists: strength of each circle of d after layers 11-15
   with the units or tens group switched off, and with the random groups.
Output: results/sub/output_helix/, results/sub/output_helix_periods/, results/sub/output_helix_pathways/,
figures/sub/output_helix.png, figures/sub/output_helix_pathways.png
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd.results import load_if_exists, save
from helixsub import output_helix as oh

params = {"data": oh.FOLDER, "periods": oh.PERIODS, "folds": oh.N_FOLDS, "seed": 0,
          "models": list(oh.models(np.arange(3), np.arange(3))), "r2": "held-out, all 2048 dimensions together"}
pparams = {"data": oh.FOLDER, "test_periods": oh.TEST_PERIODS, "min_count": oh.MIN_COUNT}
r2 = load_if_exists("results/sub/output_helix", params)
per = load_if_exists("results/sub/output_helix_periods", pparams)
if r2 is None or per is None:
    r2, P = oh.analyse(np.load(f"{oh.FOLDER}/data.npz"))
    per = pd.DataFrame(P, columns=[f"T={T:.3g}" for T in oh.TEST_PERIODS])
    per.insert(0, "point", range(len(P)))
    save("results/sub/output_helix", params, r2)
    save("results/sub/output_helix_periods", pparams, per)
print(r2.round(3).to_string(index=False), "\n")
print(per.round(2).to_string(index=False), "\n")

os.makedirs("figures/sub", exist_ok=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
x = r2["point"] - 1
for name, style in [("a, b helices", dict(color="#888888")), ("+ diff circles", dict(color="#D9822B", lw=2.5)),
                    ("+ shuffled diff circles", dict(color="#888888", ls=":")),
                    ("+ diff, one-hot", dict(color="#2E6FB0", ls="--"))]:
    ax1.plot(x, r2[name], label=name, marker="o", ms=3, **style)
ax1.set_xlabel("after layer"); ax1.set_ylabel("held-out R² at \"=\"")
ax1.set_xticks(range(0, 16, 2)); ax1.set_ylim(0, 1); ax1.legend(fontsize=8, frameon=False)
ax1.set_title("Subtraction: how much of the vector at \"=\" each fit explains", fontsize=10, loc="left")
point = int(r2.loc[(r2["+ diff circles"] - r2["a, b helices"]).idxmax(), "point"])
ax2.bar(range(len(oh.TEST_PERIODS)), per.iloc[point, 1:], color="#D9822B")
ax2.set_xticks(range(len(oh.TEST_PERIODS)), [f"{T:.3g}" for T in oh.TEST_PERIODS], rotation=90, fontsize=7)
ax2.set_xlabel("period T of the difference"); ax2.set_ylabel("share of per-difference variance")
ax2.set_title(f"Periods of a - b, after L{point - 1}", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig("figures/sub/output_helix.png", dpi=150)
plt.close(fig)

if not os.path.exists(f"{oh.SUPPRESS_FOLDER}/data.npz"):
    raise SystemExit("no suppression runs yet")
d = np.load(f"{oh.SUPPRESS_FOLDER}/data.npz")
runs = json.load(open(f"{oh.SUPPRESS_FOLDER}/params.json"))["runs"]
S = oh.circle_strength(d["coef"], d["a"], d["b"])
rows = []
for r, name in enumerate(runs):
    for j, p in enumerate(oh.SUPPRESS_POINTS):
        row = {"run": name, "group": name.split(" | ")[1] if name.startswith("random") else name,
               "random": name.startswith("random"), "point": p, "after": f"L{p - 1}"}
        row.update({f"T={T}": S[r, j, k] for k, T in enumerate(oh.PERIODS)})
        rows.append(row)
df = pd.DataFrame(rows)
save("results/sub/output_helix_pathways", {"source": oh.SUPPRESS_FOLDER, "periods": oh.PERIODS,
                                           "strength": "variance of the circle / variance in the clean run"}, df)
cols = [f"T={T}" for T in oh.PERIODS]
print(df[~df["random"] & (df["run"] != "clean")].set_index(["run", "after"])[cols].round(2).to_string(), "\n")
print(df[df["random"]].groupby(["group", "after"])[cols].mean().round(2).to_string())

j = oh.SUPPRESS_POINTS.index(15)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, group, color in zip(axes, ["units", "tens"], ["#2E6FB0", "#D9822B"]):
    real = S[runs.index(group), j]
    rnd = S[[i for i, n in enumerate(runs) if n.startswith(f"random | {group}")], j]
    xs = np.arange(len(oh.PERIODS))
    ax.bar(xs - 0.2, real, 0.4, color=color, label=f"{group} group off")
    ax.bar(xs + 0.2, rnd.mean(axis=0), 0.4, color="#BBBBBB", label="random groups (mean, min-max)")
    ax.errorbar(xs + 0.2, rnd.mean(axis=0), yerr=[rnd.mean(axis=0) - rnd.min(axis=0), rnd.max(axis=0) - rnd.mean(axis=0)],
                fmt="none", ecolor="#555555", capsize=3, lw=1)
    ax.axhline(1, color="#555555", lw=0.8, ls=":")
    ax.set_xticks(xs, [str(T) for T in oh.PERIODS]); ax.set_xlabel("period of the circle of a - b")
    ax.set_title(f"Subtraction, {group} group switched off", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
axes[0].set_ylabel("circle strength after L14\n(1 = as in the clean run)")
fig.tight_layout()
fig.savefig("figures/sub/output_helix_pathways.png", dpi=150)
print("saved figures")
