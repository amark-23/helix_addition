"""Is the sum a + b a helix at "="? (helixadd.output_helix)

1. Held-out R^2 on 2,000 single prompts, at every point: the operands' helices alone,
   plus circles in the sum, plus circles in a shuffled sum (floor), plus digit and full
   lookups of the sum (ceilings).
2. Periodogram of the per-sum mean vectors: which periods the sum is written with.
Output: results/output_helix/ (R^2 table), results/output_helix_periods/, figures/output_helix.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helixadd import output_helix as oh
from helixadd.results import load_if_exists, save

params = {"data": "results/eq_resid", "periods": oh.PERIODS, "folds": oh.N_FOLDS, "seed": 0,
          "models": list(oh.models(np.arange(3), np.arange(3))), "r2": "held-out, all 2048 dimensions together"}
pparams = {"data": "results/eq_resid", "test_periods": oh.TEST_PERIODS, "min_count": oh.MIN_COUNT}
r2 = load_if_exists("results/output_helix", params)
per = load_if_exists("results/output_helix_periods", pparams)
if r2 is None or per is None:
    r2, P = oh.analyse(np.load("results/eq_resid/data.npz"))
    per = pd.DataFrame(P, columns=[f"T={T:.3g}" for T in oh.TEST_PERIODS])
    per.insert(0, "point", range(len(P)))
    save("results/output_helix", params, r2)
    save("results/output_helix_periods", pparams, per)
print(r2.round(3).to_string(index=False), "\n")
print(per.round(2).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
x = r2["point"] - 1
for name, style in [("a, b helices", dict(color="#888888")), ("+ sum circles", dict(color="#D9822B", lw=2.5)),
                    ("+ shuffled sum circles", dict(color="#888888", ls=":")),
                    ("+ sum, one-hot", dict(color="#2E6FB0", ls="--"))]:
    ax1.plot(x, r2[name], label=name, marker="o", ms=3, **style)
ax1.set_xlabel("after layer"); ax1.set_ylabel("held-out R² at \"=\"")
ax1.set_xticks(range(0, 16, 2)); ax1.set_ylim(0, 1); ax1.legend(fontsize=8, frameon=False)
ax1.set_title("How much of the vector at \"=\" each fit explains", fontsize=10, loc="left")
point = int(r2.loc[(r2["+ sum circles"] - r2["a, b helices"]).idxmax(), "point"])
ax2.bar(range(len(oh.TEST_PERIODS)), per.iloc[point, 1:], color="#D9822B")
ax2.set_xticks(range(len(oh.TEST_PERIODS)), [f"{T:.3g}" for T in oh.TEST_PERIODS], rotation=90, fontsize=7)
ax2.set_xlabel("period T of the sum"); ax2.set_ylabel("share of per-sum variance")
ax2.set_title(f"Periods of the sum, after L{point - 1}", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig("figures/output_helix.png", dpi=150)
print("saved figures/output_helix.png")
