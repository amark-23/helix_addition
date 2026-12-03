"""Swaps watched on the final groups: mean shift of each group toward the a' + b run, against the
95th percentile of the random-direction swaps; exact a' + b answers.

Output: printed tables and results/q2_cluster_swaps/summary.csv.
"""
import numpy as np
import pandas as pd

from helixadd.q2 import CLUSTER_SWAP_FOLDER, N_CLUSTER_RANDOM

GROUPS = ["last digit", "units", "magnitude", "tens", "tens, cluster 3", "tens, cluster 5 rest"]
runs = CLUSTER_SWAP_FOLDER / "runs"

rows = []
for p in ["a", "b"]:
    for ps, swap in [("digit", "fast"), ("slow", "slow")]:
        real = pd.read_csv(runs / f"{p}_{ps}_swap.csv")
        rand = [pd.read_csv(runs / f"{p}_{ps}_random_{k:02d}.csv") for k in range(N_CLUSTER_RANDOM)]
        for g in GROUPS:
            col = f"shift {g}"
            rows.append({"operand": p, "swap": swap, "group": g, "shift": real[col].mean(),
                         "random p95": np.percentile([r[col].mean() for r in rand], 95),
                         "exact a'+b": real["predicted"].mean()})
df = pd.DataFrame(rows)
df.to_csv(CLUSTER_SWAP_FOLDER / "summary.csv", index=False)
print(df.pivot_table(index=["swap", "group"], columns="operand", values=["shift", "random p95"]).round(2).to_string())

