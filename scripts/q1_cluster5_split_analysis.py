"""Cluster 5 split: share of answers with only the units (U), only the tens (M) or both (B) changed,
for each part switched off or set to its mean; random p95 for the rest switched off.

Output: printed table and results/q1_cluster5_split/summary.csv.
"""
import numpy as np
import pandas as pd

from helixadd.q1 import N_SPLIT_RANDOM, SPLIT_FOLDER, file_name

plan = pd.read_csv(SPLIT_FOLDER / "plan.csv")
rand = [pd.read_csv(SPLIT_FOLDER / "runs" / file_name(f"random | rest, zero | {k:03d}")) for k in range(N_SPLIT_RANDOM)]
rows = []
for name in [n for n in plan["run"] if not n.startswith("random")]:
    df = pd.read_csv(SPLIT_FOLDER / "runs" / file_name(name))
    row = {"run": name, "features": int(plan.loc[plan["run"] == name, "n_features"].iloc[0])}
    for o in ["U", "M", "B"]:
        row[o] = (df["outcome"] == o).mean()
        if name == "rest, zero":
            row[f"random p95 {o}"] = np.percentile([(r["outcome"] == o).mean() for r in rand], 95)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(SPLIT_FOLDER / "summary.csv", index=False)
print(out.round(3).to_string(index=False))
