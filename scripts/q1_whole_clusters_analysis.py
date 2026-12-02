"""Each of the 8 clusters switched off: share of answers with only the units (U), only the tens (M)
or both (B) changed, with the random p95 where there are random groups.

Output: printed table and results/q1_whole_clusters/summary.csv.
"""
import numpy as np
import pandas as pd

# each of the 8 clusters switched off
from helixadd.q1 import N_WHOLE_RANDOM, WHOLE_FOLDER, file_name

plan = pd.read_csv(WHOLE_FOLDER / "plan.csv")
rows = []
for name in [n for n in plan["run"] if not n.startswith("random")]:
    real = pd.read_csv(WHOLE_FOLDER / "runs" / file_name(name))
    rand = [WHOLE_FOLDER / "runs" / file_name(f"random | {name} | {k:03d}") for k in range(N_WHOLE_RANDOM)]
    rand = [pd.read_csv(r) for r in rand if r.exists()]
    row = {"cluster": name, "features": int(plan.loc[plan["run"] == name, "n_features"].iloc[0])}
    for o in ["U", "M", "B"]:
        row[o] = (real["outcome"] == o).mean()
        row[f"random p95 {o}"] = np.percentile([(r["outcome"] == o).mean() for r in rand], 95) if rand else np.nan
    rows.append(row)
whole = pd.DataFrame(rows)
whole.to_csv(WHOLE_FOLDER / "summary.csv", index=False)
print("\nWhole clusters switched off (U units only, M tens only, B both):")
print(whole.round(3).to_string(index=False))
