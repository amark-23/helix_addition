"""Q1 with the cluster groups: each group against its 100 random groups, on all prompts.

units groups pass if U (units only) is above the random p95 and M (tens only) at most the random p95;
tens groups the other way round. Also: units changed (U + B) and tens changed (M + B).

Output: printed table and results/q1_cluster_runs/decisions.csv.
"""
import numpy as np
import pandas as pd

from helixadd.q1 import CLUSTER_FOLDER, CLUSTER_GROUPS, N_RANDOM, file_name


def share(df, *outcomes):
    """Share of prompts whose outcome is one of `outcomes`."""
    return df["outcome"].isin(outcomes).mean()


rows = []
for g in CLUSTER_GROUPS:
    own, other = ("U", "M") if g.startswith("units") else ("M", "U")
    real = pd.read_csv(CLUSTER_FOLDER / "runs" / file_name(g))
    rand = [pd.read_csv(CLUSTER_FOLDER / "runs" / file_name(f"random | {g} | {k:03d}")) for k in range(N_RANDOM)]
    p_own = np.percentile([share(r, own) for r in rand], 95)
    p_other = np.percentile([share(r, other) for r in rand], 95)
    rows.append({"group": g, "own digit only": share(real, own), "random p95": p_own,
                 "other digit only": share(real, other), "random p95 other": p_other, "both": share(real, "B"),
                 "units changed": share(real, "U", "B"), "tens changed": share(real, "M", "B"),
                 "passes": share(real, own) > p_own and share(real, other) <= p_other})
df = pd.DataFrame(rows)
df.to_csv(CLUSTER_FOLDER / "decisions.csv", index=False)
print(df.round(3).to_string(index=False))
