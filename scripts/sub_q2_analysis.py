"""Subtraction Q2 (results/sub/q2_swaps): which circles of each operand each group reads.

1. Shift: per swap (operand a or b, fast or slow circles), the mean shift of each group at "="
   towards the target run a' - b (or a - b'), for the swap and for its 20 random-direction swaps
   (mean, 95th percentile, max), and the share of prompts whose answer became the target.
2. Size: the shift is a fraction of the target move, which differs between groups. So also,
   per group, the median relative change of the target run (|target - clean| / |clean|), of the
   swap, and of the random swaps; and the median off-target movement (movement not towards the target).
   A group that reads the swapped circles changes about as much as the target run, and much more than
   under the other swap.
Output: results/sub/q2_analysis/ (shifts), results/sub/q2_sizes/ (sizes)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd.results import save

FOLDER = Path("results/sub/q2_swaps")
RUNS = FOLDER / "runs"
GROUPS = ["units", "tens", "dense cluster rest", "tens + dense cluster rest", "diff"]
N_RANDOM = 20
pd.set_option("display.width", 250)

# 1. shifts
rows = []
for f in sorted(RUNS.glob("*.csv")):
    df = pd.read_csv(f)
    pos, kind, which = f.stem.split("_")[:3]
    row = {"operand": pos, "circles": "fast" if kind == "digit" else "slow", "run": which,
           "n": len(df), "answer = target": df["predicted"].mean()}
    row.update({g: df[f"shift {g}"].mean() for g in GROUPS})
    rows.append(row)
runs = pd.DataFrame(rows)
swap = runs[runs["run"] == "swap"].set_index(["operand", "circles"])
rnd = runs[runs["run"] == "random"].groupby(["operand", "circles"])
table = swap[GROUPS + ["answer = target"]].copy()
for g in GROUPS:
    table[f"{g}, random mean"] = rnd[g].mean()
    table[f"{g}, random p95"] = rnd[g].quantile(0.95)
    table[f"{g}, random max"] = rnd[g].max()
save("results/sub/q2_analysis", {"source": str(RUNS), "measure": "mean shift towards the target run at \"=\""},
     table.reset_index())
print(table[GROUPS + ["answer = target"]].round(2).to_string(), "\n")
print(table[[c for c in table if "random max" in c]].round(2).to_string(), "\n")

# 2. sizes
rows = []
for pos in ["a", "b"]:
    for kind in ["digit", "slow"]:
        ref = np.load(FOLDER / "reference" / f"{pos}_{kind}.npz")
        sw = pd.read_csv(RUNS / f"{pos}_{kind}_swap.csv")
        rs = pd.concat([pd.read_csv(RUNS / f"{pos}_{kind}_random_{k:02d}.csv") for k in range(N_RANDOM)])
        for g in GROUPS:
            clean, target = ref[f"clean|{g}"], ref[f"target|{g}"]
            rows.append({"operand": pos, "circles": "fast" if kind == "digit" else "slow", "group": g,
                         "target move": np.median(np.linalg.norm(target - clean, axis=1) / np.linalg.norm(clean, axis=1)),
                         "swap change": sw[f"change {g}"].median(), "random change": rs[f"change {g}"].median(),
                         "swap off-target": sw[f"off-target {g}"].median(),
                         "random off-target": rs[f"off-target {g}"].median()})
sizes = pd.DataFrame(rows)
save("results/sub/q2_sizes", {"source": str(FOLDER), "measures": "medians over prompts of |x - clean| / |clean|"}, sizes)
print(sizes.round(2).to_string(index=False))
