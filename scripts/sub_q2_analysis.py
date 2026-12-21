"""Subtraction Q2 (results/sub/q2_swaps): which circles of each operand each group reads.

Per swap (operand a or b, fast or slow circles): the mean shift of each group at "=" towards
the target run, the same for the 20 random-direction swaps (mean, 95th percentile, max),
and the share of prompts whose answer changed to the target a' - b'.
Output: results/sub/q2_analysis/
"""
from pathlib import Path

import pandas as pd

from helixadd.results import save

RUNS = Path("results/sub/q2_swaps/runs")
GROUPS = ["units", "tens", "dense cluster rest", "tens + dense cluster rest", "diff"]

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
pd.set_option("display.width", 250)
print(table[GROUPS + ["answer = target"]].round(2).to_string(), "\n")
print(table[[c for c in table if "random" in c and ("mean" in c or "max" in c)]].round(2).to_string())
