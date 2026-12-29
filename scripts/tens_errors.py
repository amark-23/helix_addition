"""When the units side is disturbed, do the tens follow the carry or the nearest ten?

For runs that switch off the units side at "=" or remove the fast circles of an operand: how often
the tens digit goes up or down, split by carry (or borrow) and by the last digit of the correct
answer. A lost carry would lower the tens at any last digit. An answer that stays near the correct
one raises them when the last digit is high and lowers them when it is low.

Input: results/q1_runs, q1_whole_clusters, q1_cluster5_split, q2_posthoc, sub/q1_runs (and
results/rerun/q2_posthoc for the removals, if it exists).
Output: printed tables, results/tens_errors/by_last_digit.csv (shares of prompts whose tens went up
or down) and results/tens_errors/distance.csv (how far the answers with changed tens are from the
correct one, and how many tens moved by more than one).
"""
from pathlib import Path

import pandas as pd

OUT = Path("results/tens_errors")
BANDS = {"0-2": range(0, 3), "3-6": range(3, 7), "7-9": range(7, 10)}
REMOVAL = next(p for p in [Path("results/rerun/q2_posthoc/runs"), Path("results/q2_posthoc/runs")]
               if (p / "a_remove_digit+2.csv").exists())
RUNS = {
    "addition, last-digit supernode, zero": Path("results/q1_runs/runs/last_digit.csv"),
    "addition, units cluster, zero": Path("results/q1_whole_clusters/runs/cluster_4.csv"),
    "addition, units cluster, mean": Path("results/q1_cluster5_split/runs/cluster_units,_mean.csv"),
    "addition, fast circles of a removed": REMOVAL / "a_remove_digit+2.csv",
    "addition, fast circles of b removed": REMOVAL / "b_remove_digit+2.csv",
    "subtraction, units cluster, zero": Path("results/sub/q1_runs/runs/units,_zero.csv"),
    "subtraction, units cluster, mean": Path("results/sub/q1_runs/runs/units,_mean.csv"),
}

bands, distance = [], []
for name, path in RUNS.items():
    df = pd.read_csv(path)
    flag = "borrow" if name.startswith("subtraction") else "carry"
    correct = df["a"] - df["b"] if flag == "borrow" else df["a"] + df["b"]
    tens = df["pred"] // 10 - correct // 10
    for value in [False, True]:
        for band, last_digits in BANDS.items():
            here = (df[flag] == value) & (correct % 10).isin(last_digits)
            bands.append({"run": name, "carry or borrow": value, "last digit of the answer": band, "prompts": here.sum(),
                          "tens up": (tens[here] > 0).mean(), "tens down": (tens[here] < 0).mean()})
    changed = tens.fillna(0) != 0
    error = (df["pred"] - correct)[changed].abs()
    distance.append({"run": name, "tens changed": changed.sum(), "within 5": (error <= 5).mean(),
                     "tens moved by more than one": (tens[changed].abs() > 1).sum()})

OUT.mkdir(parents=True, exist_ok=True)
bands, distance = pd.DataFrame(bands), pd.DataFrame(distance)
bands.to_csv(OUT / "by_last_digit.csv", index=False)
distance.to_csv(OUT / "distance.csv", index=False)
for name, part in bands.groupby("run", sort=False):
    print(name)
    print(part.drop(columns="run").round(3).to_string(index=False), "\n")
print(distance.round(3).to_string(index=False))
