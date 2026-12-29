"""max(a, b): removing an operand's fast or slow circles.

Input:  results/cmp/q2_removal/runs/*.csv
Output: results/cmp/q2_analysis/runs     per run: answers changed, answers equal to the other operand,
                                          other changes, split by whether the edited operand is the max
        results/cmp/q2_analysis/random   median and maximum of the random removals of the same size
        results/cmp/q2_analysis/kept     prompts where the edited operand is the max and is still chosen:
                                          how often its digits come out wrong
        results/cmp/q2_analysis/by_gap   answers equal to the other operand by |a - b| and by the max,
                                          edited operand = max
"""
import json
from pathlib import Path

import pandas as pd

RUNS = Path("results/cmp/q2_removal/runs")
OUT = Path("results/cmp/q2_analysis")
BINS = {"gap": [0, 5, 10, 20, 40, 99], "max": [-1, 19, 39, 59, 79, 99]}


def save(df, name, params):
    """Save one table with its parameters under OUT/name."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "data.csv")
    (d / "params.json").write_text(json.dumps(params, indent=2))
    print(name, len(df))


def summary(d, op):
    """Shares of changed answers in one run (percent). op: the edited operand, or None for the clean run."""
    changed = d["outcome"] != "N"
    other = d["other operand"]
    r = {"changed": changed.mean() * 100, "other operand": other.mean() * 100,
         "other change": (changed & ~other).mean() * 100, "n": len(d)}
    if op:
        edited_max = d[op] == d["correct"]
        r["other operand, edited is max"] = other[edited_max].mean() * 100
        r["other operand, edited is min"] = other[~edited_max].mean() * 100
        r["n edited is max"] = int(edited_max.sum())
    return r


runs = {f.stem: pd.read_csv(f) for f in sorted(RUNS.glob("*.csv"))}
table = pd.DataFrame({n: summary(d, None if n == "clean" else n[0]) for n, d in runs.items()}).T
table.index.name = "run"
real = table[~table.index.str.contains("random")]
save(real, "runs", {"runs": str(RUNS), "other operand": "answer equals min(a, b)",
                    "other change": "answer changed but is not the other operand"})

rnd = table[table.index.str.contains("random")].copy()
rnd["group"] = rnd.index.str.replace(r"_random_\d+", "", regex=True)
stats = rnd.groupby("group").agg(["median", "max"])
stats.columns = [f"{c} ({s})" for c, s in stats.columns]
save(stats, "random", {"statistic": "median and maximum over the random removals of the same size"})

rows, gap_rows = [], []
for name in real.index.drop("clean"):
    d, op = runs[name], name[0]
    m = d[d[op] == d["correct"]]
    kept = m[~m["other operand"]]
    rows.append({"run": name, "edited is max": len(m), "still chosen": len(kept),
                 "wrong digit": int((kept["outcome"] != "N").sum()),
                 **{f"outcome {o}": int((kept["outcome"] == o).sum()) for o in "UMBX"}})
    for key, bins in BINS.items():
        x = (m["a"] - m["b"]).abs() if key == "gap" else m["correct"]
        for b, part in m.groupby(pd.cut(x, bins), observed=True):
            gap_rows.append({"run": name, "by": key, "bin": str(b),
                             "other operand": part["other operand"].mean() * 100, "n": len(part)})
save(pd.DataFrame(rows).set_index("run"), "kept", {"subset": "edited operand is the max and is still the answer"})
save(pd.DataFrame(gap_rows).set_index("run"), "by_gap", {"subset": "edited operand is the max", "bins": BINS})
