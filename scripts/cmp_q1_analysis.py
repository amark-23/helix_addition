"""max(a, b), Q1: what each group changes when it is switched off or set to its mean.

Input:  results/cmp/q1_runs/runs/*.csv
Output: results/cmp/q1_analysis/outcomes  per run: N/U/M/B/X, answers equal to the other operand,
                                           same-tens and different-tens prompts
        results/cmp/q1_analysis/random    95th percentile of the random groups
        results/cmp/q1_analysis/by_gap    share answering the other operand, by |a - b| and by side
"""
import json
from pathlib import Path

import pandas as pd

RUNS = Path("results/cmp/q1_runs/runs")
OUT = Path("results/cmp/q1_analysis")
GAPS = [0, 5, 10, 20, 40, 99]


def save(df, name, params):
    """Save one table with its parameters under OUT/name."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "data.csv")
    (d / "params.json").write_text(json.dumps(params, indent=2))
    print(name, len(df))


def summary(d):
    """Outcome shares of one run (percent), and how often the answer is the other operand."""
    changed = d["outcome"] != "N"
    same = d["same tens"]
    r = {k: (d["outcome"] == k).mean() * 100 for k in "NUMBX"}
    r.update({"changed": changed.mean() * 100,
              "other operand": d["other operand"].mean() * 100,
              "changed, not other operand": (changed & ~d["other operand"]).sum(),
              "other operand, same tens": d["other operand"][same].mean() * 100,
              "other operand, different tens": d["other operand"][~same].mean() * 100,
              "n same tens": int(same.sum()), "n": len(d)})
    return r


runs = {f.stem: pd.read_csv(f) for f in sorted(RUNS.glob("*.csv"))}
table = pd.DataFrame({name: summary(d) for name, d in runs.items()}).T
table.index.name = "run"
real = table[~table.index.str.startswith("random")]
save(real, "outcomes", {"runs": str(RUNS), "outcome": "N/U/M/B/X against max(a, b)",
                        "other operand": "answer equals min(a, b)"})

rnd = table[table.index.str.startswith("random")].copy()
rnd["group"] = rnd.index.str.extract(r"random__(.*),_zero", expand=False).values
p95 = rnd.groupby("group").quantile(0.95, numeric_only=True)
p95["n random"] = rnd.groupby("group").size()
save(p95, "random", {"statistic": "95th percentile over random groups", "setting": "zero"})

rows = []
for name in real.index:
    d = runs[name]
    gap = pd.cut((d["a"] - d["b"]).abs(), GAPS, include_lowest=False)
    for (g, side), part in d.groupby([gap, d["a"] > d["b"]], observed=True):
        rows.append({"run": name, "gap": str(g), "larger": "a" if side else "b",
                     "other operand": part["other operand"].mean() * 100, "n": len(part)})
save(pd.DataFrame(rows).set_index("run"), "by_gap", {"gap": "|a - b| bins " + str(GAPS),
                                                       "larger": "which operand is the max"})
