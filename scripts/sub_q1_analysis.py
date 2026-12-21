"""Subtraction Q1 (results/sub/q1_runs) and the carry / borrow shift in both tasks.

1. Clean accuracy of subtraction, with and without the few-shot prefix, by borrow.
2. Outcome rates (N, U, M, B, X) of every real run, and the mean, 95th percentile and
   maximum over the random groups of each size; tens and units change split by borrow;
   prompts with a = b broken (the "answer is 0" features).
3. Shift of the tens digit when the units group is switched off: by how much the
   tens moved on prompts with and without a borrow (subtraction) or a carry (addition).
   A units pathway that also computes the borrow or carry moves the tens by exactly 1,
   in the direction of the lost (or invented) borrow or carry.
Output: results/sub/q1_analysis/*.csv
"""
from pathlib import Path

import pandas as pd

from helixadd.results import save

RUNS = Path("results/sub/q1_runs/runs")
OUT = "results/sub/q1_analysis"
OUTCOMES = list("NUMBX")


def rates(df):
    """Share of each outcome, of units / tens changes by borrow, and of a = b prompts broken."""
    row = {o: (df["outcome"] == o).mean() for o in OUTCOMES}
    for borrow, part in df.groupby("borrow"):
        tag = "borrow" if borrow else "no borrow"
        row[f"units changed, {tag}"] = part["outcome"].isin(["U", "B"]).mean()
        row[f"tens changed, {tag}"] = part["outcome"].isin(["M", "B"]).mean()
    zero = df[df["a"] == df["b"]]
    row["a = b broken"] = (zero["outcome"] != "N").mean()
    row["n a = b"] = len(zero)
    row["n"] = len(df)
    return row


def tens_shift(df, flag):
    """Rows: prompts with and without the flag (borrow or carry). Columns: how much the tens digit
    moved (pred // 10 - correct // 10), on prompts whose tens changed (outcome M or B)."""
    d = df[df["outcome"].isin(["M", "B"]) & df["pred"].notna()].copy()
    d["tens shift"] = (d["pred"] // 10 - d["correct"] // 10).astype(int).clip(-3, 3)
    return pd.crosstab(d[flag], d["tens shift"])


# 1. clean accuracy
clean = []
for name in ["clean_accuracy", "clean_accuracy_zeroshot"]:
    df = pd.read_csv(f"results/sub/{name}/data.csv")
    df["borrow"] = df["a"] % 10 < df["b"] % 10
    clean.append({"run": name, "accuracy": df["correct"].mean(), "wrong": int((~df["correct"]).sum()), "n": len(df),
                  "accuracy, borrow": df[df["borrow"]]["correct"].mean(),
                  "accuracy, no borrow": df[~df["borrow"]]["correct"].mean()})
clean = pd.DataFrame(clean)
save(f"{OUT}/clean", {"source": "results/sub/clean_accuracy*"}, clean)
print(clean.round(4).to_string(index=False), "\n")

# 2. outcome rates
rows = []
for f in sorted(RUNS.glob("*.csv")):
    name = f.stem.replace("__", " | ").replace("_", " ")
    is_random = name.startswith("random")
    row = {"run": name, "random": is_random, "group": name.split(" | ")[1] if is_random else name}
    row.update(rates(pd.read_csv(f)))
    rows.append(row)
runs = pd.DataFrame(rows)
real = runs[~runs["random"]].drop(columns=["random", "group"]).set_index("run")
rnd = runs[runs["random"]].drop(columns=["random", "run"]).groupby("group")
cols = OUTCOMES + ["a = b broken"]
random_summary = pd.concat({"mean": rnd[cols].mean(), "p95": rnd[cols].quantile(0.95), "max": rnd[cols].max()}, axis=1)
save(f"{OUT}/outcomes", {"source": str(RUNS)}, real.reset_index())
save(f"{OUT}/random", {"source": str(RUNS), "stats": "mean, 95th percentile, max over the random groups"},
     random_summary.reset_index())
print(real.round(3).to_string(), "\n")
print(random_summary.round(3).to_string(), "\n")

# 3. tens shift when the units group is off
shifts = {
    "subtraction, units cluster, zero": (RUNS / "units,_zero.csv", "borrow"),
    "subtraction, units cluster, mean": (RUNS / "units,_mean.csv", "borrow"),
    "addition, last digit supernode, zero": (Path("results/q1_runs/runs/last_digit.csv"), "carry"),
    "addition, units cluster, mean": (Path("results/q1_cluster5_split/runs/cluster_units,_mean.csv"), "carry"),
}
tables = []
for name, (path, flag) in shifts.items():
    if not path.exists():
        print("missing", path)
        continue
    t = tens_shift(pd.read_csv(path), flag)
    print(name); print(t.to_string(), "\n")
    t = t.reset_index().rename(columns={flag: "flag"})
    t.insert(0, "flag name", flag)
    t.insert(0, "run", name)
    tables.append(t)
shift = pd.concat(tables, ignore_index=True)
shift.columns = [str(c) for c in shift.columns]
save(f"{OUT}/tens_shift", {"runs": {k: str(v[0]) for k, v in shifts.items()},
                           "shift": "pred // 10 - correct // 10 on prompts with outcome M or B, clipped to [-3, 3]"},
     shift)
