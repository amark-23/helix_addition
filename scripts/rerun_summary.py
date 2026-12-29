"""The numbers of the paper that use the helix fit, from results/ and from results/rerun/ (notebook 31).

Output: printed table and results/rerun/summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OLD, NEW = Path("results"), Path("results/rerun")
rows = []


def add(what, f):
    """f(root) -> number; missing files give an empty cell."""
    values = []
    for root in [OLD, NEW]:
        try:
            values.append(float(f(root)))
        except FileNotFoundError:
            values.append(np.nan)
    rows.append((what, *values))


def runs(name):
    """Loader of one run, given the results root."""
    return lambda root: pd.read_csv(root / name)


def share(name, test):
    """Percentage of prompts of one run that pass `test`."""
    return lambda root: 100 * test(pd.read_csv(root / name)).mean()


def wrong(kind):
    """Test: the units ("U") or the tens ("M") are wrong, alone or together."""
    return lambda d: d["outcome"].isin([kind, "B"])


def followed(d):
    """Test: the tens are those of the target prompt."""
    return d["pred"] // 10 == (d["a2"] + d["b2"]) // 10


def nearest(root, p):
    """Carry-flip answers equal to the number nearest the old sum with the new last digit (no ties)."""
    d = pd.read_csv(root / f"q2_carry/runs/{p}_carry_flip_fast+2.csv")
    old, new = d["a"] + d["b"], d["a2"] + d["b2"]
    step = (new - old + 5) % 10 - 5
    keep = (new - old).abs() != 5
    return 100 * (d["pred"] == old + step)[keep].mean()


def patch(root, p, periods, stat):
    """Smallest or largest patching share over the points, for one operand and period set."""
    d = pd.read_csv(root / "helix_patching_periods/data.csv").query("position == @p")
    t = d.pivot_table(index="point", columns="method", values="logit difference")
    return getattr(t[periods] / t["layer patch"], stat)()


for p in "ab":
    for periods in ["4 periods", "5 periods", "7 periods"]:
        for stat in ["min", "max"]:
            add(f"patching share, {periods}, {p}, {stat}", lambda r: patch(r, p, periods, stat))
    for name in ["4: 100, 10, 5, 2", "5: 100, 50, 10, 5, 2", "7: all"]:
        add(f"held-out R2, {name}, {p}", lambda r: pd.read_csv(r / "period_sets/data.csv").query(
            "set == @name and position == @p and point <= 11")["explained"].mean())
for task, folder, groups in [("addition", "q2_cluster_swaps", ["units", "tens"]),
                             ("subtraction", "sub/q2_swaps", ["units", "tens"])]:
    for p in "ab":
        for kind in ["digit", "slow"]:
            f = f"{folder}/runs/{p}_{kind}_swap.csv"
            label = f"{task}, {'fast' if kind == 'digit' else 'slow'} swap of {p}"
            add(f"{label}: target answer (%)", share(f, lambda d: d["predicted"]))
            for g in groups:
                add(f"{label}: median shift, {g}", lambda r: runs(f)(r)[f"shift {g}"].median())
                add(f"{label}: median change, {g}", lambda r: runs(f)(r)[f"change {g}"].median())
for p in "ab":
    add(f"swap of 10, 5, 2 only, {p}: target answer (%)",
        share(f"q2_posthoc/runs/{p}_grid_10,5,2_main_pairs.csv", lambda d: d["predicted"]))
    for k in ["digit+2", "slow", "period 100", "period 50", "period 10", "period 5", "period 3.33333", "period 2.5", "period 2"]:
        f = f"q2_posthoc/runs/{p}_remove_{k.replace(' ', '_')}.csv"
        add(f"removal of {k}, {p}: units wrong (%)", share(f, wrong("U")))
        add(f"removal of {k}, {p}: tens wrong (%)", share(f, wrong("M")))
    f = f"q2_slow_line/runs/{p}_swap_slow+line.csv"
    add(f"slow circles and line, swap of {p}: target answer (%)", share(f, lambda d: d["predicted"]))
    for g in ["units", "tens"]:
        add(f"slow circles and line, swap of {p}: median shift, {g}", lambda r: runs(f)(r)[f"shift {g}"].median())
    f = f"q2_slow_line/runs/{p}_remove_slow+line.csv"
    add(f"removal of slow circles and line, {p}: units wrong (%)", share(f, wrong("U")))
    add(f"removal of slow circles and line, {p}: tens wrong (%)", share(f, wrong("M")))
    for k in ["fast+2", "fast+2+50"]:
        add(f"carry flip, {k}, {p}: tens follow (%)", share(f"q2_carry/runs/{p}_carry_flip_{k}.csv", followed))
    add(f"carry flip, fast+2, {p}: nearest-number rule (%)", lambda r: nearest(r, p))

# max(a, b): the first run is kept only as summaries
old_max = pd.read_csv(OLD / "cmp/q2_analysis/runs/data.csv", index_col=0)["other operand, edited is max"]
old_kept = pd.read_csv(OLD / "cmp/q2_analysis/kept/data.csv", index_col=0)
for p in "ab":
    for part in ["fast", "slow"]:
        run = f"{p}_remove_{part}"
        f = NEW / f"cmp/q2_removal/runs/{run}.csv"
        new = [np.nan] * 3
        if f.exists():
            d = pd.read_csv(f)
            m = d[d[p] == d["correct"]]
            kept = m[~m["other operand"]]
            new = [100 * m["other operand"].mean(), len(kept), (kept["outcome"] != "N").sum()]
        rows.append((f"max, {run}: other operand when the edited one is larger (%)", old_max[run], new[0]))
        rows.append((f"max, {run}: larger operand still chosen (n)", old_kept.loc[run, "still chosen"], new[1]))
        rows.append((f"max, {run}: of these, wrong digit (n)", old_kept.loc[run, "wrong digit"], new[2]))

table = pd.DataFrame(rows, columns=["number", "first run", "rerun"])
NEW.mkdir(parents=True, exist_ok=True)
table.to_csv(NEW / "summary.csv", index=False)
print(table.round(3).to_string(index=False))
