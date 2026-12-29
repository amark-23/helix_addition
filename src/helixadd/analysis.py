"""Q1 analysis: outcome rates, the pathway test against random groups, and the internal test."""
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd import q1
from helixadd.readout import outcome, parse_answer_strict

CATS = ["N", "U", "M", "B", "X"]
RUNS = Path("results/q1_runs/runs")


def load_runs(names=None, strict=False):
    """All runs as one table with a "run" column.

    names: runs to load (default: the whole plan). strict: read every answer again with
    readout.parse_answer_strict, as a sensitivity check.
    """
    names = list(q1.plan()) if names is None else names
    parts = []
    for name in names:
        df = pd.read_csv(RUNS / q1.file_name(name), keep_default_na=False, na_values=[""])
        df["run"] = name
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    if strict:
        df["outcome"] = [outcome(parse_answer_strict(str(r)), c) for r, c in zip(df["raw"], df["correct"])]
    return df


def rates(df, subset="all"):
    """Share of each outcome per run, on all, carry or no-carry prompts."""
    if subset == "carry":
        df = df[df["carry"]]
    elif subset == "no-carry":
        df = df[~df["carry"]]
    r = pd.crosstab(df["run"], df["outcome"], normalize="index")
    return r.reindex(columns=CATS, fill_value=0.0)


def random_names(group):
    """Names of the random groups drawn for `group`."""
    return [f"random | {group} | {k:03d}" for k in range(q1.N_RANDOM)]


def bootstrap_rate(df, cat, n=1000, seed=0):
    """95% interval of the share of `cat` in one run, resampling prompts."""
    hits = (df["outcome"] == cat).to_numpy()
    rng = np.random.default_rng(seed)
    means = hits[rng.integers(0, len(hits), (n, len(hits)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def primary_rule(df, group, kind):
    """The pathway test for one group against its random groups.

    kind "last digit": on prompts without a carry, U above the random 95th percentile and M at
    most the random 95th percentile. kind "magnitude": on all prompts, the same with M and U
    swapped. Returns a dict with both rates, their intervals, both thresholds and the verdict.
    """
    subset = "no-carry" if kind == "last digit" else "all"
    effect, other = ("U", "M") if kind == "last digit" else ("M", "U")
    r = rates(df[df["run"].isin([group] + random_names(group))], subset)
    rand = r.loc[random_names(group)]
    real = r.loc[group]
    p95_eff, p95_oth = np.percentile(rand[effect], 95), np.percentile(rand[other], 95)
    sub = df[(df["run"] == group) & (~df["carry"] if subset == "no-carry" else True)]
    return {
        "group": group, "prompts": subset, "n_prompts": len(sub),
        f"effect ({effect})": real[effect], f"effect CI": tuple(bootstrap_rate(sub, effect).round(3)),
        f"random p95 ({effect})": p95_eff,
        f"other ({other})": real[other], f"other CI": tuple(bootstrap_rate(sub, other).round(3)),
        f"random p95 ({other})": p95_oth,
        "effect passes": real[effect] > p95_eff, "other passes": real[other] <= p95_oth,
        "passes": (real[effect] > p95_eff) and (real[other] <= p95_oth),
    }


def internal_change(df, run, watched):
    """Mean over prompts of |S_after - S_before| / S_before, where S is the summed activation of
    the watched group at "=" and `run` is the run compared with the clean one.
    """
    col = f"S {watched}"
    before = df[df["run"] == "clean"].set_index(["a", "b"])[col]
    after = df[df["run"] == run].set_index(["a", "b"])[col]
    return float(((after - before).abs() / before).mean())


def internal_rule(df, group, watched):
    """Does switching off `group` change the watched group more than its random groups do?

    Passes if the change is at most the random 95th percentile.
    """
    real = internal_change(df, group, watched)
    rand = [internal_change(df, r, watched) for r in random_names(group)]
    p95 = np.percentile(rand, 95)
    return {"suppressed": group, "watched": watched, "change": real, "random p95": p95,
            "random median": float(np.median(rand)), "passes": real <= p95}


def logit_drop(df, run):
    """Mean drop in the correct answer's logit at the first generated position (clean - run)."""
    clean = df[df["run"] == "clean"].set_index(["a", "b"])["logit_correct"]
    after = df[df["run"] == run].set_index(["a", "b"])["logit_correct"]
    return float((clean - after).mean())
