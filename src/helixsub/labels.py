"""Labeling subtraction features with R^2 of group means, as in helixadd.labels.

Differences from addition:
- The prompts cover the triangle a >= b, not the full grid. The additive
  models are fitted by least squares, since the group-means shortcut in
  helixadd.scoring.r2_additive needs a complete grid.
- With a >= b, max = a and min = b, so the comparison variables of addition
  are dropped. "a = b" stays (the answer is 0).
- The answer is d = a - b. Its last digit, tens digit and value replace the
  sum's.
- "sum mod 10" and "sum // 10" (of a + b) are kept as a control: a feature
  that tracks them would be computing addition on a subtraction prompt.
"""
import numpy as np
import pandas as pd

from helixadd.labels import SETTINGS, assign_label, best_and_margin, is_mostly_active
from helixadd.scoring import N_FEATURES, feature_matrix, r2_all, range_r2

VARIABLES = {
    # name           family
    "a mod 10":      "last digit",
    "b mod 10":      "last digit",
    "diff mod 10":   "last digit",
    "units (a, b)":  "last digit",   # lookup: both units digits together
    "borrow":        "last digit",   # a mod 10 < b mod 10
    "a // 10":       "magnitude",
    "b // 10":       "magnitude",
    "diff // 10":    "magnitude",
    "tens (a, b)":   "magnitude",    # lookup: both tens digits together
    "a = b":         "magnitude",
    "diff":          "exact diff",   # a - b itself, 100 groups
    "sum mod 10":    "addition",
    "sum // 10":     "addition",
}

RANGES = {
    "a range":    "magnitude",
    "b range":    "magnitude",
    "diff range": "magnitude",
}

ADDITIVE = {
    "tens separate":  ("magnitude",  "a // 10",  "b // 10"),
    "units separate": ("last digit", "a mod 10", "b mod 10"),
}

INTERACTION = {
    "tens (a, b)":  "tens separate",
    "units (a, b)": "units separate",
}

FAMILY = {**VARIABLES, **RANGES, **{k: v[0] for k, v in ADDITIVE.items()}}

ROLE = {
    "a mod 10":       "operand",
    "b mod 10":       "operand",
    "a // 10":        "operand",
    "b // 10":        "operand",
    "a range":        "operand",
    "b range":        "operand",
    "tens separate":  "operand",
    "units separate": "operand",
    "diff mod 10":    "difference",
    "diff // 10":     "difference",
    "diff":           "difference",
    "diff range":     "difference",
    "a = b":          "difference",
    "units (a, b)":   "lookup table",
    "tens (a, b)":    "lookup table",
    "borrow":         "lookup table",
    "sum mod 10":     "sum",
    "sum // 10":      "sum",
}

NESTED = {
    "diff":         ["diff mod 10", "diff // 10", "a = b", "diff range"],   # all functions of a - b
    "units (a, b)": ["a mod 10", "b mod 10", "diff mod 10", "borrow", "sum mod 10"],
    "tens (a, b)":  ["a // 10", "b // 10"],
}

FLEXIBLE = "tens (a, b)"   # must beat every other variable by delta_flex


def variables(a, b):
    """Group number of every prompt, for every variable in VARIABLES."""
    d, s = a - b, a + b
    groups = {
        "a mod 10":     a % 10,
        "b mod 10":     b % 10,
        "diff mod 10":  d % 10,
        "units (a, b)": (a % 10) * 10 + b % 10,
        "borrow":       (a % 10 < b % 10).astype(int),
        "a // 10":      a // 10,
        "b // 10":      b // 10,
        "diff // 10":   d // 10,
        "tens (a, b)":  (a // 10) * 10 + b // 10,
        "a = b":        (a == b).astype(int),
        "diff":         d,
        "sum mod 10":   s % 10,
        "sum // 10":    s // 10,
    }
    assert groups.keys() == VARIABLES.keys()
    return groups


def r2_additive_ls(X, g1, g2):
    """R^2 of mean + effect of g1's group + effect of g2's group, fitted by least squares.

    Works on any set of prompts. On a complete grid it equals helixadd.scoring.r2_additive.
    """
    def one_hot(g):
        """Indicator columns of a grouping, without the first group (the intercept covers it)."""
        G = np.zeros((len(g), g.max() + 1), dtype=np.float64)
        G[np.arange(len(g)), g] = 1
        return G[:, 1:]
    D = np.hstack([np.ones((len(g1), 1)), one_hot(g1), one_hot(g2)])
    beta, *_ = np.linalg.lstsq(D, X.astype(np.float64), rcond=None)
    resid = ((X - D @ beta) ** 2).sum(axis=0)
    total = ((X - X.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - resid / total


def raw_scores(X, a, b):
    """R^2 of every variable for every column of X (plus the best range's lo and L)."""
    out = {}
    groups = variables(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, g in groups.items():
            out[name] = r2_all(X, g)
        for name, (_, v1, v2) in ADDITIVE.items():
            out[name] = r2_additive_ls(X, groups[v1], groups[v2])
        for name, v in [("a range", a), ("b range", b), ("diff range", a - b)]:
            out[name], out[name + " lo"], out[name + " L"] = range_r2(X, v)
    return pd.DataFrame(out).fillna(0.0)


def effective(r, s=SETTINGS):
    """Set a variable to 0 for the features where it wins only by being finer or more flexible.

    Same rules as helixadd.labels.effective, with this task's NESTED and INTERACTION tables.
    """
    eff = r[list(FAMILY)].copy()
    for fine, contained in NESTED.items():
        eff[fine] = eff[fine].where(r[fine] - r[contained].max(axis=1) >= s["delta"], 0.0)
    for name, (_, v1, v2) in ADDITIVE.items():
        eff[name] = eff[name].where(r[name] - r[[v1, v2]].max(axis=1) >= s["delta"], 0.0)
    for joint, additive in INTERACTION.items():
        eff[joint] = eff[joint].where(r[joint] - r[additive] >= s["delta_int"], 0.0)
    others = eff.drop(columns=FLEXIBLE).max(axis=1)
    eff[FLEXIBLE] = eff[FLEXIBLE].where(r[FLEXIBLE] - others >= s["delta_flex"], 0.0)
    return eff


def score_features(data, s=SETTINGS):
    """One row per feature firing on at least min_prompts prompts: R^2 of every
    variable (value and on/off shape), the best variable, role and family."""
    a, b = data["a"], data["b"]
    X, ids = feature_matrix(data, s["min_prompts"])
    value = raw_scores(X, a, b)
    shape = raw_scores((X > 0).astype(np.float32), a, b)

    df = pd.DataFrame({"layer": ids // N_FEATURES, "feature": ids % N_FEATURES,
                       "n_prompts": (X > 0).sum(axis=0)})
    for col in value.columns:
        df["value: " + col] = value[col]
        df["shape: " + col] = shape[col]

    eff_v, eff_s = effective(value, s), effective(shape, s)
    eff = np.maximum(eff_v, eff_s)
    df["best_var"] = eff.idxmax(axis=1)
    df["best_r2"] = eff.max(axis=1)
    df["best_basis"] = np.where(eff_s.max(axis=1) > eff_v.max(axis=1), "shape", "value")
    df["best_role"], df["role_margin"] = best_and_margin(eff, ROLE)
    df["best_family"], df["family_margin"] = best_and_margin(eff, FAMILY)
    df["mostly_active"] = is_mostly_active(df["n_prompts"], len(a), s["mostly_active"])
    for axis in ["role", "family"]:
        df[axis] = [assign_label(r.best_r2, r[f"{axis}_margin"], r[f"best_{axis}"], s["r2_min"], s["margin_min"])
                    for _, r in df.iterrows()]
    df.loc[df["mostly_active"], "role"] = "mostly active"
    return df
