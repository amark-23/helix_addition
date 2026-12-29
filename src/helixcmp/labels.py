"""Labeling max(a, b) features with R^2 of group means, as in helixadd.labels and helixsub.labels.

The answer is m = max(a, b). Its last digit, tens digit and value play the role of the
sum's in addition. "a > b" (which operand is the answer), "a = b" and "same tens" (the
hard case) form the order family. "sum mod 10" is kept as a control: a feature that
tracks it would be computing addition on a comparison prompt.
"""
import numpy as np
import pandas as pd

from helixadd.labels import SETTINGS, assign_label, best_and_margin, is_mostly_active
from helixadd.scoring import N_FEATURES, feature_matrix, r2_all, range_r2
from helixsub.labels import r2_additive_ls

VARIABLES = {
    # name           family
    "a mod 10":      "last digit",
    "b mod 10":      "last digit",
    "max mod 10":    "last digit",   # units of the answer
    "min mod 10":    "last digit",
    "units (a, b)":  "last digit",   # lookup: both units digits together
    "a // 10":       "magnitude",
    "b // 10":       "magnitude",
    "max // 10":     "magnitude",    # tens of the answer
    "min // 10":     "magnitude",
    "tens (a, b)":   "magnitude",    # lookup: both tens digits together
    "a > b":         "order",        # which operand is the answer
    "a = b":         "order",
    "same tens":     "order",
    "max":           "exact max",    # the answer itself, 100 groups
    "sum mod 10":    "addition",
}

RANGES = {
    "a range":    "magnitude",
    "b range":    "magnitude",
    "max range":  "magnitude",
    "min range":  "magnitude",
    "diff range": "order",           # a - b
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
    "a mod 10": "operand", "b mod 10": "operand", "a // 10": "operand", "b // 10": "operand",
    "a range": "operand", "b range": "operand", "tens separate": "operand", "units separate": "operand",
    "max mod 10": "answer", "max // 10": "answer", "max": "answer", "max range": "answer",
    "min mod 10": "other operand", "min // 10": "other operand", "min range": "other operand",
    "units (a, b)": "lookup table", "tens (a, b)": "lookup table",
    "a > b": "order", "a = b": "order", "same tens": "order", "diff range": "order",
    "sum mod 10": "sum",
}

NESTED = {
    "max":          ["max mod 10", "max // 10", "max range"],
    "units (a, b)": ["a mod 10", "b mod 10", "max mod 10", "min mod 10", "sum mod 10"],
    "tens (a, b)":  ["a // 10", "b // 10", "max // 10", "min // 10", "a > b", "same tens"],
}

FLEXIBLE = "tens (a, b)"   # must beat every other variable by delta_flex


def variables(a, b):
    """Group number of every prompt, for every variable in VARIABLES."""
    m, n = np.maximum(a, b), np.minimum(a, b)
    groups = {
        "a mod 10":     a % 10,
        "b mod 10":     b % 10,
        "max mod 10":   m % 10,
        "min mod 10":   n % 10,
        "units (a, b)": (a % 10) * 10 + b % 10,
        "a // 10":      a // 10,
        "b // 10":      b // 10,
        "max // 10":    m // 10,
        "min // 10":    n // 10,
        "tens (a, b)":  (a // 10) * 10 + b // 10,
        "a > b":        (a > b).astype(int),
        "a = b":        (a == b).astype(int),
        "same tens":    (a // 10 == b // 10).astype(int),
        "max":          m,
        "sum mod 10":   (a + b) % 10,
    }
    assert groups.keys() == VARIABLES.keys()
    return groups


def raw_scores(X, a, b):
    """R^2 of every variable for every column of X (plus the best range's lo and L)."""
    out = {}
    groups = variables(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, g in groups.items():
            out[name] = r2_all(X, g)
        for name, (_, v1, v2) in ADDITIVE.items():
            out[name] = r2_additive_ls(X, groups[v1], groups[v2])
        for name, v, shift in [("a range", a, 0), ("b range", b, 0), ("max range", np.maximum(a, b), 0),
                               ("min range", np.minimum(a, b), 0), ("diff range", a - b + 99, 99)]:
            out[name], lo, out[name + " L"] = range_r2(X, v)
            out[name + " lo"] = lo - shift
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
    """One row per feature firing on at least min_prompts prompts: R^2 of every variable (value and
    on/off shape), the best variable, role and family.
    """
    a, b = data["a"], data["b"]
    X, ids = feature_matrix(data, s["min_prompts"])
    value = raw_scores(X, a, b)
    shape = raw_scores((X > 0).astype(np.float32), a, b)
    df = pd.DataFrame({"layer": ids // N_FEATURES, "feature": ids % N_FEATURES, "n_prompts": (X > 0).sum(axis=0)})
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
