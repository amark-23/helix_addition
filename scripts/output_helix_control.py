"""Does "=" hold the sum before layer 12? The answer helix against a more detailed operand model.

The operands' helices may miss part of what "=" holds about a and b. A gain from the sum's
digits or circles could then come from the size of the operands. So the gains are measured twice:
- over "helices": the helix of a and the helix of b (the operand model of the answer helix);
- over "detailed": a lookup of a and of b, lookups of the units and tens of the larger and the
  smaller operand, and the terms a * b, max(a, b) and (a - b)^2.

Terms added to each: the sum's digits (one-hot units and tens), its units alone, its tens alone,
its circles, and the digits of a shuffled sum as a control. Held-out R^2 over all dimensions,
5-fold, with the same folds as scripts/output_helix_analysis.py.

Every fit is linear in the vectors Y, so its held-out residual is W Y for a fixed matrix W, and the
sum of squares of W Y follows from Y Y^T. This avoids refitting 2,048 outputs per model.

Input: results/eq_resid/data.npz (notebook 23, not in git).
Output: printed table and results/output_helix_control/ (R^2 per layer, operand model and added term).
"""
import numpy as np
import pandas as pd

from helixadd.output_helix import N_FOLDS, circles, helix_features
from helixadd.results import load_if_exists, save

FOLDER = "results/output_helix_control"
POINTS = range(4, 16)                  # after layer 3 to after layer 14
SEED, SHUFFLE_SEED = 0, 1


def one_hot(g):
    """Indicator columns of a grouping, without the first group."""
    return np.eye(g.max() + 1)[g][:, 1:]


def digits(s):
    """One-hot units and tens of s."""
    return np.concatenate([one_hot(s % 10), one_hot(s // 10)], axis=1)


def design_matrices(a, b):
    """{(operand model, added term): matrix with one row per prompt}. Added term "none": the operands alone."""
    s, hi, lo = a + b, np.maximum(a, b), np.minimum(a, b)
    shuffled = s[np.random.default_rng(SHUFFLE_SEED).permutation(len(s))]
    operands = {
        "helices": np.concatenate([helix_features(a), helix_features(b)], axis=1),
        "detailed": np.concatenate([one_hot(a), one_hot(b), np.stack([a * b / 100, hi / 10, (a - b) ** 2 / 100], axis=1),
                                    one_hot(hi // 10), one_hot(lo // 10), one_hot(hi % 10), one_hot(lo % 10)], axis=1),
    }
    added = {"none": None, "digits": digits(s), "units": one_hot(s % 10), "tens": one_hot(s // 10),
             "circles": circles(s), "shuffled digits": digits(shuffled)}
    return {(o, k): X if Z is None else np.concatenate([X, Z], axis=1)
            for o, X in operands.items() for k, Z in added.items()}


def residual_matrices(designs, n):
    """Per fold, W with residual = W Y on the held-out prompts, for every design; key "total": deviations from their mean."""
    out = []
    for test in np.array_split(np.random.default_rng(SEED).permutation(n), N_FOLDS):
        train = np.setdiff1d(np.arange(n), test)
        identity = np.zeros((len(test), n))
        identity[np.arange(len(test)), test] = 1
        W = {"total": identity.copy()}
        W["total"][:, test] -= 1 / len(test)
        for key, X in designs.items():
            mean = X[train].mean(axis=0)
            U, S, Vt = np.linalg.svd(X[train] - mean, full_matrices=False)
            keep = S > 1e-8 * S[0]
            predict = ((X[test] - mean) @ Vt[keep].T / S[keep]) @ U[:, keep].T
            W[key] = identity.copy()
            W[key][:, train] -= predict - predict.mean(axis=1, keepdims=True) + 1 / len(train)
        out.append(W)
    return out


params = {"data": "results/eq_resid", "points": list(POINTS), "folds": N_FOLDS, "seed": SEED,
          "shuffle_seed": SHUFFLE_SEED, "r2": "held-out, all 2048 dimensions together"}
df = load_if_exists(FOLDER, params)
if df is None:
    data = np.load("results/eq_resid/data.npz")
    sample = data["sample"]
    designs = design_matrices(data["a"].astype(int), data["b"].astype(int))
    folds = residual_matrices(designs, sample.shape[1])
    rows = []
    for point in POINTS:
        Y = sample[point].astype(np.float64)
        K = Y @ Y.T
        squares = [{key: ((W @ K) * W).sum() for key, W in fold.items()} for fold in folds]
        for operands, added in designs:
            r2 = np.mean([1 - q[(operands, added)] / q["total"] for q in squares])
            rows.append({"after layer": point - 1, "operand model": operands, "added": added, "r2": r2})
    df = pd.DataFrame(rows)
    save(FOLDER, params, df)

table = df.pivot_table(index=["operand model", "added"], columns="after layer", values="r2", sort=False)
print("Held-out R^2 of the operands alone, by layer")
print(table.xs("none", level="added").round(3).to_string(), "\n")
gain = table - table.xs("none", level="added").reindex(table.index, level="operand model")
print("Gain from each added term")
print(gain.drop("none", level="added").round(3).to_string())
