"""Do the mod 100 features write the answer token? (notebook 15)

Each feature's value v: the sum mod 100 it fires on most (mean activation at "=" per
exact sum, from eq_activations). Its logit effect: decoder vector x unembedding of the
number tokens 0-999 (from mod100_logits), centered.

Measures per feature:
- class rank: the tokens are split into 100 classes by their last two digits ("ends in
  r"); rank of the class "ends in v" by mean push (1 = pushed most; chance median 50);
- the same for the last digit alone (10 classes);
- correlation between the activation profile over sums 0-198 and the push on tokens 0-198.
Baselines: 200 unclear layer-15 features (with their own v), and mod 100 logits paired
with a shuffled feature's profile.

Output: printed table, results/mod100_logits/summary.csv.
"""
import numpy as np
import pandas as pd

acts = np.load("results/eq_activations/data.npz")
logits = np.load("results/mod100_logits/data.npz")
sums = acts["a"] + acts["b"]                                   # per prompt
count = np.bincount(sums, minlength=199)[:199]                 # prompts per sum
tokens = np.arange(1000)


def profiles(features, layer=15):
    """(k, 199): mean activation at "=" for each exact sum (0 where off)."""
    sel = (acts["layer"] == layer) & np.isin(acts["feature"], features)
    row = pd.Series(np.arange(len(features)), index=features)[acts["feature"][sel]].to_numpy()
    P = np.zeros((len(features), 199))
    np.add.at(P, (row, sums[acts["prompt"][sel]]), acts["value"][sel])
    return P / np.maximum(count, 1)


def class_rank(push, v, n_classes):
    """Rank (1 = first) of class v when tokens are grouped by token mod n_classes."""
    cls = np.stack([push[:, tokens % n_classes == r].mean(axis=1) for r in range(n_classes)], axis=1)
    return (cls > cls[np.arange(len(v)), v][:, None]).sum(axis=1) + 1


def measures(P, L):
    """The per-feature measures described above, for one set of features."""
    v = np.array([np.argmax(np.bincount(np.arange(199) % 100, weights=p, minlength=100)) for p in P])
    push = L - L.mean(axis=1, keepdims=True)
    r100, r10 = class_rank(push, v, 100), class_rank(push, v % 10, 10)
    corr = [np.corrcoef(p, q[:199])[0, 1] for p, q in zip(P, push)]
    return {"'ends in v' ranked 1st (of 100)": np.mean(r100 == 1), "in top 5 (of 100)": np.mean(r100 <= 5),
            "median rank (of 100)": np.median(r100), "last digit ranked 1st (of 10)": np.mean(r10 == 1),
            "mean correlation": np.mean(corr), "n": len(P)}


rng = np.random.default_rng(0)
P, L = profiles(logits["mod100_features"]), logits["mod100_logits"]
R = profiles(logits["random_features"])
df = pd.DataFrame({"mod 100": measures(P, L),
                   "unclear, layer 15": measures(R, logits["random_logits"]),
                   "mod 100, shuffled profiles": measures(P[rng.permutation(len(P))], L)}).T
df.to_csv("results/mod100_logits/summary.csv")
print(df.round(2).to_string())
