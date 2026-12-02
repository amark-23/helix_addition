"""Do the mod 100 features write the answer token? (notebook 15)

For each feature: its activation profile over the exact sum a + b (mean activation at
"=" for each sum 0-198, from eq_activations), and its direct effect on the logits of
the number tokens 0-198 (from mod100_logits). If a feature writes the answer, its
logit effect should peak at the sums where it fires.

Per feature: correlation between the two profiles, and whether its top token is one
of the sums it fires on most (the value v it encodes, as v or v + 100).
Baselines: unclear layer-15 features, and mod 100 logits matched to a shuffled
feature's profile.

Output: printed table, results/mod100_logits/summary.csv.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
acts = np.load("results/eq_activations/data.npz")
logits = np.load("results/mod100_logits/data.npz")
S = np.arange(199)


def profile(feature, layer=15):
    """Mean activation at "=" for each exact sum 0-198 (0 where it does not fire)."""
    m = (acts["layer"] == layer) & (acts["feature"] == feature)
    s = acts["a"][acts["prompt"][m]] + acts["b"][acts["prompt"][m]]
    total = np.bincount(s, weights=acts["value"][m], minlength=199)
    count = np.bincount(acts["a"] + acts["b"], minlength=199)[:199]     # prompts per sum (all prompts)
    return total / np.maximum(count, 1)


def measures(P, L):
    """P: (k, 199) activation profiles, L: (k, 1000) logit effects."""
    rows = []
    for p, l in zip(P, L):
        l = l[:199] - l[:199].mean()
        v = int(np.argmax(np.bincount(S % 100, weights=p, minlength=100)))    # the value mod 100 it fires on most
        top = int(np.argmax(l))
        rows.append({"corr": np.corrcoef(p, l)[0, 1], "value": v, "top token": top, "hit": top % 100 == v})
    return pd.DataFrame(rows)


groups = {}
for name in ["mod100", "random"]:
    feats = logits[f"{name}_features"]
    P = np.stack([profile(f) for f in feats])
    groups[name] = (P, logits[f"{name}_logits"])

rows = []
for name, (P, L) in groups.items():
    rows.append({"group": name, **measures(P, L)[["corr", "hit"]].mean().to_dict(), "n": len(P)})
P, L = groups["mod100"]
shuffled = measures(P[rng.permutation(len(P))], L)
rows.append({"group": "mod100, shuffled profiles", **shuffled[["corr", "hit"]].mean().to_dict(), "n": len(P)})
df = pd.DataFrame(rows).rename(columns={"corr": "mean correlation", "hit": "top token = its value"})
df.to_csv("results/mod100_logits/summary.csv", index=False)
print(df.round(3).to_string(index=False))
