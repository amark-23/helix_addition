"""max(a, b): label every feature at "=" (helixcmp.labels) and group all scored features by the
power spectrum of their operand plots (helixadd.clusters, full grid), k-means k = 8.

Output: results/cmp/feature_scores/, results/cmp/clusters_labeled/, results/cmp/clusters_all/
"""
import numpy as np
import pandas as pd

from helixadd.clusters import N_COMPONENTS, SEED, cluster, compare, embed, operand_grids, power_spectra, stability
from helixadd.labels import SETTINGS
from helixadd.results import load_if_exists, save
from helixcmp.labels import FAMILY, FLEXIBLE, INTERACTION, NESTED, ROLE, score_features

ACTS = "results/cmp/eq_activations/data.npz"
COARSE = {"last digit": "units", "magnitude": "tens", "order": "order", "exact max": "max"}
SETTING = "kmeans 8"
s = SETTINGS

params = {"source": "results/cmp/eq_activations", "family": FAMILY, "role": ROLE, "nested": NESTED,
          "interaction": INTERACTION, "flexible": FLEXIBLE, **{k: s[k] for k in s}}
labels = load_if_exists("results/cmp/feature_scores", params)
acts = np.load(ACTS)
if labels is None:
    labels = score_features(acts)
    save("results/cmp/feature_scores", params, labels)
print(len(labels), labels["family"].value_counts().to_dict())

f = labels[labels["family"].isin(COARSE) & ~labels["mostly_active"]].reset_index(drop=True)
Z = embed(power_spectra(operand_grids(acts, f)))
check = pd.DataFrame([{"k": k, "ARI coarse": compare(f["family"].map(COARSE), cluster(Z, "kmeans", k)),
                       "stability": stability(Z, "kmeans", k)} for k in [4, 6, 8, 12]])
save("results/cmp/clusters_labeled", {"labels": "results/cmp/feature_scores", "coarse": COARSE, "method": "kmeans",
                                      "representation": "spectrum", "n_components": N_COMPONENTS, "seed": SEED}, check)
print(check.round(3).to_string(index=False))

df = labels[["layer", "feature", "n_prompts", "best_var", "family"]].copy()
df["category"] = np.select([labels["mostly_active"], labels["role"] == "unclear", labels["family"] == "mixed"],
                           ["mostly active", "unclear", "mixed"], labels["family"].map(COARSE).fillna("unclear"))
G = operand_grids(acts, labels)
df["total activation"] = G.sum(axis=(1, 2))
df[SETTING] = cluster(embed(power_spectra(G)), "kmeans", 8)
save("results/cmp/clusters_all", {"labels": "results/cmp/feature_scores", "representation": "spectrum, full grid",
                                  "settings": [SETTING], "n_components": N_COMPONENTS, "seed": SEED}, df)
t = pd.crosstab(df[SETTING], df["category"])
t["n"] = t.sum(axis=1)
t["activation share"] = df.groupby(SETTING)["total activation"].sum() / df["total activation"].sum()
print(t.round(3).to_string())
