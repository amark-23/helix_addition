"""Score and label every subtraction feature at "=" (helixsub.labels.score_features),
and compare the labels with the addition labels of the same features.

Output: results/sub/feature_scores/data.csv (one row per feature) and
results/sub/label_overlap/data.csv (subtraction family x addition family).
"""
import numpy as np
import pandas as pd

from helixadd.results import load_if_exists, save
from helixadd.scoring import RANGE_LENGTHS
from helixsub.labels import FAMILY, FLEXIBLE, INTERACTION, NESTED, ROLE, SETTINGS, score_features

FOLDER = "results/sub/feature_scores"
s = SETTINGS
params = {"source": "results/sub/eq_activations", "min_prompts": s["min_prompts"],
          "family": FAMILY, "role": ROLE, "range_lengths": list(RANGE_LENGTHS),
          "nested": NESTED, "delta": s["delta"], "interaction": INTERACTION, "delta_int": s["delta_int"],
          "flexible": FLEXIBLE, "delta_flex": s["delta_flex"], "mostly_active": s["mostly_active"],
          "r2_min": s["r2_min"], "margin_min": s["margin_min"], "bases": ["value", "shape"],
          "additive_fit": "least squares"}

df = load_if_exists(FOLDER, params)
if df is None:
    df = score_features(np.load("results/sub/eq_activations/data.npz"))
    save(FOLDER, params, df)

print(f"{len(df)} features\n")
print(pd.crosstab(df["role"], df["family"], margins=True).to_string(), "\n")
labeled = df[~df["family"].isin(["unclear", "mixed"])]
print(pd.crosstab(labeled["best_var"], labeled["layer"]).to_string(), "\n")

# the same (layer, feature) in addition: its final addition family, or "absent" if not scored there
add = pd.read_csv("results/feature_labels/data.csv")[["layer", "feature", "family"]]
m = df[["layer", "feature", "family"]].merge(add, on=["layer", "feature"], how="left", suffixes=(" sub", " add"))
m["family add"] = m["family add"].fillna("absent")
overlap = pd.crosstab(m["family sub"], m["family add"], margins=True)
save("results/sub/label_overlap", {"sub": FOLDER, "add": "results/feature_labels"}, overlap.reset_index())
print(overlap.to_string())
