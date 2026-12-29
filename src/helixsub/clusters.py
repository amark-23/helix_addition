"""Label-free grouping of subtraction features: operand-plot power spectra, then k-means.

Same method as helixadd.clusters. One change: the prompts only cover a >= b,
so each plot's mean is removed inside that triangle and the other half stays 0.
Removing the mean of the whole square would put a step at the diagonal into
every plot, and its frequencies into every spectrum.
"""
import numpy as np
import pandas as pd

from helixadd.clusters import cluster, compare, embed, operand_grids, stability

TRIANGLE = np.tril(np.ones((100, 100), dtype=bool))   # a >= b (row a, column b)

# Coarse target: what each family does to the answer.
COARSE = {"last digit": "units", "magnitude": "tens", "exact diff": "diff"}
SETTINGS = [("kmeans", k) for k in [4, 6, 8, 12, 16]]
FOLDER = "results/sub/clusters_all"


def power_spectra(G, center="triangle"):
    """(n, 100 * 51): 2D power spectrum of each operand plot, as shares of its total power.
    center: "triangle" (mean of the a >= b half removed there) or "square" (as in addition)."""
    g = G.copy()
    if center == "triangle":
        g[:, TRIANGLE] -= g[:, TRIANGLE].mean(axis=1, keepdims=True)
    else:
        g -= g.mean(axis=(1, 2), keepdims=True)
    P = np.abs(np.fft.rfft2(g)) ** 2
    P = P.reshape(len(G), -1)
    P = P / P.sum(axis=1, keepdims=True)
    return np.sqrt(P)


def category(labels):
    """units, tens, diff, mixed, mostly active or unclear, for every scored feature."""
    return np.select(
        [labels["mostly_active"], labels["role"] == "unclear", labels["family"] == "mixed"],
        ["mostly active", "unclear", "mixed"],
        labels["family"].map(COARSE).fillna("unclear"))


def check_labeled(labels, acts, ks=(4, 6, 8, 12)):
    """On the labeled, not mostly active features: ARI between k-means clusters and the
    coarse category, for both ways of centering. Shows whether the method still recovers the labels."""
    f = labels[labels["family"].isin(COARSE) & ~labels["mostly_active"]].reset_index(drop=True)
    target = f["family"].map(COARSE)
    G = operand_grids(acts, f)
    rows = []
    for center in ["triangle", "square"]:
        Z = embed(power_spectra(G, center))
        for k in ks:
            ids = cluster(Z, "kmeans", k)
            rows.append({"center": center, "k": k, "ARI coarse": compare(target, ids),
                         "stability": stability(Z, "kmeans", k)})
    return pd.DataFrame(rows)


def run_all(folder=FOLDER):
    """Spectrum + k-means of every scored subtraction feature. One row per feature: its category,
    how often and how strongly it fires, and its cluster under each setting."""
    from helixadd.clusters import N_COMPONENTS, SEED
    from helixadd.results import load_if_exists, save

    params = {"labels": "results/sub/feature_scores", "activations": "results/sub/eq_activations",
              "representation": "spectrum, mean removed inside a >= b",
              "settings": [f"{m} {k}" for m, k in SETTINGS], "n_components": N_COMPONENTS, "seed": SEED}
    df = load_if_exists(folder, params)
    if df is not None:
        return df

    labels = pd.read_csv("results/sub/feature_scores/data.csv")
    df = labels[["layer", "feature", "n_prompts", "best_var", "family"]].copy()
    df["category"] = category(labels)
    G = operand_grids(np.load("results/sub/eq_activations/data.npz"), labels)
    df["total activation"] = G.sum(axis=(1, 2))
    Z = embed(power_spectra(G))
    for method, k in SETTINGS:
        df[f"{method} {k}"] = cluster(Z, method, k)
    save(folder, params, df)
    return df


def unclear_share(df, setting):
    """Per cluster: features of each category, and the share of all unclear activation that lands there."""
    t = pd.crosstab(df[setting], df["category"])
    u = df[df["category"] == "unclear"]
    t["unclear activation share"] = u.groupby(setting)["total activation"].sum() / u["total activation"].sum()
    return t.fillna(0)
