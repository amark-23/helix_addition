"""Label-free grouping of features at "=": power spectra of the operand plots, then clustering.

run_settings() compares representations and methods on the labeled features, where the answer
is known. run_all() clusters every scored feature with the spectrum.
"""
import numpy as np
import pandas as pd

N_COMPONENTS = 30
SEED = 0

# Coarse target: the digit each family changes (magnitude and comparison both change the tens).
COARSE = {"last digit": "units", "magnitude": "tens", "comparison": "tens", "mod 100": "mod 100"}


def labeled_features(labels):
    """Features in one of the four families, with their targets: family, role / family, coarse."""
    f = labels[labels["family"].isin(COARSE)].reset_index(drop=True)
    f["role / family"] = f["role"] + " / " + f["family"]
    f["coarse"] = np.where(f["role"] == "mostly active", "mostly active", f["family"].map(COARSE))
    return f


def operand_grids(acts, features):
    """(n, 100, 100): each feature's activation at "=" for every a (row) and b (column), 0 where off.

    acts: eq_activations (layer, feature, prompt, value per firing; a, b per prompt).
    features: DataFrame with layer and feature columns.
    """
    row_of = pd.Series(np.arange(len(features)), index=pd.MultiIndex.from_frame(features[["layer", "feature"]]))
    row = row_of.reindex(pd.MultiIndex.from_arrays([acts["layer"], acts["feature"]])).to_numpy()
    keep = ~np.isnan(row)
    p = acts["prompt"][keep]
    G = np.zeros((len(features), 100, 100))
    G[row[keep].astype(int), acts["a"][p], acts["b"][p]] = acts["value"][keep]
    return G


def power_spectra(G):
    """(n, 100 * 51): the 2D power spectrum of each operand plot, as shares of its total power.

    The phase is dropped, so a pattern and a shifted copy of it get the same spectrum.
    rfft2 keeps half of the frequencies: the other half mirrors them for a real image.
    """
    g = G - G.mean(axis=(1, 2), keepdims=True)  # otherwise the (0, 0) term dominates
    P = np.abs(np.fft.rfft2(g)) ** 2  # power of each wave = |2D Fourier coefficient|^2
    P = P.reshape(len(G), -1)
    P = P / P.sum(axis=1, keepdims=True)  # shares, so only the shape counts
    return np.sqrt(P)  # the square root reduces the weight of the strongest waves


def raw_vectors(G):
    """(n, 10000): the operand plots themselves, mean removed (baseline representation)."""
    return (G - G.mean(axis=(1, 2), keepdims=True)).reshape(len(G), -1)


def embed(X, n_components=N_COMPONENTS, seed=SEED):
    """Rows scaled to length 1, then the top principal components."""
    from sklearn.decomposition import PCA

    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return PCA(n_components, random_state=seed).fit_transform(X)


def cluster(Z, method, k, seed=SEED):
    """Cluster ids for each row of Z. method: ward, kmeans or hdbscan (hdbscan picks its own k; -1 = noise)."""
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans

    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    if method == "hdbscan":
        return HDBSCAN(min_cluster_size=10, copy=True).fit_predict(Z)
    raise ValueError(method)


def compare(target, ids):
    """Adjusted Rand index between a target labeling and cluster ids (0 = chance, 1 = identical)."""
    from sklearn.metrics import adjusted_rand_score

    return adjusted_rand_score(target, ids)


def confusion(target, ids):
    """Counts of each label (rows) in each cluster (columns)."""
    return pd.crosstab(pd.Series(target, name="label"), pd.Series(ids, name="cluster"))


def stability(Z, method, k, n=10, seed=SEED):
    """Mean ARI between the clustering of all features and clusterings of random 80% subsets
    (compared on the features both contain)."""
    rng = np.random.default_rng(seed)
    full = cluster(Z, method, k, seed)
    out = []
    for i in range(n):
        keep = np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False))
        out.append(compare(full[keep], cluster(Z[keep], method, k, seed + i + 1)))
    return float(np.mean(out))


REPRESENTATIONS = {"raw": raw_vectors, "spectrum": power_spectra}
METHODS = ["ward", "kmeans", "hdbscan"]
KS = [4, 6, 8, 12, 16]
TARGETS = ["coarse", "family", "role / family"]


def run_settings(folder="results/clusters_labeled"):
    """Every representation x method x k on the labeled features: ARI per target, stability."""
    from helixadd.results import load_if_exists, save

    params = {"labels": "results/feature_labels", "activations": "results/eq_activations",
              "representations": list(REPRESENTATIONS), "methods": METHODS, "ks": KS, "targets": TARGETS,
              "n_components": N_COMPONENTS, "seed": SEED, "coarse": COARSE,
              "stability": "mean ARI vs clusterings of 10 random 80% subsets"}
    df = load_if_exists(folder, params)
    if df is not None:
        return df

    feats = labeled_features(pd.read_csv("results/feature_labels/data.csv"))
    G = operand_grids(np.load("results/eq_activations/data.npz"), feats)
    rows = []
    for rep, fn in REPRESENTATIONS.items():
        Z = embed(fn(G))
        for method in METHODS:
            for k in (KS if method != "hdbscan" else [None]):
                ids = cluster(Z, method, k)
                row = {"representation": rep, "method": method, "k": k, "n clusters": len(set(ids) - {-1}),
                       "largest cluster": np.bincount(ids[ids >= 0]).max() / len(ids),
                       "noise": float(np.mean(ids == -1)), "stability": stability(Z, method, k)}
                row.update({f"ARI {t}": compare(feats[t], ids) for t in TARGETS})
                rows.append(row)
                print(rep, method, k, "done")
    df = pd.DataFrame(rows)
    save(folder, params, df)
    return df


# ---- all scored features, unclear ones included ----

ALL_SETTINGS = [("kmeans", k) for k in [4, 6, 8, 12, 16]] + [("hdbscan", None)]


def category(labels):
    """units, tens, mod 100, mixed, mostly active or unclear, for every scored feature."""
    return np.select(
        [labels["role"] == "mostly active", labels["role"] == "unclear", labels["family"] == "mixed"],
        ["mostly active", "unclear", "mixed"],
        labels["family"].map(COARSE).fillna("unclear"))


def run_all(folder="results/clusters_all"):
    """Spectrum + clustering of all 5,043 scored features. One row per feature: its category,
    how often and how strongly it fires, and its cluster under each setting."""
    from helixadd.results import load_if_exists, save

    params = {"labels": "results/feature_labels", "activations": "results/eq_activations",
              "representation": "spectrum", "settings": [f"{m} {k or ''}".strip() for m, k in ALL_SETTINGS],
              "n_components": N_COMPONENTS, "seed": SEED}
    df = load_if_exists(folder, params)
    if df is not None:
        return df

    labels = pd.read_csv("results/feature_labels/data.csv")
    df = labels[["layer", "feature", "n_prompts"]].copy()
    df["category"] = category(labels)
    G = operand_grids(np.load("results/eq_activations/data.npz"), labels)
    df["total activation"] = G.sum(axis=(1, 2))
    Z = embed(power_spectra(G))
    for method, k in ALL_SETTINGS:
        df[f"{method} {k or ''}".strip()] = cluster(Z, method, k)
        print(method, k, "done")
    save(folder, params, df)
    return df


def unclear_share(df, setting):
    """Per cluster: features of each category, and the share of all unclear activation that lands there."""
    t = pd.crosstab(df[setting], df["category"])
    u = df[df["category"] == "unclear"]
    t["unclear activation share"] = u.groupby(setting)["total activation"].sum() / u["total activation"].sum()
    return t.fillna(0)
