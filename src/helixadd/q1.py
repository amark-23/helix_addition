"""Q1 runs for addition: switch off a group of features at "=" and record the answers.

run_all             the labeled supernodes and their variants, 100 random groups for six of them
run_tens            comparison, mixed family, and the three tens supernodes together
run_clusters        the pathways with their unclear neighbours from the clustering
run_other_unclear   the unclear features of the other clusters
run_whole_clusters  each of the eight clusters
run_split           the dense cluster split into its dense features and the rest, at zero and at the mean
final_groups        the units and tens groups used by the circle swaps and the answer helix

Every run is saved as its own CSV and skipped if it exists, so an interrupted session resumes
where it stopped. Columns: a, b, carry, correct, raw, pred, outcome (see readout.outcome),
logit_correct, and the summed activation "S <group>" of each watched supernode.
"""
import json
from pathlib import Path

import pandas as pd

from helixadd.groups import load_labels, random_group, supernode
from helixadd.prompts import is_carry, make_prompt, sample_pairs
from helixadd.readout import outcome, parse_answer

FOLDER = Path("results/q1_runs")
N_PROMPTS, PROMPT_SEED, N_RANDOM = 1000, 0, 100
COMPARED = ["last digit", "magnitude", "last digit without max-min mod 10",
            "magnitude without hand lookups", "relaxed last digit", "relaxed magnitude"]
WATCHED = ["last digit", "magnitude"]


def eval_pairs(clean_path="results/clean_accuracy/data.csv"):
    """sample_pairs(1000, seed=0), minus the pairs the model answers wrongly in the clean run."""
    clean = pd.read_csv(clean_path)
    wrong = set(zip(clean.loc[~clean["correct"], "a"], clean.loc[~clean["correct"], "b"]))
    return [(a, b) for a, b in sample_pairs(N_PROMPTS, seed=PROMPT_SEED) if (a, b) not in wrong]


def real_groups(labels, relaxed):
    """The named groups of the plan, each a DataFrame (layer, feature)."""
    ld, mag = supernode(labels, "last digit"), supernode(labels, "magnitude")
    ld_full = ld.merge(labels, on=["layer", "feature"])
    mag_full = mag.merge(labels, on=["layer", "feature"])
    return {
        "clean": ld.iloc[:0],
        "last digit": ld,
        "magnitude": mag,
        "last digit without max-min mod 10": ld_full[ld_full["role"] != "comparison"][["layer", "feature"]],
        "magnitude without hand lookups": mag_full[mag_full["role"] != "lookup table"][["layer", "feature"]],
        "relaxed last digit": supernode(relaxed, "last digit"),
        "relaxed magnitude": supernode(relaxed, "magnitude"),
        "mod 100": supernode(labels, "mod 100"),
        "comparison": supernode(labels, "comparison"),
        "mixed family": supernode(labels, "mixed"),
    }


def plan(labels=None, relaxed=None, n_random=N_RANDOM):
    """Every run as {name: group}. Random groups are named 'random | <group> | <k>'."""
    labels = load_labels() if labels is None else labels
    relaxed = load_labels("results/feature_labels_relaxed/data.csv") if relaxed is None else relaxed
    runs = real_groups(labels, relaxed)
    for i, name in enumerate(COMPARED):
        for k in range(n_random):
            runs[f"random | {name} | {k:03d}"] = random_group(labels, runs[name], seed=1000 * (i + 1) + k)
    return runs


def file_name(name):
    """CSV name of a run."""
    return name.replace(" | ", "__").replace(" ", "_") + ".csv"


def run_one(model, group, pairs, watch, batch=64):
    """One run: the group switched off on every pair. One row per prompt. If the group has a
    "value" column, each feature is set to that value instead of 0."""
    from helixadd import intervene      # needs torch; the plan can be built without it

    g = intervene.by_layer(group["layer"], group["feature"])
    values = None
    if "value" in group:
        values = {}
        for layer, v in zip(group["layer"], group["value"]):
            values.setdefault(int(layer), []).append(float(v))
    rows = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        texts, logits, sums = intervene.suppress_generate(model, [make_prompt(a, b) for a, b in chunk], g,
                                                          watch=watch, values=values)
        for j, (a, b) in enumerate(chunk):
            pred = parse_answer(texts[j])
            answer_id = model.tokenizer.convert_tokens_to_ids(str(a + b))
            row = {"a": a, "b": b, "carry": is_carry(a, b), "correct": a + b, "raw": texts[j], "pred": pred,
                   "outcome": outcome(pred, a + b), "logit_correct": float(logits[j, answer_id])}
            for name in watch:
                row[f"S {name}"] = float(sums[name][j])
            rows.append(row)
    return pd.DataFrame(rows)


def run_all(model, runs=None, pairs=None, folder=FOLDER):
    """Run every planned group not saved yet. Safe to call again after an interruption."""
    from helixadd import intervene

    runs = plan() if runs is None else runs
    pairs = eval_pairs() if pairs is None else pairs
    params = {"n_prompts": N_PROMPTS, "prompt_seed": PROMPT_SEED, "n_eval": len(pairs), "n_random": N_RANDOM,
              "compared": COMPARED, "watched": WATCHED, "position": intervene.EQ, "value": 0.0,
              "labels": "results/feature_labels", "relaxed": "results/feature_labels_relaxed"}
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    pfile = folder / "params.json"
    if pfile.exists() and json.loads(pfile.read_text()) != params:
        raise ValueError(f"{folder} holds runs with different parameters")
    pfile.write_text(json.dumps(params, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(
        folder / "plan.csv", index=False)

    watch = {name: intervene.by_layer(runs[name]["layer"], runs[name]["feature"]) for name in WATCHED}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        if k % 25 == 0:
            print(k, "of", len(todo), name)


# ---- the other tens supernodes ----

TENS_FOLDER = Path("results/q1_tens_runs")
TENS_GROUPS = ["comparison", "mixed family", "tens combined"]


def tens_plan(labels=None, n_random=N_RANDOM):
    """Comparison, mixed family, and magnitude + comparison + mixed family switched off together,
    each with n_random layer-matched random groups of its own size."""
    labels = load_labels() if labels is None else labels
    mag, comp, mixed = (supernode(labels, f) for f in ["magnitude", "comparison", "mixed"])
    runs = {"comparison": comp, "mixed family": mixed,
            "tens combined": pd.concat([mag, comp, mixed]).drop_duplicates().reset_index(drop=True)}
    for i, name in enumerate(TENS_GROUPS):
        for k in range(n_random):
            runs[f"random | {name} | {k:03d}"] = random_group(labels, runs[name], seed=50_000 + 1000 * i + k)
    return runs


def run_tens(model, pairs=None, folder=TENS_FOLDER, n_random=N_RANDOM):
    """Every run of tens_plan() not saved yet (resumable). Watches the last-digit and magnitude supernodes."""
    from helixadd import intervene

    labels = load_labels()
    runs = tens_plan(labels, n_random)
    pairs = eval_pairs() if pairs is None else pairs
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps({
        "groups": TENS_GROUPS, "n_random": n_random, "n_eval": len(pairs), "position": intervene.EQ, "value": 0.0,
        "labels": "results/feature_labels", "note": "follow-up, 2026-11-27, after the main Q1 results"}, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(folder / "plan.csv", index=False)
    watch = {name: intervene.by_layer(g["layer"], g["feature"])
             for name, g in [("last digit", supernode(labels, "last digit")), ("magnitude", supernode(labels, "magnitude"))]}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        if k % 25 == 0:
            print(k, "of", len(todo), name)


# ---- the pathways with their unclear neighbours from the clustering ----

CLUSTER_FOLDER = Path("results/q1_cluster_runs")
CLUSTER_SETTING = "kmeans 8"
CLUSTER_GROUPS = ["units neighbours", "tens neighbours", "units+", "tens+"]


def neighbours(category, path="results/clusters_all/data.csv", setting=CLUSTER_SETTING):
    """Unclear features in the cluster that holds most of a known pathway (units or tens)."""
    df = pd.read_csv(path)
    c = df[df["category"] == category][setting].mode()[0]
    return df[(df[setting] == c) & (df["category"] == "unclear")][["layer", "feature"]].reset_index(drop=True)


def cluster_plan(labels=None, n_random=N_RANDOM):
    """The unclear neighbours alone, and each pathway together with them, each with n_random
    layer-matched random groups of its own size.
    units = last digit; tens = magnitude + comparison + mixed family."""
    labels = load_labels() if labels is None else labels
    units = supernode(labels, "last digit")
    tens = pd.concat([supernode(labels, f) for f in ["magnitude", "comparison", "mixed"]]).drop_duplicates()
    un, tn = neighbours("units"), neighbours("tens")
    runs = {"units neighbours": un, "tens neighbours": tn,
            "units+": pd.concat([units, un]).drop_duplicates().reset_index(drop=True),
            "tens+": pd.concat([tens, tn]).drop_duplicates().reset_index(drop=True)}
    for i, name in enumerate(CLUSTER_GROUPS):
        for k in range(n_random):
            runs[f"random | {name} | {k:03d}"] = random_group(labels, runs[name], seed=60_000 + 1000 * i + k)
    return runs


def run_clusters(model, pairs=None, folder=CLUSTER_FOLDER, n_random=N_RANDOM):
    """Every run of cluster_plan() not saved yet (resumable). Watches the last-digit and magnitude supernodes."""
    from helixadd import intervene

    labels = load_labels()
    runs = cluster_plan(labels, n_random)
    pairs = eval_pairs() if pairs is None else pairs
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps({
        "groups": CLUSTER_GROUPS, "n_random": n_random, "n_eval": len(pairs), "position": intervene.EQ, "value": 0.0,
        "labels": "results/feature_labels", "clusters": "results/clusters_all", "setting": CLUSTER_SETTING,
        "units": "last digit", "tens": "magnitude + comparison + mixed family"}, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(folder / "plan.csv", index=False)
    watch = {name: intervene.by_layer(g["layer"], g["feature"])
             for name, g in [("last digit", supernode(labels, "last digit")), ("magnitude", supernode(labels, "magnitude"))]}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        if k % 25 == 0:
            print(k, "of", len(todo), name)


OTHER_FOLDER = Path("results/q1_other_unclear")


def other_unclear(path="results/clusters_all/data.csv", setting=CLUSTER_SETTING):
    """Unclear features in the clusters that hold none of the units, tens, mostly active or mod 100 features."""
    df = pd.read_csv(path)
    known = {df[df["category"] == c][setting].mode()[0] for c in ["units", "tens", "mostly active", "mod 100"]}
    keep = (df["category"] == "unclear") & ~df[setting].isin(known)
    return df[keep][["layer", "feature"]].reset_index(drop=True)


def run_other_unclear(model, pairs=None, folder=OTHER_FOLDER):
    """The other unclear features switched off together at "=" (no random baseline: too few features are left
    to draw a layer-matched random group of this size)."""
    from helixadd import intervene

    labels = load_labels()
    group = other_unclear()
    pairs = eval_pairs() if pairs is None else pairs
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps({
        "n_features": len(group), "n_eval": len(pairs), "position": intervene.EQ, "value": 0.0,
        "clusters": "results/clusters_all", "setting": CLUSTER_SETTING}, indent=2))
    watch = {name: intervene.by_layer(g["layer"], g["feature"])
             for name, g in [("last digit", supernode(labels, "last digit")), ("magnitude", supernode(labels, "magnitude"))]}
    run_one(model, group, pairs, watch).to_csv(folder / "data.csv", index=False)


WHOLE_FOLDER = Path("results/q1_whole_clusters")
N_WHOLE_RANDOM = 20


def whole_cluster_plan(labels=None, n_random=N_WHOLE_RANDOM, path="results/clusters_all/data.csv",
                       setting=CLUSTER_SETTING):
    """Each cluster as k-means made it, with n_random layer-matched random groups where the pool has
    enough features in every layer (else none)."""
    labels = load_labels() if labels is None else labels
    df = pd.read_csv(path)
    runs = {}
    for c in sorted(df[setting].unique()):
        name = f"cluster {c}"
        runs[name] = df[df[setting] == c][["layer", "feature"]].reset_index(drop=True)
        try:
            for k in range(n_random):
                runs[f"random | {name} | {k:03d}"] = random_group(labels, runs[name], seed=80_000 + 1000 * int(c) + k)
        except AssertionError:
            for k in range(n_random):
                runs.pop(f"random | {name} | {k:03d}", None)
    return runs


def run_whole_clusters(model, pairs=None, folder=WHOLE_FOLDER, n_random=N_WHOLE_RANDOM):
    """Every run of whole_cluster_plan() not saved yet (resumable)."""
    from helixadd import intervene

    labels = load_labels()
    runs = whole_cluster_plan(labels, n_random)
    pairs = eval_pairs() if pairs is None else pairs
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps({
        "n_random": n_random, "n_eval": len(pairs), "position": intervene.EQ, "value": 0.0,
        "clusters": "results/clusters_all", "setting": CLUSTER_SETTING}, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(folder / "plan.csv", index=False)
    watch = {name: intervene.by_layer(g["layer"], g["feature"])
             for name, g in [("last digit", supernode(labels, "last digit")), ("magnitude", supernode(labels, "magnitude"))]}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        if k % 25 == 0:
            print(k, "of", len(todo), name)


# ---- the dense cluster split into dense features and the rest ----

SPLIT_FOLDER = Path("results/q1_cluster5_split")
N_SPLIT_RANDOM = 20
DENSE = 0.9                    # a feature is dense if it fires on more than this share of prompts


def feature_means(group, path="results/eq_activations/data.npz"):
    """Each feature's mean activation at "=" over all collected prompts (0 where it does not fire)."""
    import numpy as np

    acts = np.load(path)
    n = len(acts["a"])
    key = pd.MultiIndex.from_arrays([acts["layer"], acts["feature"]])
    total = pd.Series(acts["value"], index=key).groupby(level=[0, 1]).sum()
    return total.reindex(pd.MultiIndex.from_frame(group[["layer", "feature"]])).fillna(0).to_numpy() / n


def split_plan(labels=None, n_random=N_SPLIT_RANDOM, path="results/clusters_all/data.csv", setting=CLUSTER_SETTING):
    """{run name: group} for run_split. A "value" column holds the target activations; without it
    the group is switched off.
    """
    labels = load_labels() if labels is None else labels
    df = pd.read_csv(path)
    c5 = df[df[setting] == df[df["category"] == "mostly active"][setting].mode()[0]]
    dense = c5[c5["n_prompts"] > DENSE * 9992]
    rest = c5.drop(dense.index)
    parts = {"dense": dense, "rest": rest}
    for c in ["units", "tens"]:
        parts[f"cluster {c}"] = df[df[setting] == df[df["category"] == c][setting].mode()[0]]
    runs = {}
    for name, g in parts.items():
        g = g[["layer", "feature"]].reset_index(drop=True)
        if name in ["dense", "rest"]:
            runs[f"{name}, zero"] = g
        runs[f"{name}, mean"] = g.assign(value=feature_means(g))
    for k in range(n_random):
        runs[f"random | rest, zero | {k:03d}"] = random_group(labels, runs["rest, zero"], seed=90_000 + k)
    return runs


def run_split(model, pairs=None, folder=SPLIT_FOLDER, n_random=N_SPLIT_RANDOM):
    """Every run of split_plan() not saved yet (resumable)."""
    from helixadd import intervene

    labels = load_labels()
    runs = split_plan(labels, n_random)
    pairs = eval_pairs() if pairs is None else pairs
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps({
        "n_random": n_random, "n_eval": len(pairs), "position": intervene.EQ, "dense": f"fires on > {DENSE:.0%} of prompts",
        "mean": "mean activation at = over the 9,992 prompts of eq_activations, 0 where off",
        "clusters": "results/clusters_all", "setting": CLUSTER_SETTING}, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(folder / "plan.csv", index=False)
    watch = {name: intervene.by_layer(g["layer"], g["feature"])
             for name, g in [("last digit", supernode(labels, "last digit")), ("magnitude", supernode(labels, "magnitude"))]}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for name in todo:
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        print(name, "saved")


# ---- final groups: the clusters without their dense features ----

def final_groups(path="results/clusters_all/data.csv", setting=CLUSTER_SETTING):
    """units: the units cluster; tens: the tens cluster and the non-dense part of the dense cluster.
    Features on more than DENSE of the prompts are left out everywhere. Also the two tens parts separately."""
    df = pd.read_csv(path)
    cluster_of = {c: df[df["category"] == c][setting].mode()[0] for c in ["units", "tens", "mostly active"]}
    keep = df["n_prompts"] <= DENSE * 9992
    pick = lambda clusters: df[df[setting].isin(clusters) & keep][["layer", "feature"]].reset_index(drop=True)
    return {"units": pick([cluster_of["units"]]),
            "tens": pick([cluster_of["tens"], cluster_of["mostly active"]]),
            "tens, cluster 3": pick([cluster_of["tens"]]),
            "tens, cluster 5 rest": pick([cluster_of["mostly active"]])}
