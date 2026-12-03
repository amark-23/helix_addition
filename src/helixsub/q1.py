"""Q1 for subtraction: switch off each cluster at "=" and see which digit of a - b changes.

Groups come from the k-means clusters of results/sub/clusters_all. Features that
fire on more than 90% of prompts (dense) are taken out of every cluster and
tested as one group of their own, switched off and set to their mean.
Every run is saved as its own CSV and skipped if it exists (resumable).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd.q1 import file_name
from helixadd.readout import outcome, parse_answer
from helixsub.prompts import is_borrow, make_prompt, sample_pairs

FOLDER = Path("results/sub/q1_runs")
CLUSTERS = "results/sub/clusters_all/data.csv"
LABELS = "results/sub/feature_scores/data.csv"
ACTS = "results/sub/eq_activations/data.npz"
SETTING = "kmeans 8"
N_PROMPTS, PROMPT_SEED, N_RANDOM = 1000, 0, 20
DENSE = 0.9
# "sparse" has no random baseline: it holds most of the non-dense features of the late layers,
# so a layer-matched random group of its size would be mostly the other clusters
WITH_RANDOM = ["units", "tens", "diff", "dense cluster rest"]


def eval_pairs(clean_path="results/sub/clean_accuracy/data.csv"):
    """sample_pairs(1000, seed=0) (half borrow), minus the pairs the model gets wrong in the clean run."""
    clean = pd.read_csv(clean_path)
    wrong = set(zip(clean.loc[~clean["correct"], "a"], clean.loc[~clean["correct"], "b"]))
    return [(a, b) for a, b in sample_pairs(N_PROMPTS, seed=PROMPT_SEED) if (a, b) not in wrong]


def feature_means(group, path=ACTS):
    """Each feature's mean activation at "=" over all 5,046 prompts (0 where it does not fire)."""
    acts = np.load(path)
    key = pd.MultiIndex.from_arrays([acts["layer"], acts["feature"]])
    total = pd.Series(acts["value"], index=key).groupby(level=[0, 1]).sum()
    return total.reindex(pd.MultiIndex.from_frame(group[["layer", "feature"]])).fillna(0).to_numpy() / len(acts["a"])


def groups(path=CLUSTERS, setting=SETTING):
    """Each cluster's id is the one holding most features of its category; the rest of the clusters are "sparse"."""
    df = pd.read_csv(path)
    dense = df["n_prompts"] > DENSE * len(np.load(ACTS)["a"])
    cluster_of = {c: df[df["category"] == c][setting].mode()[0] for c in ["units", "tens", "diff", "mostly active"]}
    named = set(cluster_of.values())
    assert len(named) == 4, f"two categories share a cluster: {cluster_of}"
    pick = lambda mask: df[mask & ~dense][["layer", "feature"]].reset_index(drop=True)
    return {
        "units": pick(df[setting] == cluster_of["units"]),
        "tens": pick(df[setting] == cluster_of["tens"]),
        "diff": pick(df[setting] == cluster_of["diff"]),
        "dense cluster rest": pick(df[setting] == cluster_of["mostly active"]),
        "sparse": pick(~df[setting].isin(named)),
        "dense": df[dense][["layer", "feature"]].reset_index(drop=True),
    }


def plan(n_random=N_RANDOM):
    """Every run as {name: group}. A "value" column sets features to that value instead of 0."""
    labels = pd.read_csv(LABELS)
    g = groups()
    runs = {"clean": g["units"].iloc[:0]}
    for name, group in g.items():
        runs[f"{name}, zero"] = group
    for name in ["units", "tens", "diff", "dense"]:
        runs[f"{name}, mean"] = g[name].assign(value=feature_means(g[name]))
    for i, name in enumerate(WITH_RANDOM):
        for k in range(n_random):
            runs[f"random | {name}, zero | {k:03d}"] = random_near(labels, g[name], seed=100_000 + 1000 * i + k)
    return runs


def random_near(labels, group, seed):
    """Like helixadd.groups.random_group (layer-matched, non-dense, never from the group), except that
    when a layer has too few candidates, the missing features come from the nearest layer with spare ones."""
    rng = np.random.default_rng(seed)
    pool = labels[labels["role"] != "mostly active"][["layer", "feature"]]
    pool = pool[(pool.merge(group, how="left", indicator=True)["_merge"] == "left_only").to_numpy()]
    need = group["layer"].value_counts().to_dict()
    have = pool["layer"].value_counts().to_dict()
    own = {layer: min(n, have.get(layer, 0)) for layer, n in need.items()}    # what each layer can give itself
    spare = {layer: n - own.get(layer, 0) for layer, n in have.items()}        # left over in each layer
    take = dict(own)
    for layer in sorted(need):
        short = need[layer] - own[layer]
        for other in sorted(spare, key=lambda l: (abs(l - layer), l)):          # nearest layers first
            moved = min(short, spare[other])
            take[other] = take.get(other, 0) + moved
            spare[other] -= moved
            short -= moved
        assert short == 0, f"not enough features near layer {layer}"
    parts = [pool[pool["layer"] == layer].sample(n=n, random_state=rng) for layer, n in sorted(take.items()) if n]
    return pd.concat(parts).reset_index(drop=True)


def run_one(model, group, pairs, watch, batch=64):
    """One run: the group switched off (or set to "value") on every pair. One row per prompt."""
    from helixadd import intervene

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
            answer_id = model.tokenizer.convert_tokens_to_ids(str(a - b))
            row = {"a": a, "b": b, "borrow": is_borrow(a, b), "correct": a - b, "raw": texts[j], "pred": pred,
                   "outcome": outcome(pred, a - b), "logit_correct": float(logits[j, answer_id])}
            for name in watch:
                row[f"S {name}"] = float(sums[name][j])
            rows.append(row)
    return pd.DataFrame(rows)


def run_all(model, folder=FOLDER, n_random=N_RANDOM):
    """Every planned run not saved yet. Safe to call again after an interruption."""
    from helixadd import intervene

    runs = plan(n_random)
    pairs = eval_pairs()
    params = {"n_prompts": N_PROMPTS, "prompt_seed": PROMPT_SEED, "n_eval": len(pairs), "n_random": n_random,
              "with_random": WITH_RANDOM, "position": intervene.EQ, "dense": f"fires on > {DENSE:.0%} of prompts",
              "mean": "mean activation at = over the 5,046 prompts, 0 where off",
              "clusters": CLUSTERS, "setting": SETTING, "random pool": "non-dense scored features, layer-matched"}
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    pfile = folder / "params.json"
    if pfile.exists() and json.loads(pfile.read_text()) != params:
        raise ValueError(f"{folder} holds runs with different parameters")
    pfile.write_text(json.dumps(params, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(
        folder / "plan.csv", index=False)

    g = groups()
    watch = {name: intervene.by_layer(g[name]["layer"], g[name]["feature"]) for name in ["units", "tens"]}
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs, watch).to_csv(folder / "runs" / file_name(name), index=False)
        if k % 10 == 0:
            print(k, "of", len(todo), name)
