"""Q1 for max(a, b): switch off each cluster at "=" and see which digit of the answer changes.

Same design as helixsub.q1. Each k = 8 cluster without its dense features (on for more than
90% of prompts) is switched off; the dense features are tested on their own, at zero and at
their mean. The units, tens and broad groups are also set to their mean. Besides the digit
outcomes, a run records how often the model answers the other operand (min instead of max),
the typical error of this task.

The prompt is 49 tokens long, so "=" (the last token, ")=") is at position 48, not 43 as in
addition: the suppression hooks read helixadd.intervene.EQ, which run_all sets for the run.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd.groups import random_near
from helixadd.q1 import file_name
from helixadd.readout import outcome, parse_answer
from helixcmp.prompts import make_prompt, sample_pairs

FOLDER = Path("results/cmp/q1_runs")
CLUSTERS = "results/cmp/clusters_all/data.csv"
LABELS = "results/cmp/feature_scores/data.csv"
ACTS = "results/cmp/eq_activations/data.npz"
SETTING = "kmeans 8"
EQ = 48
N_PROMPTS, PROMPT_SEED = 1000, 0
DENSE = 0.9
N_RANDOM = {"units": 20, "tens": 20, "broad rest": 10, "order": 10}


def eval_pairs(clean_path="results/cmp/clean_accuracy/data.csv"):
    """The 1,000 sampled pairs, minus those the model answers wrongly in the clean run."""
    clean = pd.read_csv(clean_path)
    wrong = set(zip(clean.loc[~clean["correct"], "a"], clean.loc[~clean["correct"], "b"]))
    return [(a, b) for a, b in sample_pairs(N_PROMPTS, seed=PROMPT_SEED) if (a, b) not in wrong]


def feature_means(group, path=ACTS):
    """Each feature's mean activation at the last token over all prompts (0 where it does not fire)."""
    acts = np.load(path)
    key = pd.MultiIndex.from_arrays([acts["layer"], acts["feature"]])
    total = pd.Series(acts["value"], index=key).groupby(level=[0, 1]).sum()
    return total.reindex(pd.MultiIndex.from_frame(group[["layer", "feature"]])).fillna(0).to_numpy() / len(acts["a"])


def groups(path=CLUSTERS, setting=SETTING):
    """Every cluster without its dense features, named by the category it holds most of; plus the dense features."""
    df = pd.read_csv(path)
    dense = df["n_prompts"] > DENSE * len(np.load(ACTS)["a"])
    named = {"units": "units", "tens": "tens", "mostly active": "broad rest", "order": "order", "max": "answer"}
    cluster_name = {}
    for cat, name in named.items():
        k = df[df["category"] == cat][setting].mode()[0]
        assert k not in cluster_name, f"{cat} shares cluster {k} with {cluster_name[k]}"
        cluster_name[k] = name
    for k in sorted(set(df[setting]) - set(cluster_name)):
        cluster_name[k] = f"other cluster {k}"
    out = {name: df[(df[setting] == k) & ~dense][["layer", "feature"]].reset_index(drop=True)
           for k, name in cluster_name.items()}
    out["dense"] = df[dense][["layer", "feature"]].reset_index(drop=True)
    return out


def plan():
    """Every run as {name: group}. A "value" column sets features to that value instead of 0."""
    labels = pd.read_csv(LABELS)
    g = groups()
    runs = {"clean": g["units"].iloc[:0]}
    for name, group in g.items():
        runs[f"{name}, zero"] = group
    for name in ["units", "tens", "broad rest", "dense"]:
        runs[f"{name}, mean"] = g[name].assign(value=feature_means(g[name]))
    for i, (name, n) in enumerate(N_RANDOM.items()):
        for k in range(n):
            runs[f"random | {name}, zero | {k:03d}"] = random_near(labels, g[name], seed=140_000 + 1000 * i + k)
    return runs


def run_one(model, group, pairs, batch=64):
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
        texts, logits = intervene.suppress_generate(model, [make_prompt(a, b) for a, b in chunk], g, values=values)
        for j, (a, b) in enumerate(chunk):
            pred = parse_answer(texts[j])
            rows.append({"a": a, "b": b, "correct": max(a, b), "raw": texts[j], "pred": pred,
                         "outcome": outcome(pred, max(a, b)),
                         "other operand": a != b and pred == min(a, b),
                         "same tens": a // 10 == b // 10,
                         "logit_correct": float(logits[j, model.tokenizer.convert_tokens_to_ids(str(max(a, b)))])})
    return pd.DataFrame(rows)


def run_all(model, folder=FOLDER):
    """Every planned run not saved yet (resumable)."""
    from helixadd import intervene
    from helixadd.model import tokenize

    assert tokenize(model, [make_prompt(36, 59)]).shape[1] == EQ + 1, "the max prompt is not 49 tokens long"
    intervene.EQ = EQ
    runs = plan()
    pairs = eval_pairs()
    params = {"n_prompts": N_PROMPTS, "prompt_seed": PROMPT_SEED, "n_eval": len(pairs), "n_random": N_RANDOM,
              "position": EQ, "dense": f"fires on > {DENSE:.0%} of prompts", "clusters": CLUSTERS, "setting": SETTING,
              "mean": "mean activation at = over the 9,996 prompts, 0 where off",
              "random pool": "non-dense scored features, layer-matched (random_near)"}
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    pfile = folder / "params.json"
    if pfile.exists() and json.loads(pfile.read_text()) != params:
        raise ValueError(f"{folder} holds runs with different parameters")
    pfile.write_text(json.dumps(params, indent=2))
    pd.DataFrame([(n, len(g)) for n, g in runs.items()], columns=["run", "n_features"]).to_csv(
        folder / "plan.csv", index=False)
    todo = [n for n in runs if not (folder / "runs" / file_name(n)).exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already saved; {len(todo)} to go")
    for k, name in enumerate(todo):
        run_one(model, runs[name], pairs).to_csv(folder / "runs" / file_name(name), index=False)
        print(k + 1, "of", len(todo), name)
