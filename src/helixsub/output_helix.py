"""Is the answer a - b a helix at "="? Same tests as helixadd.output_helix, for subtraction.

1. Collection: the residual stream on "=" at the 17 points, as the mean for every difference
   d = a - b (0..99, all 5,046 prompts) and as the vectors of 2,000 random prompts.
2. Held-out R^2 of the operands' helices, plus circles in d, plus circles in a shuffled d,
   plus lookups of d; and the periodogram of the per-difference means.
3. Which pathway writes which circles: the units group and the tens group (tens cluster with
   the dense cluster's non-dense part) switched off at "=", against 10 layer-matched random
   groups each, and the helix model refitted after layers 11-15.
"""
import numpy as np

from helixadd.output_helix import (N_FOLDS, PERIODS, SUPPRESS_POINTS, TEST_PERIODS, circles, heldout_r2,
                                   helix_features, pinv)
from helixsub.prompts import PREFIX, all_pairs, make_prompt

EQ = 43
N_PROMPTS = 2000
N_DIFF = 100
FOLDER = "results/sub/eq_resid"
SUPPRESS_FOLDER = "results/sub/output_helix_suppressed"
N_SUPPRESS_RANDOM = 10
MIN_COUNT = 10                     # differences with fewer prompts are left out of the periodogram (d <= 90)


def collect(model, folder=FOLDER, batch=100, seed=0):
    """Returns {"diff_mean": (17, 100, d), "diff_count": (100,), "sample": (17, N_PROMPTS, d) float16, "a", "b"}."""
    import importlib.metadata as md

    import torch

    from helixadd.model import MODEL_NAME, tokenize
    from helixadd.results import load_arrays_if_exists, save_arrays

    params = {"model": MODEL_NAME, "dtype": "float16", "prefix": PREFIX, "position": EQ,
              "points": "blocks.0.hook_resid_pre, then blocks.L.hook_resid_post for L = 0..15",
              "diff_mean": "mean over all_pairs() with each a - b", "sample": f"{N_PROMPTS} of all_pairs(), seed {seed}",
              "transformer_lens": md.version("transformer-lens"), "circuit_tracer": md.version("circuit-tracer"),
              "torch": md.version("torch")}
    data = load_arrays_if_exists(folder, params)
    if data is not None:
        return data

    names = ["blocks.0.hook_resid_pre"] + [f"blocks.{L}.hook_resid_post" for L in range(model.cfg.n_layers)]
    pairs = all_pairs()
    rng = np.random.default_rng(seed)
    in_sample = np.zeros(len(pairs), dtype=bool)
    in_sample[rng.choice(len(pairs), N_PROMPTS, replace=False)] = True

    total = torch.zeros(len(names), N_DIFF, model.cfg.d_model, dtype=torch.float64)
    count = np.zeros(N_DIFF, dtype=np.int64)
    sample = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        tokens = tokenize(model, [make_prompt(a, b) for a, b in chunk])
        assert all(model.tokenizer.decode(t) == "=" for t in tokens[:, EQ])
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
        x = torch.stack([cache[n][:, EQ, :] for n in names]).float().cpu()
        del cache
        d = torch.tensor([a - b for a, b in chunk])
        total.index_add_(1, d, x.double())
        np.add.at(count, d.numpy(), 1)
        sample.append(x[:, in_sample[i:i + batch]].half())
    chosen = np.array(pairs)[in_sample]
    data = {"diff_mean": (total / torch.tensor(count)[None, :, None]).float().numpy(), "diff_count": count,
            "sample": torch.cat(sample, dim=1).numpy(), "a": chosen[:, 0], "b": chosen[:, 1]}
    save_arrays(folder, params, **data)
    return data


def periodogram(diff_mean, diff_count, periods=TEST_PERIODS, min_count=MIN_COUNT):
    """Share of the variance of the per-difference means explained by one cos/sin pair. (17, len(periods))."""
    keep = diff_count >= min_count
    d = np.arange(len(diff_count))[keep]
    out = np.zeros((len(diff_mean), len(periods)))
    for i, X in enumerate(diff_mean):
        Y = X[keep] - X[keep].mean(axis=0)
        total = (Y ** 2).sum()
        if total == 0:
            continue
        for j, T in enumerate(periods):
            B = circles(d, [T])
            B = B - B.mean(axis=0)
            C = np.linalg.lstsq(B, Y, rcond=None)[0]
            out[i, j] = ((B @ C) ** 2).sum() / total
    return out


def models(a, b, seed=0):
    """As helixadd.output_helix.models, with the difference in place of the sum."""
    d = a - b
    one_hot = lambda g: np.eye(g.max() + 1)[g][:, 1:]
    base = np.concatenate([helix_features(a), helix_features(b)], axis=1)
    shuffled = np.random.default_rng(seed).permutation(d)
    return {
        "a, b helices": base,
        "+ diff circles": np.concatenate([base, circles(d)], axis=1),       # the line of d is already a - b
        "+ shuffled diff circles": np.concatenate([base, circles(shuffled)], axis=1),
        "+ diff digits, one-hot": np.concatenate([base, one_hot(d % 10), one_hot(d // 10)], axis=1),
        "+ diff, one-hot": np.concatenate([base, one_hot(d)], axis=1),
        "diff helix alone": helix_features(d),
    }


def analyse(data, seed=0):
    """Held-out R^2 of every model at every point (DataFrame) and the periodogram."""
    import pandas as pd

    a, b = data["a"], data["b"]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(a)), N_FOLDS)
    fits = models(a, b, seed)
    rows = []
    for i in range(1, len(data["sample"])):
        Y = data["sample"][i].astype(np.float32)
        row = {"point": i, "name": f"after L{i - 1}"}
        row.update({name: heldout_r2(X, Y, folds) for name, X in fits.items()})
        rows.append(row)
    return pd.DataFrame(rows), periodogram(data["diff_mean"], data["diff_count"])


def design(a, b, periods=PERIODS):
    """helix(a), helix(b), circles in d; columns centered. Also the columns of each circle of d."""
    B = np.concatenate([helix_features(a, periods), helix_features(b, periods), circles(a - b, periods)], axis=1)
    first = 2 * (1 + 2 * len(periods))
    columns = {T: [first + 2 * j, first + 2 * j + 1] for j, T in enumerate(periods)}
    return B - B.mean(axis=0), columns


def suppress_plan(n_random=N_SUPPRESS_RANDOM):
    """{name: group}: clean, units, tens (tens cluster + dense cluster's non-dense part), and random groups."""
    import pandas as pd

    from helixadd.groups import random_near
    from helixsub.q1 import LABELS, groups

    labels = pd.read_csv(LABELS)
    g = groups()
    tens = pd.concat([g["tens"], g["dense cluster rest"]], ignore_index=True)
    runs = {"clean": g["units"].iloc[:0], "units": g["units"], "tens": tens}
    for i, name in enumerate(["units", "tens"]):
        for k in range(n_random):
            runs[f"random | {name} | {k:03d}"] = random_near(labels, runs[name], seed=130_000 + 1000 * i + k)
    return runs


def collect_suppressed(model, folder=SUPPRESS_FOLDER, data_folder=FOLDER, batch=100, n_random=N_SUPPRESS_RANDOM):
    """For every run: the helix-model coefficients of the vectors at "=" (one fit per point).
    Saved as coef (runs, points, columns, d)."""
    import torch

    from helixadd import intervene
    from helixadd.model import tokenize
    from helixadd.results import load_arrays_if_exists, save_arrays

    data = np.load(f"{data_folder}/data.npz")
    a, b = data["a"], data["b"]
    runs = suppress_plan(n_random)
    params = {"prompts": f"the {len(a)} sampled prompts of {data_folder}", "points": SUPPRESS_POINTS,
              "periods": PERIODS, "runs": list(runs), "groups": "helixsub.q1.groups(); tens = tens + dense cluster rest",
              "random": "random_near, layer-matched, seeds 130_000+", "position": EQ}
    out = load_arrays_if_exists(folder, params)
    if out is not None:
        return out

    B, _ = design(a, b)
    pinv_B = torch.tensor(pinv(B), dtype=torch.float32)
    names = {f"blocks.{p - 1}.hook_resid_post": p for p in SUPPRESS_POINTS}
    coef = np.zeros((len(runs), len(SUPPRESS_POINTS), B.shape[1], model.cfg.d_model), dtype=np.float32)
    for r, (name, group) in enumerate(runs.items()):
        g = intervene.by_layer(group["layer"], group["feature"])
        X = {p: [] for p in SUPPRESS_POINTS}
        for i in range(0, len(a), batch):
            store, kept = {}, {}

            def keep(x, hook):
                kept[names[hook.name]] = x[:, EQ, :].float().cpu()
                return x

            hooks = intervene.make_hooks(model, g, store) + [(n, keep) for n in names]
            tokens = tokenize(model, [make_prompt(int(x), int(y)) for x, y in zip(a[i:i + batch], b[i:i + batch])])
            with torch.no_grad(), model.hooks(fwd_hooks=hooks):
                model(tokens)
            for p in SUPPRESS_POINTS:
                X[p].append(kept[p])
        for j, p in enumerate(SUPPRESS_POINTS):
            Xp = torch.cat(X[p])
            coef[r, j] = (pinv_B @ (Xp - Xp.mean(dim=0))).numpy()
        print(r + 1, "of", len(runs), name)
    out = {"coef": coef, "a": a, "b": b}
    save_arrays(folder, params, **out)
    return out


def circle_strength(coef, a, b, periods=PERIODS):
    """Variance of each circle of d in each run / its variance in the clean run. (runs, points, periods)."""
    B, columns = design(a, b, periods)
    out = np.zeros(coef.shape[:2] + (len(periods),))
    for k, T in enumerate(periods):
        G = B[:, columns[T]].T @ B[:, columns[T]]
        C = coef[:, :, columns[T]].astype(np.float64)
        var = np.einsum("ce,rjcd,rjed->rj", G, C, C)
        out[:, :, k] = var / var[0]
    return out
