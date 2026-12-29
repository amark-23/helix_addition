"""Is the answer a + b a helix at "="? The residual stream on "=": collection and analysis.

collect             the vector at "=" at 17 points (as in helix.py): the mean for every sum 0..198 over all
                    prompts, and the vectors of 2,000 random prompts (needs the GPU)
analyse             held-out R^2 of nested linear models, and which periods the sum is written with
collect_suppressed  the helix model refitted with the units or tens group switched off (needs the GPU)
circle_strength     the strength of each circle of the sum in those runs, relative to the clean run
"""
import numpy as np

EQ = 43
N_PROMPTS = 2000
FOLDER = "results/eq_resid"


def collect(model, folder=FOLDER, batch=100, seed=0):
    """Returns {"sum_mean": (17, 199, d), "sum_count": (199,), "sample": (17, N_PROMPTS, d) float16,
    "a", "b": operands of the sampled prompts}."""
    import importlib.metadata as md

    import torch

    from helixadd.model import MODEL_NAME, tokenize
    from helixadd.prompts import PREFIX, all_pairs, make_prompt
    from helixadd.results import load_arrays_if_exists, save_arrays

    params = {"model": MODEL_NAME, "dtype": "float16", "prefix": PREFIX, "position": EQ,
              "points": "blocks.0.hook_resid_pre, then blocks.L.hook_resid_post for L = 0..15",
              "sum_mean": "mean over all_pairs() with each sum", "sample": f"{N_PROMPTS} of all_pairs(), seed {seed}",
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

    d = model.cfg.d_model
    total = torch.zeros(len(names), 199, d, dtype=torch.float64)
    count = np.zeros(199, dtype=np.int64)
    sample = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        tokens = tokenize(model, [make_prompt(a, b) for a, b in chunk])
        assert all(model.tokenizer.decode(t) == "=" for t in tokens[:, EQ])
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
        x = torch.stack([cache[n][:, EQ, :] for n in names]).float().cpu()     # (17, batch, d)
        del cache
        s = torch.tensor([a + b for a, b in chunk])
        total.index_add_(1, s, x.double())                                     # add each vector to its sum's total
        np.add.at(count, s.numpy(), 1)
        sample.append(x[:, in_sample[i:i + batch]].half())
        if i % 2000 == 0:
            print(i, "of", len(pairs))

    sample_pairs = np.array(pairs)[in_sample]
    data = {"sum_mean": (total / torch.tensor(count)[None, :, None]).float().numpy(), "sum_count": count,
            "sample": torch.cat(sample, dim=1).numpy(), "a": sample_pairs[:, 0], "b": sample_pairs[:, 1]}
    save_arrays(folder, params, **data)
    return data


# ---- analysis (CPU) ----

PERIODS = [2, 5, 10, 50, 100]          # the 5-period set that fits the operands
TEST_PERIODS = [2, 2.5, 10 / 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 25, 100 / 3, 50, 200 / 3, 100, 150, 200]
MIN_COUNT = 10                         # sums with fewer prompts are left out of the periodogram (sums 9..189)
N_FOLDS = 5


def circles(n, periods=PERIODS):
    """(len(n), 2 * len(periods)): cos and sin of 2 pi n / T for each period T."""
    n = np.asarray(n, dtype=float)
    return np.concatenate([np.stack([np.cos(2 * np.pi * n / T), np.sin(2 * np.pi * n / T)], axis=1)
                           for T in periods], axis=1)


def helix_features(n, periods=PERIODS):
    """The operand helix of helix.basis: the number itself, then the circles."""
    return np.concatenate([np.asarray(n, dtype=float)[:, None], circles(n, periods)], axis=1)


def periodogram(sum_mean, sum_count, periods=TEST_PERIODS, min_count=MIN_COUNT):
    """Share of the variance of the per-sum mean vectors explained by one cos/sin pair, per point and period.
    Returns (17, len(periods))."""
    keep = sum_count >= min_count
    s = np.arange(len(sum_count))[keep]
    out = np.zeros((len(sum_mean), len(periods)))
    for i, X in enumerate(sum_mean):
        Y = X[keep] - X[keep].mean(axis=0)
        total = (Y ** 2).sum()
        if total == 0:                  # the embedding of "=" is the same for every prompt
            continue
        for j, T in enumerate(periods):
            B = circles(s, [T])
            B = B - B.mean(axis=0)
            C = np.linalg.lstsq(B, Y, rcond=None)[0]
            out[i, j] = ((B @ C) ** 2).sum() / total
    return out


def heldout_r2(X, Y, folds):
    """Mean over folds of the R^2 of a linear fit Y ~ X on the held-out prompts (all dimensions together)."""
    scores = []
    for test in folds:
        train = np.setdiff1d(np.arange(len(Y)), test)
        mx, my = X[train].mean(axis=0), Y[train].mean(axis=0)
        C = np.linalg.lstsq(X[train] - mx, Y[train] - my, rcond=None)[0]
        resid = ((Y[test] - my - (X[test] - mx) @ C) ** 2).sum()
        total = ((Y[test] - Y[test].mean(axis=0)) ** 2).sum()
        scores.append(1 - resid / total if total > 0 else np.nan)
    return float(np.mean(scores))


def models(a, b, seed=0):
    """The design matrices of the nested models, {name: matrix with one row per prompt}.

    "a, b helices" is the operands alone; the others add circles in the sum, circles in a shuffled
    sum (a control with as many terms), lookups of the sum's digits, or a lookup of the sum itself.
    The vector at "=" depends only on a and b, so the full lookup is the most that any function of
    the sum can add. "sum helix alone" leaves the operands out.
    """
    s = a + b
    one_hot = lambda g: np.eye(g.max() + 1)[g][:, 1:]
    base = np.concatenate([helix_features(a), helix_features(b)], axis=1)
    shuffled = np.random.default_rng(seed).permutation(s)
    return {
        "a, b helices": base,
        "+ sum circles": np.concatenate([base, circles(s)], axis=1),       # the sum's line is already a + b
        "+ shuffled sum circles": np.concatenate([base, circles(shuffled)], axis=1),
        "+ sum digits, one-hot": np.concatenate([base, one_hot(s % 10), one_hot(s // 10)], axis=1),
        "+ sum, one-hot": np.concatenate([base, one_hot(s)], axis=1),
        "sum helix alone": helix_features(s),
    }


def analyse(data, seed=0):
    """Held-out R^2 of every model at every point (DataFrame) and the periodogram of the per-sum means."""
    import pandas as pd

    a, b = data["a"], data["b"]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(a)), N_FOLDS)
    fits = models(a, b, seed)
    rows = []
    for i in range(1, len(data["sample"])):          # point 0 (embedding of "=") never varies
        Y = data["sample"][i].astype(np.float32)
        row = {"point": i, "name": f"after L{i - 1}"}
        row.update({name: heldout_r2(X, Y, folds) for name, X in fits.items()})
        rows.append(row)
    return pd.DataFrame(rows), periodogram(data["sum_mean"], data["sum_count"])


# ---- which pathway writes which circles of the sum helix ----
# The units or the tens group is switched off at "=", and the helix model is refitted to the vectors
# after layers 11-15 on the same 2,000 prompts. A circle written by that group loses strength.

SUPPRESS_FOLDER = "results/output_helix_suppressed"
SUPPRESS_POINTS = [12, 13, 14, 15, 16]          # after L11 .. after L15
N_SUPPRESS_RANDOM = 10


def design(a, b, periods=PERIODS):
    """The helix model of the vector at "=": helix(a), helix(b), circles in the sum. Columns centered.
    Returns the matrix and, for each period T, the columns of the sum's circle with that period."""
    s = a + b
    B = np.concatenate([helix_features(a, periods), helix_features(b, periods), circles(s, periods)], axis=1)
    first = 2 * (1 + 2 * len(periods))          # the sum's circles start after the two operand helices
    columns = {T: [first + 2 * j, first + 2 * j + 1] for j, T in enumerate(periods)}
    return B - B.mean(axis=0), columns


def pinv(B, cutoff=1e-10):
    """Pseudo-inverse that drops directions with singular value below cutoff x the largest.
    The design has exactly-zero columns (sin(pi n) = 0 for period 2), which must not be inverted."""
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    keep = S > cutoff * S.max()
    return (Vt[keep].T / S[keep]) @ U[:, keep].T


def suppress_plan(n_random=N_SUPPRESS_RANDOM):
    """{name: group}: clean, the final units and tens groups, and layer-matched random groups of each."""
    from helixadd.groups import load_labels, random_near
    from helixadd.q1 import final_groups

    labels = load_labels()
    g = final_groups()
    runs = {"clean": g["units"].iloc[:0], "units": g["units"], "tens": g["tens"]}
    for i, name in enumerate(["units", "tens"]):
        for k in range(n_random):
            runs[f"random | {name} | {k:03d}"] = random_near(labels, g[name], seed=110_000 + 1000 * i + k)
    return runs


def collect_suppressed(model, folder=SUPPRESS_FOLDER, data_folder=FOLDER, batch=100, n_random=N_SUPPRESS_RANDOM):
    """For every run: the coefficients of the helix model fitted to the vectors at "=" (one fit per point).
    Saved as coef (runs, points, columns, d). The vectors themselves are not kept (too large)."""
    import torch

    from helixadd import intervene
    from helixadd.model import tokenize
    from helixadd.prompts import make_prompt
    from helixadd.results import load_arrays_if_exists, save_arrays

    data = np.load(f"{data_folder}/data.npz")
    a, b = data["a"], data["b"]
    runs = suppress_plan(n_random)
    params = {"prompts": f"the {len(a)} sampled prompts of {data_folder}", "points": SUPPRESS_POINTS,
              "periods": PERIODS, "runs": list(runs), "groups": "helixadd.q1.final_groups()",
              "random": "random_near, layer-matched, seeds 110_000+", "position": EQ}
    out = load_arrays_if_exists(folder, params)
    if out is not None:
        return out

    B, _ = design(a, b)
    pinv_B = torch.tensor(pinv(B), dtype=torch.float32)            # (columns, prompts)
    names = {f"blocks.{p - 1}.hook_resid_post": p for p in SUPPRESS_POINTS}
    coef = np.zeros((len(runs), len(SUPPRESS_POINTS), B.shape[1], model.cfg.d_model), dtype=np.float32)
    for r, (name, group) in enumerate(runs.items()):
        g = intervene.by_layer(group["layer"], group["feature"])
        X = {p: [] for p in SUPPRESS_POINTS}
        for i in range(0, len(a), batch):
            store, kept = {}, {}

            def keep(x, hook):
                """Store the vector at "=" after this layer."""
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
            coef[r, j] = (pinv_B @ (Xp - Xp.mean(dim=0))).numpy()             # least-squares fit, one per point
        print(r + 1, "of", len(runs), name)
    out = {"coef": coef, "a": a, "b": b}
    save_arrays(folder, params, **out)
    return out


def circle_strength(coef, a, b, periods=PERIODS):
    """Variance of each sum circle in each run, divided by its variance in the clean run (run 0).
    Returns (runs, points, periods): 1 = unchanged, 0 = gone."""
    B, columns = design(a, b, periods)
    out = np.zeros(coef.shape[:2] + (len(periods),))
    for k, T in enumerate(periods):
        # variance of the circle's contribution B_T C_T, summed over prompts and dimensions:
        # ||B_T C_T||^2 = sum over c, e of (B_T^T B_T)[c, e] (C_T C_T^T)[c, e]
        G = B[:, columns[T]].T @ B[:, columns[T]]                                       # (2, 2)
        C = coef[:, :, columns[T]].astype(np.float64)                                    # (runs, points, 2, d)
        var = np.einsum("ce,rjcd,rjed->rj", G, C, C)                                     # (runs, points)
        out[:, :, k] = var / var[0]
    return out
