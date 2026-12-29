"""Q2 for subtraction: which circles of each operand's helix each pathway reads.

Same design as helixadd.q2.run_cluster_swaps: on one operand's token, the part of its
vector along the fast circles (periods 10, 5, 10/3, 2.5, 2) or the slow circles (100, 50)
is replaced by that of another number, at every point from the embedding to after
layer 10. Each swap is compared with 20 swaps of random number directions of the same
size, and the effect is read on the subtraction clusters at "=" (shift towards the
target run a' - b or a - b').

Changes from addition: the subtraction prompt, the answer a - b, partners that keep
a' >= b' (and, for the fast swap, the same borrow), and the number vectors collected on
subtraction prompts.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd.helix import A_POS, B_POS, Q2_PERIODS, circle_directions, fit, point_name
from helixadd.q2 import (DIGIT_WITH_2, POINTS, SLOW, generate, make_swap_hooks, orthonormal,
                         point_directions, random_directions)
from helixadd.readout import outcome, parse_answer
from helixsub.prompts import EXCLUDED, PREFIX, is_borrow, make_prompt

NUMBERS_FOLDER = "results/sub/number_acts"
FOLDER = Path("results/sub/q2_swaps")
POS = {"a": A_POS, "b": B_POS}
N_PARTNERS = 20
N_RANDOM = 20


def number_prompts(seed=0):
    """For a: the prompt a - 0 (a's token comes before b's, so b cannot change it).
    For b: up to N_PARTNERS random a >= b (all of them when fewer exist, e.g. b = 99 has only a = 99)."""
    rng = np.random.default_rng(seed)
    a_pairs = [(a, 0) for a in range(100)]
    b_pairs, b_of = [], []
    for b in range(100):
        choices = [a for a in range(b, 100) if (a, b) not in EXCLUDED]
        chosen = rng.choice(choices, min(N_PARTNERS, len(choices)), replace=False)
        b_pairs += [(int(a), b) for a in chosen]
        b_of += [b] * len(chosen)
    return a_pairs, b_pairs, np.array(b_of)


def collect_numbers(model, folder=NUMBERS_FOLDER, batch=100, seed=0):
    """Residual stream on the number tokens at the 17 points, as helixadd.helix.collect_numbers.
    Returns {"a": (17, 100, d), "b": (17, 100, d)}; for b, the mean over its prompts."""
    import importlib.metadata as md

    import torch

    from helixadd.model import MODEL_NAME, tokenize
    from helixadd.results import load_arrays_if_exists, save_arrays

    params = {"model": MODEL_NAME, "dtype": "float16", "prefix": PREFIX,
              "points": "blocks.0.hook_resid_pre, then blocks.L.hook_resid_post for L = 0..15",
              "a": "a = 0..99 in the prompt a - 0",
              "b": f"mean over up to {N_PARTNERS} random a >= b per b, seed {seed}",
              "positions": [A_POS, B_POS], "transformer_lens": md.version("transformer-lens"),
              "circuit_tracer": md.version("circuit-tracer"), "torch": md.version("torch")}
    data = load_arrays_if_exists(folder, params)
    if data is not None:
        return data

    names = ["blocks.0.hook_resid_pre"] + [f"blocks.{L}.hook_resid_post" for L in range(model.cfg.n_layers)]
    a_pairs, b_pairs, b_of = number_prompts(seed)

    def run(pairs, pos):
        """Vectors on one operand's token, (17, len(pairs), d), as float32 on the CPU."""
        out = []
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            tokens = tokenize(model, [make_prompt(a, b) for a, b in chunk])
            for j, (a, b) in enumerate(chunk):
                assert model.tokenizer.decode(tokens[j, pos]) == str(a if pos == A_POS else b)
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
            out.append(torch.stack([cache[n][:, pos, :] for n in names]).float().cpu())
            del cache
        return torch.cat(out, dim=1).numpy()

    a_acts = run(a_pairs, A_POS)
    b_all = run(b_pairs, B_POS)
    b_acts = np.stack([b_all[:, b_of == b].mean(axis=1) for b in range(100)], axis=1)
    save_arrays(folder, params, a=a_acts, b=b_acts)
    return {"a": a_acts, "b": b_acts}


def swap_pairs(kind, position, pairs, seed=0):
    """(a, b, a2, b2) per prompt, with a2 >= b2. digit: same tens, other units, same borrow.
    slow: same units, other tens. Prompts with no qualifying partner are dropped."""
    rng = np.random.default_rng(seed)
    out = []
    for a, b in pairs:
        x = a if position == "a" else b
        if kind == "digit":
            options = [10 * (x // 10) + u for u in range(10) if u != x % 10]
        else:
            options = [10 * t + x % 10 for t in range(10) if t != x // 10]
        ok = []
        for y in options:
            a2, b2 = (y, b) if position == "a" else (a, y)
            if a2 < b2 or (a2, b2) in EXCLUDED:
                continue
            if kind == "digit" and is_borrow(a2, b2) != is_borrow(a, b):
                continue
            ok.append((a2, b2))
        if ok:
            out.append((a, b) + ok[rng.integers(len(ok))])
    return out


def watch_groups():
    """The subtraction groups read at "=": units, tens, the tens cluster with the dense
    cluster's non-dense part (as the final tens group of addition), and diff."""
    from helixadd.intervene import by_layer
    from helixsub.q1 import groups

    g = groups()
    g["tens + dense cluster rest"] = pd.concat([g["tens"], g["dense cluster rest"]], ignore_index=True)
    keep = ["units", "tens", "dense cluster rest", "tens + dense cluster rest", "diff"]
    return {name: by_layer(g[name]["layer"], g[name]["feature"]) for name in keep}


def reference(model, quads, watch, batch=64):
    """Group activations in the clean (a - b) and target (a' - b') runs, no swap."""
    out = {}
    for which, make in [("clean", lambda q: make_prompt(q[0], q[1])), ("target", lambda q: make_prompt(q[2], q[3]))]:
        parts = {}
        for i in range(0, len(quads), batch):
            _, s = generate(model, [make(q) for q in quads[i:i + batch]], [], watch, max_new_tokens=1)
            for name, v in s.items():
                parts.setdefault(name, []).append(v)
        out[which] = {name: np.concatenate(v) for name, v in parts.items()}
    return out


def run_one(model, quads, position, X, directions, ref, watch, batch=64):
    """One run: the swap on every prompt; one row per prompt with the outcome and, per group,
    shift, change and off-target (helixadd.helix)."""
    from helixadd.helix import change, off_target, shift

    rows, acts = [], {}
    pos = POS[position]
    for i in range(0, len(quads), batch):
        chunk = quads[i:i + batch]
        partner = [q[2] if position == "a" else q[3] for q in chunk]
        sources = [X[p][partner] for p in range(len(POINTS))]
        hooks = make_swap_hooks(model, pos, sources, directions)
        texts, s = generate(model, [make_prompt(a, b) for a, b, _, _ in chunk], hooks, watch)
        for name, v in s.items():
            acts.setdefault(name, []).append(v)
        for j, (a, b, a2, b2) in enumerate(chunk):
            pred = parse_answer(texts[j])
            rows.append({"a": a, "b": b, "a2": a2, "b2": b2, "borrow": is_borrow(a, b), "raw": texts[j],
                         "pred": pred, "outcome": outcome(pred, a - b), "predicted": pred == a2 - b2})
    df = pd.DataFrame(rows)
    for name in watch:
        s_swap = np.concatenate(acts[name])
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"shift {name}"] = shift(s_swap, ref["clean"][name], ref["target"][name])
        df[f"change {name}"] = change(s_swap, ref["clean"][name])
        df[f"off-target {name}"] = off_target(s_swap, ref["clean"][name], ref["target"][name])
    return df


def plan(n_random=N_RANDOM):
    """(name, operand, pair set, periods or None for random, random index)."""
    runs = []
    for p in ["a", "b"]:
        for ps, periods in [("digit", DIGIT_WITH_2), ("slow", SLOW)]:
            runs.append((f"{p} {ps} swap", p, ps, periods, None))
            runs += [(f"{p} {ps} random {k:02d}", p, ps, None, k) for k in range(n_random)]
    return runs


def run_all(model, data, seed=0, folder=FOLDER, n_random=N_RANDOM):
    """Every run of plan() not saved yet (resumable)."""
    from helixsub.q1 import eval_pairs

    folder = Path(folder)
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "reference").mkdir(parents=True, exist_ok=True)
    pairs = eval_pairs()
    (folder / "params.json").write_text(json.dumps({
        "points": POINTS, "periods": Q2_PERIODS, "fast": DIGIT_WITH_2, "slow": SLOW, "seed": seed,
        "n_prompts": len(pairs), "n_random": n_random, "activations": NUMBERS_FOLDER,
        "random": "directions in the number space outside every circle and the line, same size as the swap",
        "groups": "helixsub.q1.groups() on results/sub/clusters_all"}, indent=2))
    watch = watch_groups()
    cache = {}
    for name, pos, ps, periods, k in plan(n_random):
        f = folder / "runs" / f"{name.replace(' ', '_')}.csv"
        if f.exists():
            continue
        if pos not in cache:
            dirs = point_directions(data, pos)
            fits = [fit(np.arange(100), data[pos][i], Q2_PERIODS)[1] for i in POINTS]
            rest = []
            for i, C in zip(POINTS, fits):
                helix = orthonormal(C)
                rest.append(orthonormal(dirs[i]["rest"] - dirs[i]["rest"] @ helix.T @ helix))
            cache[pos] = ([d["X"] for d in dirs], fits, rest)
        X, fits, rest = cache[pos]
        quads = swap_pairs(ps, pos, pairs, seed)
        ref_file = folder / "reference" / f"{pos}_{ps}.npz"
        if ref_file.exists():
            z = np.load(ref_file)
            ref = {w: {n: z[f"{w}|{n}"] for n in watch} for w in ["clean", "target"]}
        else:
            ref = reference(model, quads, watch)
            np.savez_compressed(ref_file, **{f"{w}|{n}": v for w, d in ref.items() for n, v in d.items()})
        if periods is not None:
            directions = [circle_directions(C, periods) for C in fits]
        else:
            size = len(circle_directions(fits[0], DIGIT_WITH_2 if ps == "digit" else SLOW))
            rng = np.random.default_rng(120_000 + 1000 * (pos == "b") + 100 * (ps == "slow") + k)
            directions = [random_directions(x, size, rng) for x in rest]
        run_one(model, quads, pos, X, directions, ref, watch).to_csv(f, index=False)
        print(name, "saved")
