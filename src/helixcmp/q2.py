"""Does the choice in max(a, b) read the operands' circles?

On one operand's token, the part of its vector along the fast circles (periods 10, 5, 10/3,
2.5, 2) or the slow circles (100, 50) is set to its average over the numbers 0..99, at every
point from the embedding to after layer 10, as the removal runs of addition
(helixadd.q2.run_posthoc). Each removal is compared with removals of random number directions
of the same size, outside every circle and the line. The number vectors are collected on max
prompts. A run records the outcome against max(a, b) and whether the answer is the other operand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from helixadd.helix import Q2_PERIODS, circle_directions, fit
from helixadd.q2 import (DIGIT_WITH_2, POINTS, SLOW, generate, make_swap_hooks, orthonormal,
                         point_directions, random_directions)
from helixadd.readout import outcome, parse_answer
from helixcmp.prompts import EXCLUDED, PREFIX, make_prompt

A_POS, B_POS = 45, 47
POS = {"a": A_POS, "b": B_POS}
FIXED_B = 50
N_PARTNERS = 20
N_RANDOM = 10
NUMBERS_FOLDER = "results/cmp/number_acts"
FOLDER = Path("results/cmp/q2_removal")
PARTS = {"fast": DIGIT_WITH_2, "slow": SLOW}


def number_prompts(seed=0):
    """For a: max(a, 50) (a's token comes before b's). For b: N_PARTNERS random a per b."""
    rng = np.random.default_rng(seed)
    a_pairs = [(a, FIXED_B) for a in range(100)]
    b_pairs = []
    for b in range(100):
        choices = [a for a in range(100) if (a, b) not in EXCLUDED]
        b_pairs += [(int(a), b) for a in rng.choice(choices, N_PARTNERS, replace=False)]
    return a_pairs, b_pairs


def collect_numbers(model, folder=NUMBERS_FOLDER, batch=20, seed=0):
    """Residual stream on the number tokens of max prompts, at the 17 points of helixadd.helix
    (needs the GPU). Returns {"a": (17, 100, d), "b": (17, 100, d)}.
    """
    import importlib.metadata as md

    import torch

    from helixadd.model import MODEL_NAME, tokenize
    from helixadd.results import load_arrays_if_exists, save_arrays

    params = {"model": MODEL_NAME, "dtype": "float16", "prefix": PREFIX,
              "points": "blocks.0.hook_resid_pre, then blocks.L.hook_resid_post for L = 0..15",
              "a": f"a = 0..99 in max(a,{FIXED_B})", "b": f"mean over {N_PARTNERS} random a per b, seed {seed}",
              "positions": [A_POS, B_POS], "transformer_lens": md.version("transformer-lens"),
              "circuit_tracer": md.version("circuit-tracer"), "torch": md.version("torch")}
    data = load_arrays_if_exists(folder, params)
    if data is not None:
        return data

    names = ["blocks.0.hook_resid_pre"] + [f"blocks.{L}.hook_resid_post" for L in range(model.cfg.n_layers)]
    a_pairs, b_pairs = number_prompts(seed)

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
    b_acts = run(b_pairs, B_POS).reshape(len(names), 100, N_PARTNERS, -1).mean(axis=2)
    save_arrays(folder, params, a=a_acts, b=b_acts)
    return {"a": a_acts, "b": b_acts}


def run_one(model, pairs, pos, means, directions, batch=64):
    """One removal on every prompt: along `directions` (per point), the operand's vector takes the
    average over numbers. Empty directions = the clean run."""
    rows = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        sources = [np.tile(m, (len(chunk), 1)) for m in means]
        hooks = make_swap_hooks(model, pos, sources, directions)
        texts, _ = generate(model, [make_prompt(a, b) for a, b in chunk], hooks, {})
        for j, (a, b) in enumerate(chunk):
            pred = parse_answer(texts[j])
            rows.append({"a": a, "b": b, "correct": max(a, b), "raw": texts[j], "pred": pred,
                         "outcome": outcome(pred, max(a, b)), "other operand": a != b and pred == min(a, b),
                         "same tens": a // 10 == b // 10})
    return pd.DataFrame(rows)


def plan(n_random=N_RANDOM):
    """(name, operand, part, random index or None)."""
    runs = [("clean", "a", None, None)]
    for p in ["a", "b"]:
        for part in PARTS:
            runs.append((f"{p} remove {part}", p, part, None))
            runs += [(f"{p} remove {part} random {k:02d}", p, part, k) for k in range(n_random)]
    return runs


def run_all(model, data, folder=FOLDER, n_random=N_RANDOM):
    """Every run of plan() not saved yet (resumable)."""
    from helixadd.model import tokenize
    from helixcmp.q1 import eval_pairs

    assert tokenize(model, [make_prompt(36, 59)]).shape[1] == 49, "the max prompt is not 49 tokens long"
    folder = Path(folder)
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    pairs = eval_pairs()
    (folder / "params.json").write_text(json.dumps({
        "points": POINTS, "periods": Q2_PERIODS, "fast": DIGIT_WITH_2, "slow": SLOW, "n_prompts": len(pairs),
        "n_random": n_random, "activations": NUMBERS_FOLDER, "positions": POS,
        "removal": "the part along the directions set to the average over the numbers 0..99",
        "random": "directions in the number space outside every circle and the line, same size",
        "pairs": "helixcmp.q1.eval_pairs()"}, indent=2))
    cache = {}
    for name, pos, part, k in plan(n_random):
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
            means = [data[pos][i].mean(axis=0) for i in POINTS]
            cache[pos] = (fits, rest, means)
        fits, rest, means = cache[pos]
        d = data[pos].shape[-1]
        if part is None:
            directions = [np.zeros((0, d))] * len(POINTS)
        elif k is None:
            directions = [circle_directions(C, PARTS[part]) for C in fits]
        else:
            size = len(circle_directions(fits[0], PARTS[part]))
            rng = np.random.default_rng(150_000 + 1000 * (pos == "b") + 100 * (part == "slow") + k)
            directions = [random_directions(x, size, rng) for x in rest]
        run_one(model, pairs, POS[pos], means, directions).to_csv(f, index=False)
        print(name, "saved")
