"""Which comparison prompt can be used? Five templates, with and without the four examples.

For each template: are the token positions fixed (every prompt the same length, the answer right
after the last token), and how often is the answer correct, overall, on pairs with the same tens
digit, and on a = b? max(a, b) was chosen. Output: results/cmp/baseline/, one row per prompt.
"""
import random

import numpy as np
import pandas as pd

EXAMPLES = [(31, 45), (78, 29), (52, 58), (64, 64)]


def _max(a, b):
    """Answer of the "max" and "larger" templates."""
    return str(max(a, b))


def _min(a, b):
    """Answer of the "min" template."""
    return str(min(a, b))


def _gt(a, b):
    """Answer of the "gt" template (a > b)."""
    return "True" if a > b else "False"


def _cmp(a, b):
    """Answer of the "cmp" template (the sign between a and b)."""
    return "<" if a < b else (">" if a > b else "=")


TEMPLATES = {
    # name: (question format, answer function, kind of answer)
    "max":    ("calc: max({a},{b})=", _max, "number"),
    "min":    ("calc: min({a},{b})=", _min, "number"),
    "gt":     ("calc: {a}>{b}=", _gt, "word"),
    "cmp":    ("calc: {a}?{b}=", _cmp, "symbol"),
    "larger": ("Q: Which is larger, {a} or {b}? A:", _max, "number"),
}


def make_prompt(name, a, b, few_shot=True):
    """The prompt of one template for a and b, with the four examples or without them."""
    question, answer, _ = TEMPLATES[name]
    sep = " " if question.endswith(":") else ""          # "A: 45", but "=45"
    prefix = "".join(question.format(a=x, b=y) + sep + answer(x, y) + "\n" for x, y in EXAMPLES)
    q = question.format(a=a, b=b)
    return prefix + q if few_shot else q


def parse(text, kind):
    """The answer the model gave: the first number, or the first non-space word or symbol."""
    t = text.lstrip()
    if kind == "number":
        digits = ""
        for ch in t:
            if ch.isdigit():
                digits += ch
            else:
                break
        return digits or None
    if kind == "word":
        return t.split()[0].strip(".,") if t.split() else None
    return t[:1] or None


def pairs(n=2000, seed=0):
    """n random pairs plus every a = b, minus the prefix examples."""
    rng = random.Random(seed)
    every = [(a, b) for a in range(100) for b in range(100) if (a, b) not in EXAMPLES]
    chosen = set(rng.sample(every, n)) | {(a, a) for a in range(100) if (a, a) not in EXAMPLES}
    return sorted(chosen)


def run(model, names=None, few_shot=True, batch=64, folder="results/cmp/baseline"):
    """Every template on every pair of pairs() (needs the GPU). names: templates to run (default all).
    Returns one row per prompt; saved to `folder`, with "_zeroshot" added when few_shot is False.
    """
    from helixadd.model import generate, tokenize
    from helixadd.results import load_if_exists, save

    names = list(TEMPLATES) if names is None else names
    params = {"templates": {k: v[0] for k, v in TEMPLATES.items() if k in names}, "examples": EXAMPLES,
              "few_shot": few_shot, "pairs": "2000 random (seed 0) + every a = b", "max_new_tokens": 4}
    tag = "" if few_shot else "_zeroshot"
    df = load_if_exists(folder + tag, params)
    if df is not None:
        return df

    rows = []
    for name in names:
        kind = TEMPLATES[name][2]
        ps = pairs()
        prompts = [make_prompt(name, a, b, few_shot) for a, b in ps]
        lengths = [len(model.tokenizer(p).input_ids) for p in prompts]
        by_len = {}
        for i, L in enumerate(lengths):
            by_len.setdefault(L, []).append(i)
        texts = [None] * len(prompts)
        for L, idx in by_len.items():                 # prompts of equal length can share a batch
            for i in range(0, len(idx), batch):
                chunk = idx[i:i + batch]
                for j, t in zip(chunk, generate(model, [prompts[k] for k in chunk])):
                    texts[j] = t
        last = model.tokenizer.convert_ids_to_tokens(tokenize(model, [prompts[0]])[0, -1:].tolist())[0]
        for (a, b), L, t in zip(ps, lengths, texts):
            correct = TEMPLATES[name][1](a, b)
            pred = parse(t, kind)
            rows.append({"template": name, "a": a, "b": b, "length": L, "last token": last, "raw": t,
                         "pred": pred, "correct": correct, "ok": pred == correct,
                         "case": "a = b" if a == b else ("same tens" if a // 10 == b // 10 else "different tens")})
        print(name, "done")
    df = pd.DataFrame(rows)
    save(folder + tag, params, df)
    return df


def summary(df):
    """Per template: share correct overall and per case, and whether all prompts have the same length."""
    out = df.groupby("template").agg(accuracy=("ok", "mean"), lengths=("length", "nunique"),
                                     last_token=("last token", "first"))
    out = out.join(df.pivot_table(index="template", columns="case", values="ok", aggfunc="mean"))
    return out
