"""Token positions and clean accuracy for max(a, b)."""
import pandas as pd

from helixcmp.prompts import PREFIX, all_pairs, answer, make_prompt


def positions(model, pairs=((36, 59), (0, 0), (99, 7), (5, 50))):
    """Prompt length and the positions of a, b and the last token; asserts they are the same for every pair."""
    from helixadd.model import tokenize

    found = set()
    for a, b in pairs:
        ids = tokenize(model, [make_prompt(a, b)])[0].tolist()
        toks = [model.tokenizer.decode([t]) for t in ids]
        n = len(toks)
        pa = max(i for i, t in enumerate(toks) if t.strip() == str(a) and i < n - 3)
        pb = max(i for i, t in enumerate(toks) if t.strip() == str(b) and i > pa) if a != b else pa + 2
        found.add((n, pa, pb))
        print(a, b, "length", n, "a at", pa, "b at", pb, "last token", repr(toks[-1]))
    assert len(found) == 1, f"positions differ between prompts: {found}"
    n, pa, pb = found.pop()
    return {"length": n, "a": pa, "b": pb, "last": n - 1}


def run_clean(model, folder="results/cmp/clean_accuracy", batch=64):
    """The model's answer to every max prompt (needs the GPU). One row per pair, with its case:
    a = b, same tens, or different tens.
    """
    from helixadd.model import generate
    from helixadd.readout import parse_answer
    from helixadd.results import load_if_exists, save

    params = {"prefix": PREFIX, "pairs": "all_pairs()", "max_new_tokens": 4}
    df = load_if_exists(folder, params)
    if df is not None:
        return df
    pairs = all_pairs()
    rows = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        for (a, b), text in zip(chunk, generate(model, [make_prompt(a, b) for a, b in chunk])):
            pred = parse_answer(text)
            rows.append({"a": a, "b": b, "raw": text, "pred": pred, "correct": pred == answer(a, b),
                         "case": "a = b" if a == b else ("same tens" if a // 10 == b // 10 else "different tens")})
    df = pd.DataFrame(rows)
    save(folder, params, df)
    return df
