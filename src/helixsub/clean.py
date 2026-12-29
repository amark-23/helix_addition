"""Clean accuracy on every subtraction pair."""
import importlib.metadata as md

import pandas as pd

from helixadd.model import MODEL_NAME, TRANSCODER_SET, answer_logits, generate, tokenize
from helixadd.readout import parse_answer
from helixadd.results import load_if_exists, save
from helixsub.prompts import A_POS, B_POS, EQ, PREFIX, all_pairs, answer, is_borrow, make_prompt


def check_positions(model, pairs=((36, 9), (99, 0), (50, 50), (7, 3))):
    """Every prompt must have the same length, with a, b and "=" at A_POS, B_POS and EQ."""
    for a, b in pairs:
        ids = tokenize(model, [make_prompt(a, b)])[0]
        toks = [model.tokenizer.decode([t]) for t in ids]
        assert len(ids) == EQ + 1, (a, b, len(ids))
        assert toks[A_POS].strip() == str(a) and toks[B_POS].strip() == str(b) and toks[EQ] == "=", (a, b, toks[-5:])
    print("positions ok:", A_POS, B_POS, EQ)


def run_clean(model, folder="results/sub/clean_accuracy", few_shot=True, batch=64):
    """As helixadd.clean.run_clean, for a - b: one row per pair, with the borrow in place of the
    carry (needs the GPU).
    """
    params = {"model": MODEL_NAME, "transcoders": TRANSCODER_SET, "dtype": "float16",
              "prefix": PREFIX if few_shot else "", "max_new_tokens": 4, "pairs": "all_pairs(), a >= b",
              "batch": batch, "circuit_tracer": md.version("circuit-tracer"),
              "transformers": md.version("transformers"), "torch": md.version("torch")}
    df = load_if_exists(folder, params)
    if df is not None:
        return df
    pairs = all_pairs()
    rows = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        prompts = [make_prompt(a, b, few_shot) for a, b in chunk]
        texts = generate(model, prompts)
        logits = answer_logits(model, prompts, [answer(a, b) for a, b in chunk])
        for (a, b), text, logit in zip(chunk, texts, logits):
            pred = parse_answer(text)
            rows.append({"a": a, "b": b, "borrow": is_borrow(a, b), "raw": text, "pred": pred,
                         "correct": pred == answer(a, b), "logit_correct": logit})
    df = pd.DataFrame(rows)
    save(folder, params, df)
    return df
