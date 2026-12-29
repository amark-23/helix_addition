"""Clean accuracy: the model's answers on every addition pair, with nothing switched off."""
import importlib.metadata as md

import pandas as pd

from helixadd.model import MODEL_NAME, TRANSCODER_SET, answer_logits, generate
from helixadd.prompts import PREFIX, all_pairs, is_carry, make_prompt
from helixadd.readout import parse_answer
from helixadd.results import load_if_exists, save

def run_clean(model, folder, few_shot=True, batch=64):
    """Generate the answer to every pair and compare it with a + b (needs the GPU).

    few_shot: with the four-example prefix, or the question alone. Returns one row per pair:
    a, b, carry, raw text, parsed answer, whether it is correct, and the correct answer's logit.
    Saved to `folder` with its parameters; an existing result with the same parameters is loaded.
    """
    params = {
        "model": MODEL_NAME, "transcoders": TRANSCODER_SET, "dtype": "float16",
        "prefix": PREFIX if few_shot else "", "max_new_tokens": 4,
        "pairs": "all_pairs()", "batch": batch,
        "circuit_tracer": md.version("circuit-tracer"),
        "transformers": md.version("transformers"),
        "torch": md.version("torch"),
    }
    df = load_if_exists(folder, params)
    if df is not None:
        return df

    pairs = all_pairs()
    rows = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        prompts = [make_prompt(a, b, few_shot=few_shot) for a, b in chunk]
        texts = generate(model, prompts)
        logits = answer_logits(model, prompts, [a + b for a, b in chunk])
        for (a, b), text, logit in zip(chunk, texts, logits):
            pred = parse_answer(text)
            rows.append({"a": a, "b": b, "carry": is_carry(a, b), "raw": text,
                         "pred": pred, "correct": pred == a + b,
                         "logit_correct": logit})
    df = pd.DataFrame(rows)
    save(folder, params, df)
    return df
