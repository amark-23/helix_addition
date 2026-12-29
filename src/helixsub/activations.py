"""Transcoder feature activations at "=" for every subtraction prompt."""
import importlib.metadata as md

import numpy as np
import torch

from helixadd.activations import eq_activations
from helixadd.model import MODEL_NAME, TRANSCODER_SET
from helixadd.results import load_arrays_if_exists, save_arrays
from helixsub.prompts import PREFIX, all_pairs, make_prompt

FOLDER = "results/sub/eq_activations"


def collect(model, folder=FOLDER, n=None):
    """Same as helixadd.activations.collect, on the subtraction prompts.

    n: use only the first n pairs (for testing).
    """
    params = {
        "model": MODEL_NAME, "transcoders": TRANSCODER_SET, "dtype": "float16",
        "prefix": PREFIX, "pairs": "all_pairs(), a >= b" if n is None else f"all_pairs()[:{n}]",
        "position": "last",
        "circuit_tracer": md.version("circuit-tracer"),
        "transformers": md.version("transformers"),
        "torch": md.version("torch"),
    }
    data = load_arrays_if_exists(folder, params)
    if data is not None:
        return data

    pairs = all_pairs() if n is None else all_pairs()[:n]
    prompt, layer, feature, value = [], [], [], []
    for i, (a, b) in enumerate(pairs):
        l, f, v = eq_activations(model, make_prompt(a, b))
        layer.append(l)
        feature.append(f)
        value.append(v)
        prompt.append(torch.full((len(l),), i))
        if i % 1000 == 0:
            print(i, "of", len(pairs))

    data = {
        "prompt": torch.cat(prompt).numpy(),
        "layer": torch.cat(layer).numpy(),
        "feature": torch.cat(feature).numpy(),
        "value": torch.cat(value).numpy(),
        "a": np.array([a for a, b in pairs]),
        "b": np.array([b for a, b in pairs]),
    }
    save_arrays(folder, params, **data)
    return data
