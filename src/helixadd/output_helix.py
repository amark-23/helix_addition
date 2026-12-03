"""Is the answer a + b a helix at "="? Collect the residual stream on the "=" token.

Two collections, both at the 17 points of helix.collect_numbers (embedding, after each layer):
- per sum: the mean vector over every prompt with that sum, s = 0..198 (all 9,992 prompts);
- per prompt: the vectors of N_PROMPTS random prompts, to separate the sum from a and b.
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
