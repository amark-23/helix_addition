"""Do the mod 100 features write the answer token? Direct effect of a feature's
decoder vector on the logits of the number tokens 0-999."""
import numpy as np

NUMBERS = np.arange(1000)       # single tokens in the Llama 3 tokenizer
N_RANDOM = 200                  # layer-15 features outside the families, as a baseline
SEED = 0


def number_token_ids(model):
    """Token ids of the numbers 0-999."""
    return [model.tokenizer.convert_tokens_to_ids(str(n)) for n in NUMBERS]


def decoder_logits(model, layer, features):
    """(len(features), 1000): each feature's decoder vector, scaled by the final norm's
    weight, times the unembedding columns of the number tokens. Ignores the norm's
    division by the vector length, so only the shape across tokens is meaningful."""
    import torch

    with torch.no_grad():
        d = model.transcoders._get_decoder_vectors(layer, torch.tensor(features)).float()   # (k, d_model)
        w = model.ln_final.w.float()                                                       # (d_model,)
        U = model.W_U[:, number_token_ids(model)].float()                                  # (d_model, 1000)
        return ((d.to(w.device) * w) @ U.to(w.device)).cpu().numpy()


def run(model, folder="results/mod100_logits"):
    """Logits of the number tokens for every mod 100 feature and for N_RANDOM unclear features of
    layer 15 (needs the GPU). Saved to `folder`; returns the same arrays.
    """
    import json
    from pathlib import Path

    import pandas as pd

    labels = pd.read_csv("results/feature_labels/data.csv")
    mod100 = labels[labels["family"] == "mod 100"]
    pool = labels[(labels["layer"] == 15) & (labels["role"] == "unclear")]
    rand = pool.sample(min(N_RANDOM, len(pool)), random_state=SEED)
    out = {}
    for name, g in [("mod100", mod100), ("random", rand)]:
        assert (g["layer"] == 15).all()
        out[f"{name}_features"] = g["feature"].to_numpy()
        out[f"{name}_logits"] = decoder_logits(model, 15, g["feature"].tolist())
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{folder}/data.npz", **out)
    (Path(folder) / "params.json").write_text(json.dumps({
        "layer": 15, "numbers": "0-999", "n_random": N_RANDOM, "seed": SEED,
        "random pool": "layer-15 features labeled unclear",
        "measure": "decoder vector * final norm weight @ unembedding of the number tokens"}, indent=2))
    return out
