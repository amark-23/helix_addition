"""Save results together with the parameters that produced them.

A result is a folder with params.json and data.csv (tables) or data.npz (arrays). Loading checks
the saved parameters: the same ones give the saved result, different ones raise an error, so a
result is never mixed with, or overwritten by, a different run.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_if_exists(folder, params):
    """The saved table, or None if there is none. Raises ValueError if its parameters differ."""
    folder = Path(folder)
    if not (folder / "params.json").exists():
        return None
    saved = json.loads((folder / "params.json").read_text())
    if saved != params:
        raise ValueError(f"{folder} holds a result with different parameters:\n{saved}")
    return pd.read_csv(folder / "data.csv")


def save(folder, params, df):
    """Save a table and its parameters."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "data.csv", index=False)
    (folder / "params.json").write_text(json.dumps(params, indent=2))


def load_arrays_if_exists(folder, params):
    """The saved arrays as a dict, or None if there are none. Raises ValueError if their
    parameters differ.
    """
    folder = Path(folder)
    if not (folder / "params.json").exists():
        return None
    saved = json.loads((folder / "params.json").read_text())
    if saved != params:
        raise ValueError(f"{folder} holds a result with different parameters:\n{saved}")
    return dict(np.load(folder / "data.npz"))


def save_arrays(folder, params, **arrays):
    """Save named arrays (compressed) and their parameters."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "data.npz", **arrays)
    (folder / "params.json").write_text(json.dumps(params, indent=2))
