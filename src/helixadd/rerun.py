"""The circle interventions of the paper with the current helix fit, saved under results/rerun/.

The earlier results stay where they are. The random-direction runs, the reference runs and the
other runs that do not use the fitted circles are copied from them, so only the runs that do
are computed: 20 of q2_posthoc, 4 of q2_carry, 4 of q2_cluster_swaps, 4 of sub/q2_swaps,
4 of cmp/q2_removal (plus one clean run), and the patching test. All runs are resumable.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np

OUT = Path("results/rerun")
OLD = Path("results")


def copy_controls(name, keep):
    """Copy the reference runs and the runs whose file stem passes `keep` to the new folder."""
    n = 0
    for sub in ["reference", "runs"]:
        (OUT / name / sub).mkdir(parents=True, exist_ok=True)
        if not (OLD / name / sub).exists():
            continue
        for f in sorted((OLD / name / sub).iterdir()):
            new = OUT / name / sub / f.name
            if (sub == "reference" or keep(f.stem)) and not new.exists():
                shutil.copy(f, new)
                n += 1
    print(name, "-", n, "files copied")


def posthoc_names():
    """The runs of q2_posthoc that the paper uses and that depend on the fitted circles."""
    from helixadd.q2 import REMOVALS

    return [f"{p} {x}" for p in ["a", "b"]
            for x in ["grid 10,5,2 main pairs"] + [f"remove {k}" for k in REMOVALS]]


CARRY_PARTS = ["fast+2", "fast+2+50"]


def run(model, max_random=0):
    """Every run. max_random: random removals per operand and part in max(a, b) (10 as in the first run)."""
    from helixadd import helix, q1, q2
    from helixcmp import q2 as cmp_q2
    from helixsub import q2 as sub_q2

    is_random = lambda stem: "random" in stem
    copy_controls("q2_cluster_swaps", is_random)
    copy_controls("sub/q2_swaps", is_random)
    copy_controls("q2_posthoc", lambda s: is_random(s) or s.endswith("line_slow_pairs"))

    data = dict(np.load("results/number_acts/data.npz"))
    sub_data = dict(np.load("results/sub/number_acts/data.npz"))
    pairs = q1.eval_pairs()
    steps = {
        "patching": lambda: helix.run_corrupted_periods(model, data, folder=OUT / "helix_patching_periods"),
        "swaps, addition": lambda: q2.run_cluster_swaps(model, data, pairs, folder=OUT / "q2_cluster_swaps"),
        "removals and grid": lambda: q2.run_posthoc(model, data, pairs, folder=OUT / "q2_posthoc", only=posthoc_names()),
        "carry flips": lambda: q2.run_carry_check(model, data, pairs, folder=OUT / "q2_carry", only=CARRY_PARTS),
        "swaps, subtraction": lambda: sub_q2.run_all(model, sub_data, folder=OUT / "sub/q2_swaps"),
        "removal, max": lambda: cmp_q2.run_all(
            model, cmp_q2.collect_numbers(model, folder=OUT / "cmp/number_acts"),
            folder=OUT / "cmp/q2_removal", n_random=max_random),
    }
    times_file = OUT / "minutes.json"
    minutes = json.loads(times_file.read_text()) if times_file.exists() else {}
    for name, step in steps.items():
        t = time.time()
        step()
        minutes[name] = round(minutes.get(name, 0) + (time.time() - t) / 60, 1)
        times_file.write_text(json.dumps(minutes, indent=2))
        print(f"== {name}: {minutes[name]} minutes")
    print("total:", round(sum(minutes.values()), 1), "minutes")
