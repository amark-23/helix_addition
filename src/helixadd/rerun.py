"""The circle interventions of the paper with the current helix fit, saved under results/rerun/.

The earlier results stay where they are. The random-direction runs, the reference runs and the
other runs that do not use the fitted circles are copied from them, so only the runs that do
are computed: 20 of q2_posthoc, 4 of q2_carry, 4 of q2_cluster_swaps, 4 of sub/q2_swaps,
4 of cmp/q2_removal (plus one clean run), 4 of q2_slow_line and the patching test. All runs are
resumable.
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


def run_slow_line(model, data, pairs, folder=OUT / "q2_slow_line"):
    """Swap and removal of the slow circles and the line together, on the pairs of the slow runs."""
    from helixadd import helix, q2

    folder = Path(folder)
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps(
        {"points": list(q2.POINTS), "fit_periods": list(helix.Q2_PERIODS), "edited": ["line", 100, 50],
         "swap_pairs": "slow", "removal_pairs": "digit", "seed": 0}, indent=2))
    watch = q2.cluster_watch()
    for p in ["a", "b"]:
        X = [data[p][i] for i in q2.POINTS]
        dirs = [{"X": x} for x in X]
        # rows 0 to 4 of the fit: the line, then the circles of periods 100 and 50
        D = [q2.orthonormal(helix.fit(np.arange(100), x, helix.Q2_PERIODS)[1][:5]) for x in X]
        means = [np.tile(x.mean(axis=0), (100, 1)) for x in X]
        for kind, pair_set, source in [("swap", "slow", None), ("remove", "digit", means)]:
            f = folder / "runs" / f"{p}_{kind}_slow+line.csv"
            if f.exists():
                continue
            z = np.load(OLD / f"q2_cluster_swaps/reference/{p}_{pair_set}.npz")
            ref = {w: {n: z[f"{w}|{n}"] for n in watch} for w in ["clean", "target"]}
            quads = q2.swap_pairs(pair_set, p, pairs, 0)
            q2.run_one(model, quads, p, dirs, D, ref, watch, source_X=source).to_csv(f, index=False)
            print(f.name, "saved")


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
        "slow circles and line": lambda: run_slow_line(model, data, pairs),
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
