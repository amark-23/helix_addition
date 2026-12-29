"""All figures of the paper, from the saved results, in one style.

Output: figures/paper/*.pdf (vector) and *.png. Each function draws one figure;
run the whole file to redraw them all.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from helixadd.helix import Q2_PERIODS, circle_directions, fit
from helixadd.plots import operand_grid

OUT = Path("figures/paper")
OUT.mkdir(parents=True, exist_ok=True)
UNITS, TENS, BOTH, GREY = "#2E6FB0", "#D9822B", "#7B57A6", "#9A9A9A"
COL, WIDE = 3.5, 7.2                      # IEEE column and page width, inches
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- overview
def overview():
    fig, ax = plt.subplots(figsize=(WIDE, 2.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")

    def box(x, y, w, h, text, color, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=color, ec="none", alpha=0.18))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5,
                weight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, color="#444444", style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9,
                                     color=color, lw=1.1, linestyle=ls))

    box(1, 11, 10, 8, "operands\n$a$, $b$\n(own tokens)", GREY, True)
    box(19, 19, 17, 8, "fast circles\n$T = 10, 5, 2$", UNITS)
    box(19, 3, 17, 8, "slow circles\n$T = 100, 50$", TENS)
    box(44, 19, 19, 8, "units pathway\nat \"=\"\nL11–15", UNITS, True)
    box(44, 3, 19, 8, "tens pathway\nat \"=\"\nmostly L8–14", TENS, True)
    box(71, 11, 13, 8, "answer helix\n$h(a+b)$ at \"=\"\nafter L14", GREY, True)
    box(90, 11, 9, 8, "answer\ntoken", GREY)
    arrow(11.5, 16, 18.5, 23); arrow(11.5, 14, 18.5, 7)
    arrow(36.5, 23, 43.5, 23, UNITS); arrow(36.5, 7, 43.5, 7, TENS)
    arrow(63.5, 23, 70.5, 17, UNITS); arrow(63.5, 7, 70.5, 13, TENS)
    arrow(84.5, 15, 89.5, 15)
    arrow(53.5, 18.5, 53.5, 11.5, "#444444", ls="--")
    ax.text(54.5, 15, "units\ninformation", fontsize=7, va="center")
    ax.text(40, 28.7, "reads", fontsize=7, ha="center", color="#444444")
    ax.text(67, 28.7, "writes", fontsize=7, ha="center", color="#444444")
    save(fig, "overview")


# ---------------------------------------------------------------- operand circles
def circles():
    X = np.load("results/number_acts/data.npz")["a"]
    point = 11                                         # after layer 10
    C = fit(np.arange(100), X[point], Q2_PERIODS)[1]
    n = np.arange(100)
    periods = [100, 50, 10, 5, 2]
    fig, axes = plt.subplots(1, 5, figsize=(WIDE, 1.65))
    for ax, T in zip(axes, periods):
        D = circle_directions(C, [T])
        Z = (X[point] - X[point].mean(axis=0)) @ D.T
        if Z.shape[1] == 1:                            # T = 2: one direction (sin of pi n is 0)
            Z = np.column_stack([Z[:, 0], np.zeros(100)])
        color = n % T if T <= 10 else n
        cmap = "tab10" if T <= 10 else "viridis"
        ax.scatter(Z[:, 0], Z[:, 1], c=color, cmap=cmap, s=7, vmin=0, vmax=(9 if T <= 10 else 99))
        ax.set_title(f"$T = {T}$"); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", "datalim")
    fig.suptitle("Numbers 0–99 on the circle planes of the fit (operand $a$, after layer 10; colour: "
                 "$n$ mod $T$ for $T \\leq 10$, $n$ otherwise)", fontsize=7, y=0.02)
    save(fig, "circles")


# ---------------------------------------------------------------- patching with period sets
def patching():
    df = pd.read_csv("results/helix_patching_periods/data.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9), sharey=True)
    names = {"4 periods": "100, 10, 5, 2", "5 periods": "100, 50, 10, 5, 2", "7 periods": "all seven"}
    colors = {"4 periods": GREY, "5 periods": TENS, "7 periods": UNITS}
    for ax, pos in zip(axes, ["a", "b"]):
        d = df[df["position"] == pos]
        full = d[d["method"] == "layer patch"].set_index("point")["logit difference"]
        for m in ["4 periods", "5 periods", "7 periods"]:
            s = d[d["method"] == m].set_index("point")["logit difference"] / full
            ax.plot(s.index, s.values, marker="o", ms=2.5, color=colors[m], label=names[m],
                    ls="--" if m == "7 periods" else "-")
        ax.set_xticks(range(12), ["emb"] + [f"L{i}" for i in range(11)], rotation=0, fontsize=6)
        ax.set_ylim(0, 1.05); ax.set_title(f"operand ${pos}$"); ax.set_xlabel("patched after")
    axes[0].set_ylabel("share of the real\nvector's effect")
    axes[1].legend(frameon=False, loc="lower right", title="periods (with the line)", title_fontsize=7)
    save(fig, "patching")


# ---------------------------------------------------------------- operand plot -> spectrum
def spectrum_method():
    acts = np.load("results/eq_activations/data.npz")
    pick = [("units of a + b", 15, 70977), ("units of a and b (lookup)", 14, 61054),
            ("tens of a and b (lookup)", 14, 53961), ("a vs b (broad)", 10, 87749)]
    fig, axes = plt.subplots(2, 4, figsize=(WIDE, 3.5))
    for col, (name, layer, feature) in enumerate(pick):
        G = np.nan_to_num(operand_grid(acts, layer, feature))
        P = np.abs(np.fft.fft2(G - G.mean())) ** 2
        P = np.fft.fftshift(P / P.sum())
        axes[0, col].imshow(np.where(G > 0, G, np.nan), origin="lower", cmap="viridis")
        axes[0, col].set_title(f"{name}\nL{layer} #{feature}")
        axes[1, col].imshow(np.log10(P + 1e-7), origin="lower", cmap="magma", vmin=-6,
                            extent=[-50, 50, -50, 50])
        for ax in axes[:, col]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("operand plot\n(row $a$, column $b$)")
    axes[1, 0].set_ylabel("power spectrum\n(log, centred)")
    save(fig, "spectrum_method")


# ---------------------------------------------------------------- clusters
def clusters():
    acts = np.load("results/eq_activations/data.npz")
    df = pd.read_csv("results/clusters_all/data.csv")
    s = "kmeans 8"
    named = {df[df["category"] == c][s].mode()[0]: c for c in ["units", "tens", "mostly active", "mod 100"]}
    order = [(k, {"units": "units", "tens": "tens", "mostly active": "broad", "mod 100": "output"}[v])
             for k, v in named.items()]
    order = sorted(order, key=lambda kv: ["units", "tens", "broad", "output"].index(kv[1]))
    order += [(k, "sparse") for k in sorted(set(df[s]) - set(named))]
    fig, axes = plt.subplots(len(order), 6, figsize=(WIDE, 1.05 * len(order)))
    for row, (k, name) in zip(axes, order):
        members = df[df[s] == k]
        chosen = members.sample(6, random_state=0).sort_values("layer")
        for ax, (_, f) in zip(row, chosen.iterrows()):
            G = operand_grid(acts, int(f["layer"]), int(f["feature"]))
            ax.imshow(G, origin="lower", cmap="viridis"); ax.set_xticks([]); ax.set_yticks([])
        share = members["total activation"].sum() / df["total activation"].sum()
        row[0].set_ylabel(f"{name}\n{len(members)} feat.\n{share:.0%} act.", fontsize=7, rotation=0,
                          ha="right", va="center")
    save(fig, "clusters")


# ---------------------------------------------------------------- Q1 bars
def q1_bars():
    """Two rows: groups switched off (zero) and set to their mean; addition left, subtraction right."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    w = pd.read_csv("results/q1_whole_clusters/summary.csv").set_index("cluster")
    sp = pd.read_csv("results/q1_cluster5_split/summary.csv").set_index("run")
    cl = pd.read_csv("results/clusters_all/data.csv")
    num = {c: cl[cl["category"] == c]["kmeans 8"].mode()[0] for c in ["units", "tens", "mod 100"]}
    named = set(num.values()) | {cl[cl["category"] == "mostly active"]["kmeans 8"].mode()[0]}
    sparse = {"U": 0.0, "M": 0.0, "B": 0.0}
    assert all(w.loc[f"cluster {k}", ["U", "M", "B"]].sum() == 0 for k in set(cl["kmeans 8"]) - named)
    o = pd.read_csv("results/sub/q1_analysis/outcomes/data.csv").set_index("run")
    r = pd.read_csv("results/sub/q1_analysis/random/data.csv", header=[0, 1], index_col=0)
    c_u, c_t = f"cluster {num['units']}", f"cluster {num['tens']}"
    panels = {
        ("zero", "addition"): [("units", w.loc[c_u], w.loc[c_u, "random p95 U"]),
                               ("tens", w.loc[c_t], w.loc[c_t, "random p95 M"]),
                               ("broad, non-dense", sp.loc["rest, zero"], sp.loc["rest, zero", "random p95 M"]),
                               ("broad, dense", sp.loc["dense, zero"], None),
                               ("output", w.loc[f"cluster {num['mod 100']}"], None),
                               ("sparse (4 clusters)", sparse, None)],
        ("zero", "subtraction"): [("units", o.loc["units, zero"], r.loc["units, zero", ("p95", "U")]),
                                  ("tens", o.loc["tens, zero"], r.loc["tens, zero", ("p95", "M")]),
                                  ("broad, non-dense", o.loc["dense cluster rest, zero"],
                                   r.loc["dense cluster rest, zero", ("p95", "M")]),
                                  ("dense", o.loc["dense, zero"], None),
                                  ("difference", o.loc["diff, zero"], None),
                                  ("sparse (4 clusters)", o.loc["sparse, zero"], None)],
        ("mean", "addition"): [("units", sp.loc["cluster units, mean"], None),
                               ("tens", sp.loc["cluster tens, mean"], None),
                               ("broad, non-dense", sp.loc["rest, mean"], None),
                               ("broad, dense", sp.loc["dense, mean"], None)],
        ("mean", "subtraction"): [("units", o.loc["units, mean"], None), ("tens", o.loc["tens, mean"], None),
                                  ("dense", o.loc["dense, mean"], None), ("difference", o.loc["diff, mean"], None)],
    }
    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 4.4), sharey=True,
                             gridspec_kw={"hspace": 0.75, "wspace": 0.08})
    for i, mode in enumerate(["zero", "mean"]):
        for j, task in enumerate(["addition", "subtraction"]):
            ax, rows = axes[i, j], panels[(mode, task)]
            x = np.arange(len(rows))
            U = np.array([float(v["U"]) for _, v, _ in rows]) * 100
            M = np.array([float(v["M"]) for _, v, _ in rows]) * 100
            B = np.array([float(v["B"]) for _, v, _ in rows]) * 100
            ax.bar(x, U, 0.6, color=UNITS); ax.bar(x, M, 0.6, bottom=U, color=TENS)
            ax.bar(x, B, 0.6, bottom=U + M, color=BOTH)
            for k, tot in enumerate(U + M + B):
                ax.text(k, tot + 2, f"{tot:.0f}%", ha="center", fontsize=6.5)
            for k, (_, _, p95) in enumerate(rows):
                if p95 is not None and not pd.isna(p95):
                    ax.plot([k - 0.38, k + 0.38], [100 * float(p95)] * 2, color="black", lw=1.5)
            ax.set_xticks(x, [n for n, _, _ in rows], rotation=25, ha="right")
            ax.set_xlim(-0.6, 5.6); ax.set_ylim(0, 100)
            ax.set_title(f"{task}: group {'switched off (zero)' if mode == 'zero' else 'set to its mean'}")
        axes[i, 0].set_ylabel("answers changed (%)")
    handles = [Patch(color=UNITS, label="units only"), Patch(color=TENS, label="tens only"),
               Patch(color=BOTH, label="both"), Line2D([], [], color="black", lw=1.5, label="random 95th pct.")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    save(fig, "q1_bars")


# ---------------------------------------------------------------- Q2: change sizes and removal
def add_sizes():
    F = Path("results/q2_cluster_swaps")
    rows = []
    for pos in "ab":
        for k in ["digit", "slow"]:
            z = np.load(F / "reference" / f"{pos}_{k}.npz")
            sw = pd.read_csv(F / "runs" / f"{pos}_{k}_swap.csv")
            rs = pd.concat([pd.read_csv(F / "runs" / f"{pos}_{k}_random_{i:02d}.csv") for i in range(20)])
            for g in ["units", "tens"]:
                c, t = z[f"clean|{g}"], z[f"target|{g}"]
                rows.append({"operand": pos, "circles": "fast" if k == "digit" else "slow", "group": g,
                             "target move": np.median(np.linalg.norm(t - c, axis=1) / np.linalg.norm(c, axis=1)),
                             "swap change": sw[f"change {g}"].median(), "random change": rs[f"change {g}"].median()})
    return pd.DataFrame(rows)


def q2_bars():
    add = add_sizes()
    sub = pd.read_csv("results/sub/q2_sizes/data.csv")
    sub = sub[sub["group"].isin(["units", "tens"])]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.2), gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": 0.35})
    for ax, d, title in [(axes[0], add, "addition"), (axes[1], sub, "subtraction")]:
        m = d.groupby(["circles", "group"])[["swap change", "random change", "target move"]].mean()
        labels, x = [], 0
        for circ in ["fast", "slow"]:
            for g, c in [("units", UNITS), ("tens", TENS)]:
                v = m.loc[(circ, g)]
                ax.bar(x, v["swap change"], color=c, width=0.7)
                ax.bar(x, v["random change"], color="white", edgecolor="black", width=0.35, lw=0.6, hatch="////")
                ax.plot([x - 0.35, x + 0.35], [v["target move"]] * 2, color="black", lw=1, ls=":")
                labels.append(f"{circ}\n{g}"); x += 1
            x += 0.5
        ax.set_xticks([0, 1, 2.5, 3.5], labels); ax.set_title(title); ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("relative change of the group")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor="white", edgecolor="black", hatch="////", label="random directions"),
                            Line2D([], [], color="black", ls=":", label="real target run")],
                   frameon=False, loc="upper center", fontsize=6)

    P = Path("results/q2_posthoc/runs")
    parts = [("100", "period_100"), ("50", "period_50"), ("10", "period_10"), ("5", "period_5"),
             ("10/3", "period_3.33333"), ("2.5", "period_2.5"), ("2", "period_2"), ("fast", "digit+2"), ("slow", "slow")]
    Uw, Mw = [], []
    for _, k in parts:
        d = pd.concat([pd.read_csv(P / f"{op}_remove_{k}.csv") for op in "ab"])
        Uw.append(d["outcome"].isin(["U", "B"]).mean()); Mw.append(d["outcome"].isin(["M", "B"]).mean())
    rand = max((pd.read_csv(P / f"{op}_remove_random{k}_{r:02d}.csv")["outcome"] != "N").mean()
               for op in "ab" for k in (9, 4) for r in range(5))
    x = np.arange(len(parts))
    axes[2].bar(x - 0.2, np.array(Uw) * 100, 0.4, color=UNITS, label="units wrong")
    axes[2].bar(x + 0.2, np.array(Mw) * 100, 0.4, color=TENS, label="tens wrong")
    axes[2].axhline(rand * 100, color="black", lw=0.8, ls=":")
    axes[2].text(4, rand * 100 + 2, "random directions", fontsize=6, ha="center")
    axes[2].set_xticks(x, [p for p, _ in parts], fontsize=6); axes[2].set_xlabel("part set to its mean (addition)")
    axes[2].set_ylabel("prompts (%)"); axes[2].legend(frameon=False, loc="upper left", fontsize=6)
    axes[2].set_title("removal")
    save(fig, "q2_bars")


# ---------------------------------------------------------------- answer helix
def answer():
    add = pd.read_csv("results/output_helix/data.csv")
    sub = pd.read_csv("results/sub/output_helix/data.csv")
    pa = pd.read_csv("results/output_helix_periods/data.csv").set_index("point")
    ps = pd.read_csv("results/sub/output_helix_periods/data.csv").set_index("point")
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.2], "wspace": 0.4})
    for ax, d, v, title in [(axes[0], add, "sum", "addition, $s=a+b$"), (axes[1], sub, "diff", "subtraction, $d=a-b$")]:
        x = d["point"] - 1
        ax.plot(x, d["a, b helices"], color=GREY, marker="o", ms=2, label="$h(a)+h(b)$")
        ax.plot(x, d[f"+ {v} circles"], color=TENS, marker="o", ms=2, lw=1.8, label="+ circles in answer")
        ax.plot(x, d[f"+ shuffled {v} circles"], color=GREY, ls=":", label="+ shuffled")
        ax.plot(x, d[f"+ {v}, one-hot"], color=UNITS, ls="--", label="+ one-hot answer")
        ax.set_ylim(0, 1); ax.set_xlabel("after layer"); ax.set_title(title); ax.set_xticks(range(0, 16, 3))
    axes[0].set_ylabel("held-out $R^2$ at \"=\"")
    axes[0].legend(frameon=False, loc="lower left", fontsize=6)
    Ts = [2, 5, 10, 50, 100]
    cols = {T: [c for c in pa.columns if c.startswith("T=") and abs(float(c[2:]) - T) < 0.01][0] for T in Ts}
    x = np.arange(len(Ts))
    axes[2].bar(x - 0.2, [pa.loc[15, cols[T]] for T in Ts], 0.4, color=TENS, label="sum")
    axes[2].bar(x + 0.2, [ps.loc[15, cols[T]] for T in Ts], 0.4, color=UNITS, label="difference")
    axes[2].set_xticks(x, [str(T) for T in Ts]); axes[2].set_xlabel("period $T$ of the answer")
    axes[2].set_ylabel("share of variance"); axes[2].set_title("periods after layer 14")
    axes[2].legend(frameon=False)
    save(fig, "answer_helix")


def strength():
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.0), sharey=True)
    Ts = ["T=2", "T=5", "T=10", "T=50", "T=100"]
    for ax, path, title in [(axes[0], "results/output_helix_pathways/data.csv", "addition"),
                            (axes[1], "results/sub/output_helix_pathways/data.csv", "subtraction")]:
        d = pd.read_csv(path)
        d = d[d["point"] == 15]
        x = np.arange(len(Ts))
        for off, g, c in [(-0.2, "units", UNITS), (0.2, "tens", TENS)]:
            real = d[(d["run"] == g)][Ts].iloc[0].values
            rnd = d[d["random"] & (d["group"] == g)][Ts]
            ax.bar(x + off, real, 0.38, color=c, label=f"{g} group off")
            ax.errorbar(x + off, rnd.mean().values, yerr=[rnd.mean() - rnd.min(), rnd.max() - rnd.mean()],
                        fmt="o", ms=2.5, color="black", lw=0.8, capsize=2)
        ax.axhline(1, color=GREY, lw=0.8, ls=":")
        ax.set_xticks(x, [t[2:] for t in Ts]); ax.set_xlabel("period of the answer's circle")
        ax.set_title(title)
    axes[0].set_ylabel("circle strength after L14\n(1 = clean run)")
    axes[0].errorbar([], [], fmt="o", ms=2.5, color="black", label="random groups\n(mean, min--max)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, "circle_strength")


# ---------------------------------------------------------------- features of the other tasks
TASK_FEATURES = {
    "subtraction": ("results/sub", [(14, 89209, "units lookup"), (11, 81487, "units of $b$"),
                                    (12, 130753, "tens lookup"), (11, 8276, "tens of $b$"),
                                    (15, 83584, "difference $a-b$"), (12, 52061, "$a = b$")]),
    "max$(a,b)$": ("results/cmp", [(12, 82878, "units lookup"), (12, 106234, "units, additive"),
                                   (11, 80000, "tens lookup"), (12, 116054, "tens of min"),
                                   (14, 128315, "max$(a,b)$"), (8, 87698, "$a = b$")]),
}


def task_features():
    """Labeled features of subtraction and max(a, b), one row per task; grey: no prompt (b > a)."""
    fig, axes = plt.subplots(2, 6, figsize=(WIDE, 3.2))
    for row, (task, (root, feats)) in zip(axes, TASK_FEATURES.items()):
        acts = np.load(f"{root}/eq_activations/data.npz")
        scores = pd.read_csv(f"{root}/feature_scores/data.csv").set_index(["layer", "feature"])
        for ax, (layer, feature, name) in zip(row, feats):
            r2 = scores.loc[(layer, feature), "best_r2"]
            if root.endswith("sub"):
                ax.imshow(np.triu(np.ones((100, 100)), 1), origin="lower", cmap="Greys", vmin=0, vmax=8)
            ax.imshow(operand_grid(acts, layer, feature), origin="lower", cmap="viridis")
            ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(True)
            ax.set_title(f"{name}\nL{layer} #{feature}, $R^2$ {r2:.2f}", fontsize=6.5)
        row[0].set_ylabel(task, fontsize=8)
    fig.tight_layout(h_pad=1.4, w_pad=0.4)
    save(fig, "task_features")


# ---------------------------------------------------------------- max(a, b), Q1
def cmp_q1():
    """Left: share of max prompts answered with the other operand, per group (zero, mean), random 95th pct.
    Right: the same for the tens group by |a - b|, split by which operand is larger."""
    out = pd.read_csv("results/cmp/q1_analysis/outcomes/data.csv", index_col=0)
    p95 = pd.read_csv("results/cmp/q1_analysis/random/data.csv", index_col=0)["other operand"]
    gap = pd.read_csv("results/cmp/q1_analysis/by_gap/data.csv")
    groups = [("units", "units", UNITS), ("tens", "tens", TENS), ("broad_rest", "broad rest", GREY),
              ("order", "order", GREY), ("answer", "answer", BOTH)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(groups))
    for off, setting, hatch in [(-0.2, "zero", None), (0.2, "mean", "////")]:
        vals = [out["other operand"].get(f"{g},_{setting}", np.nan) for g, _, _ in groups]
        ax.bar(x + off, vals, 0.38, color=[c for _, _, c in groups], hatch=hatch, edgecolor="white")
        ax.bar([0], [0], color="lightgrey", hatch=hatch, edgecolor="white", label=f"set to {setting}")
    for i, (g, _, _) in enumerate(groups):
        key = g.replace("_", " ")
        if key in p95.index:
            ax.hlines(p95[key], i - 0.4, i, color="black", lw=1.2)
    ax.set_xticks(x, [n for _, n, _ in groups]); ax.set_ylabel("answer = other operand (%)")
    ax.plot([], [], color="black", lw=1.2, label="random 95th pct. (zero)")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    bins = list(dict.fromkeys(gap["gap"]))
    xb = np.arange(len(bins))
    for setting, ls in [("zero", "-"), ("mean", "--")]:
        for larger, c in [("a", TENS), ("b", GREY)]:
            d = gap[(gap["run"] == f"tens,_{setting}") & (gap["larger"] == larger)].set_index("gap").loc[bins]
            bx.plot(xb, d["other operand"], ls, marker="o", ms=3, color=c,
                    label=f"{setting}, max is ${larger}$")
    bx.set_xticks(xb, [b.replace("(", "").replace("]", "").replace(", ", "-") for b in bins])
    bx.set_xlabel("$|a-b|$"); bx.set_title("tens group"); bx.set_ylabel("answer = other operand (%)"); bx.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "cmp_q1")


if __name__ == "__main__":
    for f in [overview, circles, patching, spectrum_method, clusters, q1_bars, q2_bars, answer, strength,
              task_features, cmp_q1]:
        try:
            f()
        except Exception as e:                       # keep going; report which figure failed
            print("FAILED", f.__name__, type(e).__name__, e)
