# Fourier Features in Addition

Code and results for the paper *Fourier Features in Addition* (Alexandros
Markopoulos, National Technical University of Athens).

Language models represent numbers as a helix of circles with different periods.
In Claude 3.5 Haiku, two-digit addition combines a rough estimate of the sum's
size with an exact computation of its last digit. This project connects the two
descriptions in Llama-3.2-1B, using its public transcoders, and asks:

1. **Does Llama-3.2-1B add through parallel pathways**, a last-digit pathway and at
   least one magnitude pathway, each changing a different part of the answer?
2. **Is each pathway fed by its own part of the helix**, and by which periods?

![Summary of the findings](figures/paper/overview.png)

## Findings

**Separate pathways.** Features at `=` are grouped without labels, by the power
spectrum of their activation over all pairs (a, b). Switching a group off at `=`
changes its own digit of the answer (998 prompts, 95th percentile of 20 random
groups of the same size in brackets):

| Group switched off | Features | Only the units | Only the tens | Both |
|---|---|---|---|---|
| units cluster | 337 | 52.9% (0.0%) | 0.0% (25.6%) | 20.7% |
| tens cluster | 497 | 0.0% (24.1%) | 70.4% (4.7%) | 0.0% |
| four sparse clusters, one at a time | 3,219 in total | 0.0% | 0.0% | 0.0% |

Supernodes built from labeled features split the same way. The tens also depend
partly on the units information.

**The operands are helices.** A fit with the line and the periods 100, 50, 10, 5 and 2
keeps 97 to 100% of an operand's effect on the answer. Without period 50 it keeps
79 to 84%.

**Each pathway reads its own circles.** On an operand's token, the fast circles
(periods 10, 5 and 2) or the slow circles (100 and 50) are swapped for those of
another number, or set to their mean:

| Circles | Swap: target answer | Removal: units wrong | Removal: tens wrong |
|---|---|---|---|
| fast | 86 to 88% | 81 to 83% | 18 to 19% |
| slow | 73 to 77% | 0% | 58 to 65% |
| slow and the straight line | 98% | 0% | 83 to 88% |
| random directions | at most 0.2% | at most 0.1% | at most 0.9% |

The slow swap reaches the target on 94 to 99% of prompts when the tens digit changes
by up to 3, and on at most 14% when it changes by 7 or more. With the straight
line swapped as well, the target is reached at every distance (at least 95%). The line
alone gives it on 5 to 6%. The tens pathway therefore reads the slow circles and the
line. Period 50 matters most for the tens among the single periods.

**The answer is a helix, written by both pathways.** At `=`, circles in a + b add
clearly to the operands' helices from layer 12 (held-out R² 0.39 to 0.60). After
layer 14 they do as well as a lookup of every sum (0.74 against 0.73). Without the
units group, the fast circles of the answer vanish; without the tens group, the
slow ones do.

**Other tasks.** Subtraction shows the same structure, with the borrow in place of
the carry. In max(a, b) the operands are represented by the same kinds of features,
but the model chooses one operand and copies it. Removing the fast circles of the
larger operand makes the model answer the smaller one on 76 to 81% of prompts, and
removing the slow circles on 42 to 54%.

The study covers one small base model, one prompt format with four examples, and
numbers from 0 to 99. How the sum is computed from the circles remains open.

## Setup

Python 3.10 or later.

```
git clone https://github.com/amark-23/helix_addition.git
cd helix_addition
pip install -e .
pip install numpy pandas scipy scikit-learn matplotlib
```

This is enough for every script, which runs on the saved results without a GPU.
Run the scripts from the repository root, for example:

```
python scripts/paper_figures.py
```

The model runs also need circuit-tracer, a GPU with about 14 GB (a Kaggle T4 was
used), and a Hugging Face token with access to `meta-llama/Llama-3.2-1B`:

```
pip install git+https://github.com/safety-research/circuit-tracer@v0.5.3
```

The notebooks are written for Kaggle. They clone this repository, read the token
from the Kaggle secret `HF_TOKEN`, and pack their results in a zip file.

## Layout

```
src/helixadd/    addition, and the code shared by all tasks
src/helixsub/    subtraction
src/helixcmp/    max(a, b)
notebooks/       GPU runs, numbered in the order they were run
scripts/         analysis and figures, run on the saved results
  checks/        blind checks and manual review of the labels
results/         every result, with the parameters that produced it
  sub/, cmp/     the same for subtraction and max(a, b)
  rerun/         the circle interventions used in the paper (notebook 31)
figures/         figures; paper/ holds those of the paper
docs/code.md     conventions, modules, and file formats
```

[`docs/code.md`](docs/code.md) describes the code in detail, and
[`results/README.md`](results/README.md) every result.

## From the paper to the code

### Figures and tables

| Paper | Script | Results it reads |
|---|---|---|
| Fig. 1 summary | `paper_figures.py` (`overview`) | none |
| Fig. 4 labeled features | `feature_examples.py` | `eq_activations` |
| Fig. 5 plots to spectra | `paper_figures.py` (`spectrum_method`) | `eq_activations` |
| Fig. 7 operand spectrum | `number_spectrum.py` | `number_acts` |
| Fig. 8 circles | `paper_figures.py` (`circles`) | `number_acts` |
| Fig. 9 patching | `paper_figures.py` (`patching`) | `rerun/helix_patching_periods` |
| Fig. 11 clusters | `paper_figures.py` (`clusters`) | `clusters_all`, `eq_activations` |
| Fig. 12 suppression | `paper_figures.py` (`q1_bars`) | `q1_whole_clusters`, `q1_cluster5_split`, `sub/q1_analysis` |
| Fig. 13 circle swaps | `paper_figures.py` (`q2_bars`) | `rerun/q2_cluster_swaps`, `rerun/q2_posthoc`, `rerun/sub/q2_swaps` |
| Fig. 14 answer helix | `paper_figures.py` (`answer`) | `output_helix`, `output_helix_periods`, `sub/` |
| Fig. 15 circle strength | `paper_figures.py` (`strength`) | `output_helix_pathways`, `sub/output_helix_pathways` |
| Fig. 16 other tasks | `paper_figures.py` (`task_features`) | `sub/`, `cmp/` |
| Fig. 17 max, suppression | `paper_figures.py` (`cmp_q1`) | `cmp/q1_analysis` |
| Fig. 18 max, circle removal | `paper_figures.py` (`cmp_removal`) | `rerun/cmp/q2_removal`, `cmp/q2_analysis` |
| Table I tens changes | `sub_q1_analysis.py` | `q1_runs`, `q1_cluster5_split` |

Figs. 2, 3, 6 and 10 have no script here. Numbers in the text that are in no figure:

| Result | Script |
|---|---|
| Patching shares, swap and removal rates, median shifts, nearest-number rule | `rerun_summary.py` |
| Tens errors by the last digit of the sum, and their distance from it | `tens_errors.py` |
| The sum at `=` before layer 12, against a detailed model of the operands | `output_helix_control.py` |

### Experiments

| Section | GPU notebook | Analysis scripts |
|---|---|---|
| Prompts and clean accuracy | 01 | `compare_templates.py` |
| Labeling features | 02 | `score_features.py`, `final_labels.py`, `relaxed_labels.py`, `checks/` |
| Grouping without labels | none | `clusters_labeled.py`, `clusters_all.py` |
| Suppression, supernodes | 03, 13 | `q1_analysis.py`, `q1_tens_analysis.py`, `q1_figures.py` |
| Suppression, clusters | 16, 18, 19 | `q1_cluster_analysis.py`, `q1_whole_clusters_analysis.py`, `q1_cluster5_split_analysis.py`, `tens_errors.py` |
| Attribution graphs (descriptive) | 04, 05, 12 | `q1_graphs_analysis.py`, `path_diagram.py`, `path_diagram_fine.py` |
| Operand helices | 06, 07, 14 | `number_spectrum.py`, `period_sets.py`, `helix_periods_analysis.py` |
| Circle swaps and removals | 08 to 11, 17, 31 | `q2_analysis.py`, `q2_descriptive_analysis.py`, `q2_cluster_swaps_analysis.py`, `rerun_summary.py` |
| Answer helix | 15, 23, 24 | `output_helix_analysis.py`, `output_helix_control.py`, `output_helix_pathways_analysis.py`, `mod100_output_analysis.py` |
| Subtraction | 20, 21, 22, 25, 26 | `sub_labels.py`, `sub_clusters.py`, `sub_q1_analysis.py`, `sub_q2_analysis.py`, `sub_output_helix_analysis.py` |
| Comparison, max(a, b) | 27 to 30 | `cmp_labels_clusters.py`, `cmp_operand_plots.py`, `cmp_q1_analysis.py`, `cmp_q2_analysis.py` |

A run that is already saved is skipped, so an interrupted notebook can be started
again. A result is loaded only if its saved parameters match.

### Files that are not in the repository

| Missing | How to get it | Needed by |
|---|---|---|
| `results/eq_resid/data.npz` (143 MB) | notebook 23 | `output_helix_analysis.py`, `output_helix_control.py`, notebook 24 |
| `results/output_helix_suppressed/data.npz` | notebook 24 | `output_helix_pathways_analysis.py` |
| `results/sub/eq_resid/data.npz` | notebook 26 | `sub_output_helix_analysis.py` |
| `results/cmp/q1_runs/`, `results/cmp/q2_removal/` (the random removals) | notebooks 29, 30 | `cmp_q1_analysis.py`, `cmp_q2_analysis.py` |
| `results/path_diagram/viewer/` | notebook 05 | the graph viewer |

The summaries computed from these files are in the repository, so the figures can
be drawn without them.

## References

- S. Kantamneni and M. Tegmark, *Language Models Use Trigonometry to Do Addition*, 2025.
- E. Ameisen, J. Lindsey et al., *Circuit Tracing: Revealing Computational Graphs in
  Language Models*, Transformer Circuits Thread, 2025.
- M. Hanna, M. Piotrowski, J. Lindsey and E. Ameisen, *circuit-tracer*, 2025.
