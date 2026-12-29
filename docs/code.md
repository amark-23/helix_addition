# Code guide

Conventions, modules and file formats. Every function also has a docstring.

## Conventions

**Prompts.** Four solved examples, then the question. `make_prompt` in each package builds them.

| Task | Question | Pairs | Tokens | a | b | Last token |
|---|---|---|---|---|---|---|
| addition | `calc: a+b=` | 9,992 | 44 | 40 | 42 | 43 (`=`) |
| subtraction | `calc: a-b=`, a >= b | 5,046 | 44 | 40 | 42 | 43 (`=`) |
| max | `calc: max(a,b)=` | 9,996 | 49 | 45 | 47 | 48 (`)=`) |

The suppression hooks read the position from `helixadd.intervene.EQ`. It is 43;
`helixcmp.q1.run_all` sets it to 48 for the session, so restart the session before running
addition or subtraction again.

**Points.** The residual stream has 17 points: 0 is the embedding, i is after layer i - 1.
Interventions on the operands use points 0 to 11, up to after layer 10.

**Outcomes.** The answer is generated greedily and compared digit by digit with the correct one
(`readout.outcome`): N unchanged, U only the units changed, M only the tens and above changed,
B both, X no number.

**Features and groups.** A feature is a (layer, feature id) pair. A group is a DataFrame with the
columns `layer` and `feature`. `intervene.by_layer` turns it into `{layer: feature ids}` for the
hooks. An extra `value` column gives the target activation of each feature; without it the group
is switched off.

**Names of groups.**

| Name | Meaning |
|---|---|
| last digit, magnitude, comparison, mod 100, mixed family | supernodes: labeled features of one family (`groups.supernode`) |
| cluster 0 to 7 | the k-means clusters, k = 8 (`results/clusters_all`) |
| units, tens | the final groups (`q1.final_groups`): the units cluster (331 features), and the tens cluster with the non-dense part of the broad cluster (838) |
| dense, mostly active | features that fire on more than 90% of prompts |

**Names of circles.** Fast: periods 10, 5, 10/3, 2.5 (`digit`), and also 2 (`digit+2`). Slow:
periods 100 and 50 (`slow`). The swaps in the paper use `digit+2` and `slow`.

**Random controls.** Random groups have the same number of features per layer
(`groups.random_group`, `groups.random_near`). Random directions have the same number of
dimensions as the swapped circles (`q2.random_directions`). All seeds are fixed in the code.

**Saving.** `results.py` saves each table or set of arrays next to a `params.json`. Loading with
other parameters raises an error. Runners that write one CSV per run skip the files that exist.

## Modules

### `helixadd`: addition and shared code

| Module | Contents |
|---|---|
| `prompts.py`, `readout.py` | prompts, pairs, the carry; parsing answers and outcome categories |
| `model.py` | loading the model with its transcoders, generation, answer logits |
| `results.py` | saving and loading results with their parameters |
| `clean.py`, `activations.py` | clean accuracy; every feature's activation at `=` |
| `scoring.py`, `labels.py` | R² of each variable for each feature; the label rules |
| `clusters.py` | power spectra of the operand plots, clustering, comparison with the labels |
| `groups.py`, `intervene.py` | supernodes and random groups; switching a group off or to a value |
| `q1.py`, `analysis.py` | suppression runs; the pathway test |
| `graphs.py`, `diagram.py` | summaries of attribution graphs; boxes of the path diagrams |
| `helix.py` | operand vectors, spectrum, helix fit, patching, circle directions, shift and change |
| `q2.py` | circle swaps, removals, carry flips, partial helices |
| `rerun.py` | the circle interventions of the paper, saved under `results/rerun/` |
| `output_helix.py` | the answer as a helix at `=`, and which pathway writes which circles |
| `output_check.py` | effect of the mod 100 features on the number tokens |
| `plots.py` | operand plots |

### `helixsub` and `helixcmp`

Both have `prompts`, `clean`, `activations`, `labels`, `q1` and `q2`, with the same roles as in
`helixadd`. `helixsub` adds `clusters` (spectra on the triangle a >= b) and `output_helix`.
`helixcmp` adds `baseline`, which compares five comparison prompts.

Modules import torch only inside the functions that need it, except `model`, `activations`,
`clean` and `intervene`. The analysis scripts therefore run without torch.

## The helix fit

`helix.fit(numbers, X, periods)` fits, by least squares with an intercept,

    X ≈ offset + basis(numbers) @ C

where `basis` holds the number itself (the line), then a cosine and a sine for each period. Row 0
of `C` is the direction of the line, and rows 1 + 2j and 2 + 2j span the circle of period j.
`circle_directions(C, kept)` returns orthonormal directions of the chosen circles. The circle of
period 2 has one direction, because sin(πn) = 0. `predict` rebuilds the vectors.

| Set | Periods | In the code |
|---|---|---|
| P4 | 2, 5, 10, 100 | `helix.PERIODS` |
| P5 | 2, 5, 10, 50, 100 | `helix.PERIOD_SETS["5 periods"]`, `output_helix.PERIODS` |
| P7 | 2, 2.5, 10/3, 5, 10, 50, 100 | `helix.Q2_PERIODS` (used for every swap and removal) |

## File formats

**`eq_activations/data.npz`**: sparse activations at the last token. One entry per active feature
and prompt: `prompt` (row in the list of pairs), `layer`, `feature`, `value`. One entry per
prompt: `a`, `b`.

**`feature_scores/data.csv`**: one row per scored feature (active on at least 20 prompts). For each
variable, `value: <variable>` and `shape: <variable>` are the R² on the activations and on the
on/off pattern. Then `best_var`, `best_r2`, `role` and `family`. For addition,
`feature_labels/data.csv` holds the final labels after the manual review.

**`clusters_all/data.csv`**: `layer`, `feature`, `n_prompts`, `category`, `total activation`, and the
cluster id under each setting (`kmeans 8` is the one used).

**`q1_*/runs/*.csv`**: one file per group, one row per prompt: `a`, `b`, `carry`, `correct`, `raw`,
`pred`, `outcome`, `logit_correct`, and `S <group>`, the summed activation of each watched group.
Random groups are named `random__<group>__<k>.csv`. `plan.csv` lists the group sizes.

**`q2_*/runs/*.csv`**: one file per run, one row per prompt: `a`, `b`, the target pair `a2`, `b2`,
`carry`, `raw`, `pred`, `outcome` (against a + b), `predicted` (the answer is a2 + b2), and for each
watched group `shift`, `change` and `off-target`. File names start with the edited operand.

**`q2_*/reference/*.npz`**: activations of each watched group, `clean|<group>` and `target|<group>`,
with the shape (prompts, features).

**`number_acts/data.npz`**: `a` and `b`, each (17 points, 100 numbers, 2048).

**`eq_resid/data.npz`**: `sum_mean` (17, 199, 2048), `sum_count`, `sample` (17, 2000, 2048), and the
sampled `a`, `b`.

**`output_helix_suppressed/data.npz`**: `coef` (runs, points after layers 11 to 15, columns, 2048), the
coefficients of the helix model in each run, and `a`, `b`.

**`rerun/summary.csv`**: `number`, `first run`, `rerun`: every number of the paper that uses the helix
fit, from the earlier folders and from `rerun/`.

**`tens_errors/by_last_digit.csv`**: per run, carry or borrow, and band of the correct answer's last
digit: the number of prompts and the shares whose tens digit went up or down. `distance.csv`: how many
answers with changed tens are within 5 of the correct one.

**`output_helix_control/data.csv`**: held-out R² per layer, operand model (`helices` or `detailed`) and
added term.
