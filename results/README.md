# Results

Model: Llama-3.2-1B in float16, with the transcoders `mntss/transcoder-Llama-3.2-1B`
(16 layers, 131,072 features per layer), loaded through circuit-tracer v0.5.3.

The sections follow the paper. Folders are relative to `results/`. The circle interventions
(sections 6, 7 and the max(a, b) removals) are the runs in `rerun/` (notebook 31). The folders
`q2_*`, `sub/q2_*` and `helix_patching*` hold earlier runs of the same experiments with another
version of the helix fit. `rerun/summary.csv` lists both.

## Contents

1. [Prompts and clean accuracy](#1-prompts-and-clean-accuracy)
2. [Feature labels](#2-feature-labels)
3. [Grouping without labels](#3-grouping-without-labels)
4. [Suppression: separate pathways](#4-suppression-separate-pathways)
5. [Attribution graphs](#5-attribution-graphs)
6. [The operands as helices](#6-the-operands-as-helices)
7. [Which circles each pathway reads](#7-which-circles-each-pathway-reads)
8. [The answer helix](#8-the-answer-helix)
9. [Subtraction](#9-subtraction)
10. [Comparison, max(a, b)](#10-comparison-maxa-b)
11. [Limits](#11-limits)

## 1. Prompts and clean accuracy

Every prompt has a fixed 4-example prefix and one question:

```
calc: 31+45=76
calc: 17+29=46
calc: 52+86=138
calc: 63+78=141
calc: 36+59=
```

with $a, b \in \{0, \dots, 99\}$ (9,992 pairs; the 4 prefix pairs and their
swaps are left out). Each prompt is 44 tokens; $a$ is at position 40, $b$ at
42 and "=" at 43. The answer is read greedily (up to 4 tokens) and compared
digit by digit with $a + b$:

| | tens and above same | tens and above changed |
|---|---|---|
| **units same** | N (no change) | M (tens only) |
| **units changed** | U (units only) | B (both) |

X marks an output that does not start with a number. It never occurred.

Clean accuracy: 99.75% (`clean_accuracy/`). All 25 wrong answers are exactly
10 too high (units right), with true sums between 127 and 143. Without the
prefix the accuracy is similar (99.77%, `clean_accuracy_zeroshot/`) but the
errors are more varied. The evaluation set is 1,000 sampled pairs (half with a
carry) minus the 2 the model gets wrong: 998 prompts.

## 2. Feature labels

At "=", 10,839 features are active on at least one prompt; 5,043 are active
on at least 20 and were scored (`feature_scores/`).

**Score.** For a feature with activation $f$ and a candidate variable $v$
(for example the units digit of the sum), the prompts are grouped by the value
of $v$ and

$$R^2 = 1 - \frac{\sum_{\text{prompts}} \big(f - \bar f_{v}\big)^2}{\sum_{\text{prompts}} \big(f - \bar f\big)^2},$$

where $\bar f_{v}$ is the mean activation within the prompt's group. $R^2$ is
computed on the activation values and on the on/off pattern, against a library
of variables (operand and sum digits, ranges, comparisons, max/min, sum modulo
100). A feature is labeled when its best variable reaches $R^2 \ge 0.6$ and
leads the next by at least 0.15. Features active on more than 90% of prompts
are labeled "mostly active".

Each label has a **role** (add function, lookup table, sum, comparison) and a
**family** (last digit, magnitude, mod 100, comparison).

![Label examples](../figures/label_examples.png)

**Checks.** Two blind checks: labels hidden, features labeled by hand from
their operand plots, codebook in `blind_check/codebook.md`. Agreement on the
role: 77% (75 features) and 73% (30 harder features). Two manual reviews
(criteria in `manual_review/criteria.md`): the "tens (a, b)" lookup tables
(53 kept, 92 dropped) and the add function features (15 kept, 26 dropped).
Examples of every category: `../figures/taxonomy/taxonomy.pdf`.

**Final labels** (`feature_labels/`): 145 comparison, 233 sum, 81 lookup
table, 15 add function, 104 mixed, 315 mostly active, 4,150 unclear. The
labels favor precision: a feature whose pattern is unclear stays unlabeled.
The 578 features in the supernodes below are about 11% of the scored features
and hold about 43% of the activation at "=".

**Supernodes** (one per family, all roles together):

| Supernode | Features | Main parts |
|---|---|---|
| last digit | 108 | 56 "max or min of the units" features, 28 lookup, 14 sum |
| magnitude | 98 | 53 hand-checked lookup tables, 27 sum, 15 add function |
| comparison | 89 | features such as $a < b$ |
| mod 100 | 151 | sum features for the last two digits |
| mixed family | 132 | features matching more than one family |

## 3. Grouping without labels

Each feature is represented by the 2D power spectrum of its operand plot, reduced to 30 PCA
directions and clustered with k-means. On the labeled features, the adjusted Rand index against
the coarse category (units, tens, mod 100, mostly active) is (`clusters_labeled/`):

| Representation | k = 4 | k = 8 |
|---|---|---|
| power spectrum | 0.79 | 0.49 |
| raw operand plots | 0.16 | 0.11 |

With k = 8 on all 5,043 scored features (`clusters_all/`):

| Cluster | Features | Share of the activation | Content |
|---|---|---|---|
| 4, units | 337 | 19.7% | 99 of the 108 last-digit features |
| 3, tens | 497 | 21.7% | 123 tens and 45 mixed features |
| 5, broad | 604 | 34.3% | 260 mostly active, 37 tens and 59 mixed features |
| 6, output | 386 | 17.3% | all 151 mod 100 features |
| 0, 1, 2, 7, sparse | 3,219 | 7.1% | almost all unclear |

The **final groups** (`helixadd.q1.final_groups`) leave out features that fire on more than 90% of
prompts: units is cluster 4 (331 features), tens is cluster 3 with the rest of cluster 5 (838).

## 4. Suppression: separate pathways

### Labeled supernodes

**Method.** A supernode's features are switched off at "=" (activation set to
0, with live attention) on all 998 prompts. Controls: 100 random groups per
supernode, with the same number of features per layer, drawn from the scored
features that are not mostly active and never containing the supernode's own
features (`q1_runs/`, `q1_analysis/`).

**Rule.** The last-digit supernode must change the units on no-carry prompts
more often than 95% of random groups, and the tens no more often. The
magnitude supernode must do the opposite on all prompts.

![Q1 suppression](../figures/q1_suppression.png)

| Switched off | Intended digit changed | Random p95 | Other digit changed | Random p95 |
|---|---|---|---|---|
| last digit (no-carry) | U 48.0% [43.6, 52.4] | 0.2% | M 0.0% | 5.6% |
| magnitude (all) | M 25.9% [23.4, 28.6] | 2.0% | U 0.0% | 3.6% |

Brackets: 95% bootstrap intervals. **The rule passes.**

Internal test: switching off last digit changes the magnitude features' summed
activation by 12.05% (random p95 11.98%), a narrow fail; the other direction
passes (3.4% vs 5.7%). The supernodes affect different digits and interact internally.

Other results:
- Carry: with last digit off, both digits change on 26.6% of carry prompts
  and 14.5% of no-carry prompts (difference 6.9 to 17.3 points, 95% interval).
- Without its 56 "max or min of the units" features, the last-digit
  supernode changes the units on only 9.4%: those features carry most of
  the effect.
- Without its 53 hand-checked lookups, the magnitude supernode has almost no
  effect (0.2%).
- With looser labels ($R^2 \ge 0.5$, no manual review) both supernodes pass.
- Comparison off changes the tens on 40% of prompts, mixed family on 36%,
  mod 100 on 1%.

**The other tens groups** (`q1_tens_runs/`,
`scripts/q1_tens_analysis.py`). Comparison, mixed family, and the three tens
groups together (magnitude + comparison + mixed family, 319 features), each
against 100 random groups built the same way, on all prompts.

| Switched off | M | Random p95 | U | Random p95 |
|---|---|---|---|---|
| comparison | 39.8% | 0.5% | 0.0% | 27.4% |
| mixed family | 35.9% | 5.0% | 0.0% | 1.5% |
| tens combined | 72.3% | 3.3% | 0.1% | 28.1% |

All three change the tens far more than random groups and leave the units
alone. Together they change the tens on 72% of prompts, against 26 to 40% for
each group alone.

The random p95 for U is high for comparison and for the combined group. The
random pool excludes only the group's own features, so it can draw features of
the other families. One last-digit feature (layer 11, #113488, "units of the
smaller operand", $R^2 = 0.998$) changes the units on 27 to 38% of prompts
whenever it is drawn: in 6 of the 100 comparison groups, 11 of the combined
groups and 2 of the mixed-family groups. Without the groups that contain it,
the U p95 is 0.7% for comparison, 7.3% for the combined group and 1.3% for
mixed family. The real groups change the units on 0 to 0.1%.

### Clusters

Each cluster switched off whole, with 20 random groups where enough features are left to draw
them (`q1_whole_clusters/`):

| Cluster | U (random p95) | M (random p95) | B |
|---|---|---|---|
| 4, units | 52.9% (0.0%) | 0.0% (25.6%) | 20.7% |
| 3, tens | 0.0% (24.1%) | 70.4% (4.7%) | 0.0% |
| 5, broad | 4.9% | 12.1% | 34.5% |
| 6, output | 0.5% (0.0%) | 2.0% (0.5%) | 0.1% |
| 0, 1, 2, 7, sparse | 0% | 0% | 0% |

The broad cluster split into its dense features and the rest (`q1_cluster5_split/`):

| Run | Features | U | M | B |
|---|---|---|---|---|
| dense, switched off | 260 | 15.5% | 17.7% | 32.4% |
| dense, set to their mean | 260 | 0.0% | 0.2% | 0.0% |
| rest, switched off | 344 | 0.1% | 39.9% (random p95 7.8%) | 0.4% |
| rest, set to their mean | 344 | 0.2% | 31.0% | 0.8% |
| units cluster, set to its mean | 337 | 61.2% | 0.0% | 13.7% |
| tens cluster, set to its mean | 497 | 0.0% | 67.8% | 0.0% |

Random groups were only switched off, so the runs at the mean have no random control.

### The tens when the units side is off

`tens_errors/`, `scripts/tens_errors.py`. The tens mostly move by one, and the direction follows how
close the sum is to a multiple of ten as well as the carry. Last-digit supernode off:

| Sum ends in | No carry: up / down | Carry: up / down |
|---|---|---|
| 0 to 2 | 0% / 0% (48 prompts) | 0% / 32% (255) |
| 3 to 6 | 1% / 0% (200) | 7% / 7% (209) |
| 7 to 9 | 28% / 0% (250) | 64% / 0% (36) |

Of the answers with changed tens, 81% are within 5 of the correct sum (93% with the units cluster
set to its mean).

## 5. Attribution graphs

200 attribution graphs (100 carry, 100 no-carry; `q1_graphs/`). Replacement
score 0.67, completeness 0.93. The share of influence on the answer that
passes through the five supernodes is 13%, through mostly active features at
"=" 15%, through features at earlier positions 37%. A node's influence counts
every path through it, so earlier nodes collect credit for everything after
them; these shares are a rough guide to coverage only.

Per source feature, the direct input from last digit to magnitude (0.0010) is
about 5 times that from magnitude to last digit (0.0002), the same direction
as the internal test above.

**Path diagram** for one carry and one no-carry prompt (`path_diagram/`). Each
box is a group of nodes from the pruned graph; an arrow is the share of the
target box's direct input coming from the source box. The "switched off"
lines are real interventions on that prompt.

![Path diagram](../figures/path_diagram.png)

The diagram is an illustration of one prompt each. About 60% of the answer's
direct input comes from mostly active and unclear features and from error
nodes.

**Finer boxes** (`path_diagram/operand_features.csv`,
`path_diagram/box_interventions.csv`, notebook 12). Features on the operand
tokens are labeled by the property of the number they track (size or tens,
units, parity, mod 5; same $R^2$ rule as above). Features at "=" are grouped
by the variable they track. "off" gives the answer with that box switched off
on this prompt.

![Path diagram, finer boxes](../figures/path_diagram_fine.png)

- On 36 + 59, switching off "smaller ends in 6" gives 92 (units change),
  "tens of a, b" gives 85 and "smaller in the 30s" gives 65 (tens change).
  On 36 + 53, "smaller ends in 6" gives 86 and "smaller in the 30s" 59. The
  other boxes leave the answer unchanged on their own.
- The main routes run from the operand features through the min/max boxes
  ("smaller ends in 6", "smaller in the 30s") to the lookups and to
  "sum mod 100". 70 to 77% of the answer's direct input still comes from
  unlabeled nodes.

## 6. The operands as helices

For each number $n = 0, \dots, 99$, the residual stream on the number's token
was collected at 17 points: the embedding and after each of the 16 layers
(`number_acts/`). For $b$, the vector is the mean over 20 prompts with
different $a$, since $b$'s token can see $a$.

**Spectrum.** After removing the straight-line part, the Fourier spectrum over
$n$ has clear peaks at periods $T = 100, 50, 10, 5, 3.3, 2.5$ and $2$
(`number_spectrum/`).

![Spectrum across layers](../figures/number_spectrum.png)

![Spectrum after layer 10](../figures/number_spectrum_L10.png)

The straight line and $T = 100$ account for the largest share of the
differences between numbers at layers 3 to 5; $T = 10$ and $T = 5$ reach a
similar share at layers 9 to 12. These are shares of variance, which do not
show what the model uses.

**Helix fit.** Each number's vector is modeled as

$$x_n \approx \mu + C\, B(n), \qquad B(n) = \Big(n,\ \cos\tfrac{2\pi n}{T_1},\ \sin\tfrac{2\pi n}{T_1},\ \dots,\ \cos\tfrac{2\pi n}{T_K},\ \sin\tfrac{2\pi n}{T_K}\Big)^\top,$$

with $\mu$ and $C$ fitted by least squares, separately at every point. The cosine and sine columns
of $C$ for one period span that period's **circle**.

**Patching.** Following Kantamneni and Tegmark: in the run $a' + b$, the vector on the token of $a'$
is replaced by the fitted vector of $a$, and the logit difference of the answer $a + b$ is measured as
a share of what the real vector of $a$ gives. Fits use 80 numbers; the other 20 are patched. Range over
the embedding and layers 0 to 10 (`rerun/helix_patching_periods/`). R² is on held-out numbers,
averaged over the same points and 10 splits (`rerun/period_sets/`).

| Periods (with the line) | Share of the effect, a | b | Held-out R², a | b |
|---|---|---|---|---|
| 100, 10, 5, 2 (Kantamneni and Tegmark) | 0.79 to 0.84 | 0.79 to 0.83 | 0.40 | 0.39 |
| 100, 50, 10, 5, 2 | 0.97 to 0.99 | 0.97 to 1.00 | 0.49 | 0.47 |
| all seven | 0.97 to 0.99 | 0.97 to 1.01 | 0.49 | 0.48 |

Period 50 is needed; 10/3 and 2.5 add nothing. The fit holds about half of the variance and almost
all of the effect on the answer. After layer 11 the operand's own vector has under 8% of its earlier
effect (`helix_patching_corrupted/`): by then the number has been read into "=".

## 7. Which circles each pathway reads

**Swap.** On the operand's token, at every point from the embedding to after layer 10, the part of
the vector along some circles is taken from another number $a'$:

$$x \leftarrow x - D^\top D\,(x - x_{a'}).$$

The fast swap uses periods 10, 5, 10/3, 2.5 and 2, with $a'$ sharing the tens digit and the carry. The
slow swap uses 100 and 50, with $a'$ sharing the units digit. **Shift** is how far a group moves towards
the real $a' + b$ run (0 unchanged, 1 all the way), and **change** is the size of its move relative to
its clean activation. Medians over prompts, a / b; random: 95th percentile over 20 random swaps for
the shift, median for the change (`rerun/q2_cluster_swaps/`).

| Swap | Group | Shift | Random | Change | Change in the target run |
|---|---|---|---|---|---|
| fast | units | 0.99 / 0.99 | 0.01 | 0.95 / 0.93 | 0.94 / 0.93 |
| fast | tens | 0.65 / 0.67 | 0.14 / 0.16 | 0.29 / 0.28 | 0.37 / 0.34 |
| slow | tens | 0.84 / 0.84 | 0.02 / 0.03 | 0.90 / 0.89 | 1.04 / 1.01 |
| slow | units | 0.61 / 0.62 | 0.03 / 0.04 | 0.27 / 0.26 | 0.36 / 0.32 |

**Answers.** Share of prompts answered with the target sum, a / b:

| Swapped | Target answer |
|---|---|
| fast | 86.4% / 87.8% |
| only 10, 5, 2 | 85.6% / 88.2% |
| slow | 73.2% / 76.7% |
| slow and the line (`rerun/q2_slow_line/`) | 97.6% / 98.5% |
| only the line (`q2_posthoc/`) | 5.6% / 4.9% |
| whole vector, slow pairs (`q2_runs/`) | 99.7% / 98.1% |
| random directions | at most 0.2% |

The slow swap depends on the distance: 94 to 99% when the tens digit changes by up to 3, and at most
14% when it changes by 7 or more. Numbers far apart can lie close together on a circle, and the line
can tell them apart. With the line swapped as well, the target is reached on at least 95% of prompts at
every distance, and the median shift of the tens rises to 0.97 / 0.96.

**Removal.** One part set to its mean over the numbers, a / b (`rerun/q2_posthoc/`):

| Removed | Units wrong | Tens wrong |
|---|---|---|
| fast | 82.8% / 80.8% | 18.7% / 18.3% |
| slow | 0% / 0% | 65.1% / 58.4% |
| slow and the line | 0% / 0% | 88.3% / 83.0% |
| 50 | 0% / 0.3% | 41.9% / 35.4% |
| 100 | 0.1% / 0% | 3.8% / 3.0% |
| 10 | 12.7% / 12.5% | 4.5% / 6.6% |
| 5 | 7.6% / 7.1% | 1.1% / 1.2% |
| 2 | 18.6% / 19.3% | 1.1% / 1.4% |
| 10/3, 2.5 | 0% | 0% |
| random directions | at most 0.1% | at most 0.9% |

**Carry flips.** Swaps to a number with the same tens and the other carry (`rerun/q2_carry/`): with the
fast circles, the tens follow the new sum on 53.1% / 56.4% of prompts; with period 50 as well, on
98.0% / 99.4%. In the first case, "the number nearest to the old sum with the new last digit" predicts
85.8% / 87.8% of the answers (ties left out).

## 8. The answer helix

Held-out R² of the vector at "=" on 2,000 prompts (`output_helix/`), after each layer:

| After layer | Operands | + circles in a + b | + shuffled sum | + lookup of a + b |
|---|---|---|---|---|
| 8 | 0.60 | 0.61 | 0.60 | 0.62 |
| 11 | 0.51 | 0.55 | 0.50 | 0.53 |
| 12 | 0.39 | 0.60 | 0.39 | 0.58 |
| 13 | 0.37 | 0.58 | 0.37 | 0.56 |
| 14 | 0.15 | 0.74 | 0.14 | 0.73 |
| 15 | 0.10 | 0.39 | 0.09 | 0.74 |

**When does the sum appear?** The sum's digits already add 0.07 after layer 8. Over a more detailed
model of the operands, they add at most 0.008 after layers 3 to 11, and 0.19 after layer 12
(`output_helix_control/`). The early gain can reflect the size of the operands; the sum is clear from
layer 12.

**Which pathway writes which circles.** Strength of each circle of the sum after layer 14 with a final
group switched off, relative to the clean run (`output_helix_pathways/`). Random: mean and range over
10 groups of the same size.

| Switched off | T = 2 | T = 5 | T = 10 | T = 50 | T = 100 |
|---|---|---|---|---|---|
| units | 0.00 | 0.00 | 0.00 | 1.35 | 1.17 |
| random, units-sized | 1.01 | 1.05 | 1.03 | 0.58 (0.39 to 0.76) | 0.69 (0.49 to 0.83) |
| tens | 1.09 | 0.87 | 0.76 | 0.00 | 0.02 |
| random, tens-sized | 0.42 (0.05 to 0.69) | 0.43 (0.09 to 0.65) | 0.31 (0.14 to 0.51) | 1.10 | 1.07 |

**Mod 100 features.** Through the unembedding, the layer-15 mod 100 features promote the numbers that
end in their value: ranked first of 100 for 28.5% of them, against 6.5% for unclear features of the
same layer (`mod100_logits/`).

## 9. Subtraction

`sub/`. 5,046 prompts with a >= b, 99.94% correct. Suppression on 1,000 prompts (`sub/q1_analysis/`):

| Switched off | U | M | B |
|---|---|---|---|
| units (276 features) | 50.1% | 0.0% | 15.3% |
| tens (438) | 0.0% | 52.6% (random p95 14.1%) | 0.0% |
| difference (393) | 0.5% | 0.9% | 0.1% |
| sparse (2,509) | 0% | 0% | 0% |

The difference group breaks 11 of the 19 prompts with a = b. Circle swaps (`rerun/sub/q2_swaps/`),
target answer a / b: fast 88.5% / 89.6%, slow 88.4% / 94.6%.

The difference is also a helix (`sub/output_helix/`). Circles in a - b add 0.08 to 0.18 at layers 8 to
10, 0.02 after layer 11, and 0.24 after layer 12. Without the units group its fast circles vanish;
without the tens group T = 50 falls to 0.02 and T = 100 to 0.24 (`sub/output_helix_pathways/`).

## 10. Comparison, max(a, b)

`cmp/`. 9,996 prompts, 98.87% correct; every error is the smaller operand. Suppression on 992 prompts,
share answered with the other operand (`cmp/q1_analysis/`):

| Group | Switched off | Random p95 | Set to its mean |
|---|---|---|---|
| units | 0.4% | 2.9% | 0.7% |
| tens | 22.8% | 1.2% | 7.1% |
| broad, non-dense | 1.5% | 2.8% | 0.9% |
| order | 0.1% | 3.5% | not run |
| answer | 6.8% | not run | not run |

Circles of the larger operand removed (`rerun/cmp/q2_removal/`; random: `cmp/q2_analysis/`):

| Removed | Other operand, a / b | Random, largest of 10 | Wrong digit when still chosen |
|---|---|---|---|
| fast | 76.5% / 81.0% | 20.9% / 14.8% | 69 of 211 |
| slow | 54.4% / 42.5% | 6.7% / 2.6% | 2 of 512 |

Removing the slow circles flips 49 to 80% of the choices when the operands are 5 to 40 apart, and 25
to 29% when they are more than 40 apart. Removing circles of the smaller operand changes at most 1%.

## 11. Limits

- One small base model, one prompt format with four examples, numbers from 0 to 99.
- Most features fit no variable well. The labels depend on thresholds, and only the addition labels
  were reviewed by hand.
- Random groups can contain features of the other pathway, which raises some baselines.
- The helix holds about half of the variance of the operand vectors; the rest was not analysed.
- Interventions act at "=" and on the operand tokens only.
- The path diagrams show one prompt each.
- How the sum is computed from the circles remains open.
