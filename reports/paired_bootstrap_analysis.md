# Paired held-out comparison: monkey V and monkey W

**Result provenance.** The user ran `python -m monkey_reversal.paired_eval`
on the saved V and W checkpoints and supplied `paired_bootstrap.json`
and `heldout_two_monkeys_ci.png`. The JSON records 10,000 paired
session-stratified block-bootstrap draws, seed 2026. The reported model means
match the previously supplied `metrics.json` files for V and W. Code:
[`src/monkey_reversal/paired_eval.py`](../src/monkey_reversal/paired_eval.py).

Source data: Bartolo and Averbeck,
[Mendeley Data v1](https://doi.org/10.17632/p7ft2bvphx.1).
Comparison paper: Li Ji-An et al.,
[doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4),
Fig. 1e for performance, Fig. 1f for reversal, and Fig. 3c for dynamics.

## Means and conditional 95% intervals

Mean held-out NLL per choice, with 95% percentile intervals from resampling
the same number of test blocks within each session:

| Monkey | Test blocks | Q-learning | One-unit GRU | Two-unit GRU |
| --- | ---: | ---: | ---: | ---: |
| V | 16 (960 choices) | 0.4242 [0.3287, 0.5193] | 0.3790 [0.2778, 0.4826] | **0.3550** [0.2574, 0.4545] |
| W | 14 (840 choices) | 0.5260 [0.4476, 0.6080] | 0.4137 [0.3341, 0.4941] | **0.4025** [0.3168, 0.4882] |

Positive paired differences below mean *Q-learning NLL minus GRU NLL*,
using the same sampled blocks for both models in every bootstrap draw:

| Monkey | Q-learning minus one-unit GRU | Q-learning minus two-unit GRU |
| --- | ---: | ---: |
| V | 0.0453 [0.0197, 0.0728] | 0.0692 [0.0500, 0.0912] |
| W | 0.1122 [0.0777, 0.1471] | 0.1235 [0.0887, 0.1568] |

The paired difference intervals lie above zero in these sampled blocks.
The model-mean intervals in the figure can overlap because they include
block-to-block variation shared across the three fits. **No paired interval
for two-unit minus one-unit GRU was computed**; the ordering of their point
estimates alone does not settle that comparison.

These intervals condition on the **fixed saved models and the one previously
inspected test split per monkey**. They do not capture uncertainty from
refitting on different training blocks, using different random seeds or
subjects, or tuning the training protocol. They are exploratory descriptive
intervals, not the paper's Fig. 1e s.e.m. across ten nested CV outer rounds.
The reproduction compares only one Q-learning baseline with two GRU sizes;
it cannot establish the paper's broader claim of superiority over the
other classical models. The 2-unit W fit still ended at the 2000-epoch
budget 192 epochs after its best validation epoch, and the W 1-unit fit
was still improving at that budget.

The PNG produced by this analysis is local at
`results/monkey-comparison/figures/heldout_two_monkeys_ci.png`. The figure
is a **reduced analogue** of published Fig. 1e. The V and W reversal curves
and one-unit phase portraits are in their separate `results/` directories;
do not label them direct copies of the published panels. For the full
per-monkey run details, see [V](monkey_v_first_gru_run.md) and
[W](monkey_w_first_gru_run.md).

## Appropriate presentation claim

"In our one-split analysis, both tiny GRUs assigned higher likelihood to
held-out choices than a fitted Q-learning baseline for each monkey. The
paired block-bootstrap intervals for those differences are positive
conditional on our fixed fits. The original paper used a much stronger
nested cross-validation comparison against additional cognitive models."
