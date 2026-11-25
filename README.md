# Monkey reversal learning: first reproduction milestone

This project implements a focused subset of Li Ji-An, Marcus K. Benna and
Marcelo G. Mattar, *Discovering cognitive strategies with tiny recurrent neural
networks*, Nature 644, 993–1001 (2025),
[doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4).
The model predicts an individual monkey's next choice from preceding choices
and rewards. It is **not** trained to maximize rewards.

## Data and setup

The Bartolo and Averbeck dataset is available at
[Mendeley Data, version 1](https://doi.org/10.17632/p7ft2bvphx.1). This
repository contains the original MAT sessions in `data/bartolo-monkey/`.
They contain neural data too, but this implementation reads **only the Y
behavioral matrix**. To reproduce the source paper's preprocessing, it takes
completed 80-trial blocks with IDs 1–24; uses column 0 (chosen image) for
object blocks and column 1 (chosen location) for location blocks; uses column 2
for reward; and keeps zero-based trials 10 through 69. The choice and reward
must be encoded as 0 or 1. Each retained block starts with zero hidden state.

```bash
python -m venv .venv
# Activate .venv with your shell's activation command.
python -m pip install -e .
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey V \
    --output results/monkey-v --seed 0
```

The run fits one two-value Q-learning baseline, a one-unit **switching GRU**
(four possible action/reward inputs select recurrent weights), and a two-unit
vanilla GRU. `python -m monkey_reversal --help` lists settings. The trial-
averaged negative log-likelihood (NLL) is measured on held-out blocks, and
the phase portrait plots logit change after each of four possible inputs.
Output includes `split.json`, `metrics.json`, `reversal_curve.json`, saved GRU
checkpoints, and three PNG figures under `results/monkey-v/`.
Results are ignored by Git.

To check the software before using actual data:

```bash
python -m monkey_reversal --demo --output results/demo
python -m unittest discover -s tests -v
```

`--demo` generates **synthetic** choices from a Q-learning agent in a reversal
task. Its scores and figures are a software check, **not a reproduction of the
paper's animal results**. Use `--models q` to run only the baseline.

## Models and evaluation

At retained trial `t`, a zero-initialized hidden state predicts the action:

```text
previous action + previous state (= action) + previous reward
  -> GRU memory h[t] -> linear readout -> two choice scores -> softmax
```

Only observations through `t-1` can affect prediction at `t`. The GRU is fit
by cross-entropy (mean NLL per choice); Q-learning is fit by maximum
likelihood. Both use the **same** whole-block train/validation/test split.
Training may use training data and validation for early stopping/model
selection; the test split is evaluated after fitting. The one-unit switching
GRU follows Methods Eq. (2); the two-unit vanilla GRU follows Eq. (1); the
two-value Q-learning update follows Eq. (8). The selected GRU has more fitted
parameters than its number of changing hidden variables.

This first milestone uses **one** seeded 70/15/15 block split within each
session, rather than the paper's ten-round nested cross-validation. The NLL
bar chart is a reduced analogue of Fig. 1e, not the paper's group mean or
uncertainty estimate. The one-unit phase portrait is a reduced analogue of
Fig. 3c; inspect its shape before attributing any specific mechanism to the
monkey. The reversal plot is a reduced analogue of Fig. 1f: the fitted GRU
(or Q-learning, when run alone) chooses freely in a simulated 70/30 reward
task with held-out blocks' reversal times. Animal data are shown beside the
simulation, and the shaded intervals bootstrap over held-out blocks. Neither
animal choices nor outcomes are fed to the simulated policy. Both monkeys'
fits are documented below; full nested validation and the paper's published
uncertainty estimates remain outside this reduced reproduction.

The initial Q-learning check is recorded in
[`reports/first_baseline.md`](reports/first_baseline.md). The first real-data
GRU comparisons for both monkeys, including the longer V fit, simulation
results, and evaluation limits, are in
[`reports/monkey_v_first_gru_run.md`](reports/monkey_v_first_gru_run.md) and
[`reports/monkey_w_first_gru_run.md`](reports/monkey_w_first_gru_run.md).

The paired interval comparison is recorded in
[`reports/paired_bootstrap_analysis.md`](reports/paired_bootstrap_analysis.md).
A timed 20-minute talk plan with speaking prompts and likely questions is in
[`reports/presentation_outline.md`](reports/presentation_outline.md).

## Two-monkey comparison with paired block intervals

With both fitted runs available, score their **saved checkpoints** on the
original held-out blocks, and calculate paired 95% bootstrap intervals. The
command does not train or change any fitted model:

```bash
python -m monkey_reversal.paired_eval --data-dir data/bartolo-monkey \
    --v-run results/monkey-v-long --w-run results/monkey-w \
    --output results/monkey-comparison --draws 10000 --seed 2026
```

It checks saved block identities and confirms that checkpoint scores match
`metrics.json`. It writes `paired_bootstrap.json` with mean test NLL,
intervals, and paired differences (`Q-learning NLL - GRU NLL`) for **each
monkey separately**. Positive paired differences favor the GRU. The plot
`figures/heldout_two_monkeys_ci.png` gives a reduced Fig. 1e-style overview.

The bootstrap resamples whole test blocks within each session using the
same selected blocks for all three models. Its intervals describe block
variation **conditional on the fixed fitted models and the already inspected
single split**. They do not reflect the variation from refitting on new
train/test splits or reproduce the paper's ten-round nested cross-validation.
This comparison is exploratory; do not use its test results to adjust the
fitting settings and then present the same held-out blocks as fresh evidence.

## Additional free-running behavioral simulations

With the existing fitted models and results from both monkeys available, run
the Q-learning, one-unit GRU, and two-unit GRU policies in the same simulated
reversal blocks and compare them to observed reversal adaptation and
reward-conditioned choice repetition:

```bash
python -m monkey_reversal.behavioral_simulations \
    --data-dir data/bartolo-monkey \
    --v-run results/monkey-v-long --w-run results/monkey-w \
    --output results/behavioral-simulations \
    --rollouts 200 --bootstrap 4000 --seed 2026
```

The report [Additional behavioral simulations](reports/additional_behavioral_simulations.md)
explains the results, the conditional block-bootstrap intervals, and their
limits. The script uses saved checkpoints; it does not fit new models or need
PyTorch at simulation time.

## Nested cross-validation on your own machine

The reproducible next step evaluates both monkeys with whole-block nested
cross-validation. By default, five outer folds each contain two inner folds;
each held-out block is scored exactly once. Completed outer folds can be
resumed. Start by checking the plan and running one V outer fold:

```bash
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey V --output results/nested-v --plan-only
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey V --output results/nested-v --limit-outer 1
```

Continue V without `--limit-outer`, then use `--monkey W --output
results/nested-w`. The protocol, interpretation, commands, and differences
from the paper's ten-fold evaluation are in
[the nested CV guide](reports/nested_cv_protocol.md).

## Verified two-monkey nested-CV results

The owner-supplied completed V and W runs were checked against the source
trials and each saved fold's model parameters. See the
[results review](reports/nested_cv_results_review.md) and its
[combined figure](reports/figures/nested_cv_two_monkeys.svg).
The two-unit GRU has the lowest held-out NLL for both monkeys, but its lead
over one unit is small and one-unit training often reaches the epoch cap.

## Provenance

The implementation here is written for this project. Its MAT column mapping,
filtering, and block truncation follow the authors'
[`BartoloMonkeyDataset.py`](https://github.com/jil095/tinyRNN/blob/main/datasets/BartoloMonkeyDataset.py),
and the architecture choices follow the paper's Methods and the authors'
[`exp_monkeyV_minimal.py`](https://github.com/jil095/tinyRNN/blob/main/training_experiments/exp_monkeyV_minimal.py).
The author repository uses nested cross-validation for the full result; no
trained weights or figure files from it are copied here. Cite the paper and
Bartolo and Averbeck's dataset when showing results.
