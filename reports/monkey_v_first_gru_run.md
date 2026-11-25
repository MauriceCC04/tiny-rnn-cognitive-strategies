# Monkey V: first and longer GRU fits on real reversal data (seed 0)

## Run and provenance

The user ran the implementation in this repository on the four Bartolo monkey V
sessions and supplied `results/monkey-v/` as a ZIP. The numbers below come
from that run's `metrics.json`, `split.json`, and `reversal_curve.json`;
they are results of **this implementation**, not numbers copied from the paper.

Source: Li Ji-An et al., *Discovering cognitive strategies with tiny recurrent
neural networks*, Nature 644 (2025), Fig. 1e,f and Fig. 3c,
[doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4).
Behavioral data: Bartolo and Averbeck,
[Mendeley Data v1](https://doi.org/10.17632/p7ft2bvphx.1).

Run settings: one within-session 70/15/15 split, seed 0, retaining zero-based
trials 10–69 in each of 96 complete blocks; 64 train, 16 validation, and
16 held-out test blocks (960 test choices). Both GRUs used the same split as
the Q-learning baseline. GRU training used at most 400 epochs with patience 60.
For the Fig. 1f-style curve, the two-unit GRU generated 200 independent
70/30-reward rollouts per held-out block. Animal choices and rewards were
**not** supplied during these rollouts.

## Held-out results

| Model | Hidden units / fitted parameters | Test NLL per choice ↓ | Test accuracy |
| --- | ---: | ---: | ---: |
| Two-value Q-learning | 2 values / 3 parameters | 0.4242 | 0.8083 |
| Switching GRU | 1 unit / 40 parameters | 0.3926 | 0.8073 |
| Vanilla GRU | 2 units / 48 parameters | 0.3661 | 0.8177 |

On this **single split**, both GRUs assigned higher likelihood to the held-out
choices than Q-learning: the one-unit and two-unit differences are 0.0316
and 0.0581 NLL per choice. Accuracy changed little; the primary result is
likelihood, not a large gain in the fraction of choices guessed correctly.

The best validation epoch was **400/400 for both GRUs**. Validation NLL was
still declining: 0.3274 to 0.3216 for one unit and 0.3232 to 0.3124 for
two units, comparing epochs 300 and 400. The model selection procedure hit
the training limit before finding a validation plateau. These numbers are
therefore provisional fits, and more training is justified by the
validation-only diagnostic.

## Longer fit: 2,000-epoch cap and patience 200

After reviewing the *validation* curves, the user ran the same implementation
with `--epochs 2000 --patience 200` and supplied `monkey-v-long.zip`.
The `split.json` files from the two runs are byte-for-byte identical; the
Q-learning parameters and scores are also identical. The comparison below
therefore changes the GRU training duration, not the animal data or split.

| Model | First test NLL | Longer test NLL | Longer test accuracy | Longer best validation epoch |
| --- | ---: | ---: | ---: | ---: |
| Two-value Q-learning | 0.4242 | 0.4242 | 0.8083 | — |
| One-unit switching GRU | 0.3926 | **0.3790** | 0.8094 | 2000/2000 |
| Two-unit vanilla GRU | 0.3661 | **0.3550** | 0.8156 | 1483/1683 |

The longer one-unit and two-unit fits improved test NLL on this same split
by 0.0136 and 0.0112 per choice relative to the first fits. The two-unit
GRU is now 0.0692 NLL per choice below Q-learning. Choice accuracy remains
similar across models.

The two-unit validation NLL reached 0.299014 at epoch 1483 and training
stopped after 200 epochs without sufficient improvement, at epoch 1683.
The one-unit model's best validation NLL was 0.313509 at the 2000-epoch
limit, but changed by only 0.000021 between epochs 1900 and 2000. Thus
the two-unit fit reached the configured early-stopping condition; the
one-unit fit nearly flattened but did **not** satisfy that rule.

The longer two-unit free-running simulation more closely matches the
observed pre-reversal choice rate: at reversal, 0.807 simulated versus
0.812 observed. After reversal, the initially better action is chosen at
trial +10 with probability 0.346 simulated versus 0.250 observed, and
at trial +20 with probability 0.228 versus 0.125. This reduces the
descriptive gaps from the first run (0.433 and 0.319 simulated), without
removing them. With 16 test blocks and one seed, no mechanism or statistical
claim follows from those differences. The longer one-unit phase portrait
retains distinct, preference-dependent curves for the four outcomes.

Both runs **use the same previously inspected test blocks**. The longer
training was motivated by the validation curves, but its test metrics
are still exploratory: comparing these fits must not be presented as
an independent replication or a fresh test of model superiority.

## Behavior and phase portrait

In the initial 400-epoch Fig. 1f-style plot, the two-unit GRU switched choices
after the reward reversal more slowly than the animal in these 16 blocks.
At 10 trials after reversal, P(choosing the *initially* better action)
was 0.250 observed and 0.433 simulated; at 20 trials it was 0.125 and
0.319. The observed curve is noisy and its block-bootstrap interval is
wide; this is a descriptive gap, not a significance claim. The simulation
starts its hidden state at zero at retained trial 10, samples its own
actions and rewards, and need not trace a teacher-forced prediction of the
recorded animal choices.

The initial one-unit phase plot shows four distinct action/reward update curves,
with effects that depend on the current choice preference. This is
qualitatively reminiscent of Fig. 3c, but these curves alone do not establish
that the monkey used the same internal learning mechanism or that this
single fitted model reproduces the paper's group-level result.

The paper's Fig. 1e uses two monkeys and nested cross-validation over ten
outer rounds; Fig. 1f aggregates 190 blocks from two monkeys. The present
single-monkey, single-split numbers and 16-block behavior plot should **not**
be compared with their reported means or uncertainty as if they were
equivalent. The test split has now been inspected; changing training based on
this run should be treated as exploratory. A later confirmatory comparison
needs a frozen fitting protocol and fresh outer test folds.

## Reproduction commands and next independent check

The first run used the default training cap of 400 epochs:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey V \
    --output results/monkey-v --seed 0
```

The longer run used:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey V \
    --output results/monkey-v-long --seed 0 --epochs 2000 --patience 200
```

For a subject-level follow-up, the available monkey W sessions were run
using the longer settings selected before seeing monkey W test results:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey W \
    --output results/monkey-w --seed 0 --epochs 2000 --patience 200
```

Monkey W's Q-learning and GRU test NLL, validation history, and reversal
simulation are documented in [the monkey W report](monkey_w_first_gru_run.md).
A later multi-split or nested cross-validation evaluation on both monkeys
can supply uncertainty for a stronger Fig. 1e-style comparison. Keep the
originally inspected monkey V split labelled exploratory. Raw run outputs
and figures are ignored by Git and remain in the user's `results/` directory.
