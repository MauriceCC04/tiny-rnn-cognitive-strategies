# Monkey V: first GRU fit on real reversal data (seed 0)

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

## Behavior and phase portrait

The Fig. 1f-style plot shows the two-unit GRU switching choices after the
reward reversal, but more slowly than the animal choices in these 16 blocks.
At 10 trials after reversal, P(choosing the *initially* better action)
was 0.250 observed and 0.433 simulated; at 20 trials it was 0.125 and
0.319. The observed curve is noisy and its block-bootstrap interval is
wide; this is a descriptive gap, not a significance claim. The simulation
starts its hidden state at zero at retained trial 10, samples its own
actions and rewards, and need not trace a teacher-forced prediction of the
recorded animal choices.

The one-unit phase plot shows four distinct action/reward update curves,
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

## Next run: check training convergence

Use the same seed and data to investigate whether training reaches a
validation plateau, and save to a **new output directory**:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey V \
    --output results/monkey-v-long --seed 0 --epochs 2000 --patience 200
python -m unittest discover -s tests -v
```

The CLI saves the best validation checkpoint. Check
`results/monkey-v-long/metrics.json` for each GRU's
`history.best_epoch` and `history.best_validation_nll` before drawing
new conclusions. Then freeze a training budget or stopping rule, run monkey
W and repeated outer splits, and summarize mean held-out NLL with uncertainty
for a more defensible Fig. 1e-style comparison. Raw run outputs and figures
are ignored by Git and remain in the user's `results/` directory.
