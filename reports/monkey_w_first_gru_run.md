# Monkey W: real-data GRU comparison (seed 0)

This report records the user's `monkey-w.zip` run of the same code and
settings selected after inspecting monkey V. The data are the four monkey W
sessions from [Bartolo and Averbeck, Mendeley Data v1](https://doi.org/10.17632/p7ft2bvphx.1).
The related paper is Li Ji-An et al.,
[doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4),
especially Fig. 1e,f and Fig. 3c.

Command used:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey W \
    --output results/monkey-w --seed 0 --epochs 2000 --patience 200
```

The `split.json` file records 94 complete blocks, retaining 60 trials in
each: 66 training blocks, 14 validation blocks, and 14 held-out test blocks
(840 test choices). The split groups entire blocks within each of the four
sessions; it is one seeded split, not nested cross-validation. The model
uses observed previous choices and rewards for next-choice prediction and
generates its own choices and rewards during the separate reversal simulation.

## Held-out prediction

| Model | Monkey V test NLL | Monkey W test NLL ↓ | Monkey W test accuracy |
| --- | ---: | ---: | ---: |
| Two-value Q-learning | 0.4242 | 0.5260 | 0.7476 |
| One-unit switching GRU | 0.3790 | 0.4137 | 0.8131 |
| Two-unit vanilla GRU | 0.3550 | **0.4025** | 0.8048 |

Monkey V scores are from the previously supplied longer fit with the same
`--epochs 2000 --patience 200` settings. The two-unit GRU has the lowest
held-out NLL **within each monkey's single split**. For monkey W, its NLL
is 0.1235 per choice below Q-learning; the one-unit GRU is 0.1122 below
Q-learning. Monkey W's one-unit GRU has slightly higher choice accuracy
than its two-unit GRU, illustrating why accuracy and likelihood should be
reported separately. Across monkeys, absolute NLL values need not match:
the individuals' choices and trial splits differ.

Both W GRUs ran to the **2000-epoch cap**. The one-unit model reached its
best validation NLL of 0.484754 at epoch 2000; it was still improving by
0.000739 over the final 100 epochs. The two-unit model's best validation
NLL was 0.457368 at epoch 1808, but the cap arrived 192 epochs later,
before the 200-epoch early-stopping criterion was met. Its validation
NLL at epoch 2000 was 0.457406. These are the preselected fits; extending
training now after viewing the W test scores would be an exploratory change.

## Reversal simulation and dynamics

The free-running two-unit GRU shows decreasing preference for the initially
better action after the reward reversal. At trial +10, its simulated
probability is 0.392 versus 0.214 in the 14-block observed curve; at +20,
it is 0.272 versus 0.357 observed. The observed choices fluctuate strongly
across adjacent offsets, and the block-bootstrap bands are wide. The plot
shows a qualitative reversal response, not an exact reproduction of the
published mean curve or a claim that either agent matches at each offset.
The one-unit phase portrait shows distinct action/reward-dependent update
curves; interpreting a specific cognitive strategy requires more than this
single fitted network.

The paper's Fig. 1e uses nested cross-validation over ten outer rounds and
both monkeys, and Fig. 1f reports 190 blocks across both monkeys. These
two local single-split comparisons use **30 held-out blocks in total**
(16 V and 14 W). We chose the longer training settings based on monkey V
before evaluating monkey W, providing a useful second-subject check, but
not the paper's uncertainty estimates or a statistical test of superiority.
A later repeated or nested outer-split analysis can estimate stability
across partitions. Keep the W test split untouched by further fitting
decisions if presenting it as the independent subject-level check.

The raw output and all three PNG plots are in `results/monkey-w/` locally
and are ignored by Git. The V convergence history and its limitations are
documented in [the monkey V report](monkey_v_first_gru_run.md).
