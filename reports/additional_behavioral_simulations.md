# Additional behavioral simulations: Bartolo monkeys V and W

These exploratory analyses reuse the previously fitted [one-unit switching
GRU, two-unit GRU, and Q-learning models](../README.md). They test whether
free-running models reproduce **two behavioral summaries** in the held-out
monkey blocks. No model is retrained, and the test splits were inspected
before these checks were chosen. Results are therefore descriptive checks,
not independent validation or an exact replication of the paper's Fig. 1f.

## Simulated task and statistics

Each model begins a 60-trial block with zero state. It samples its own action
and a fresh reward: probability 0.7 for the currently favored option and 0.3
for the other. The favored option and reversal time match the held-out Bartolo
block; its recorded choices and rewards are not fed into the simulation.
Each of the three models generates **200 trajectories per test block**, using
the same random streams within a block. Results are reported separately for
16 blocks from monkey V and 14 from monkey W.

The first plot compares the observed and simulated probability of choosing
the *pre-reversal* favored option from 20 trials before to 20 trials after
reversal. The second compares the proportion of choices that repeat the
previous choice, conditioned separately on whether the previous trial was
rewarded. Reward-conditioned stay is a descriptive association, not a
causal effect of reward. The 95% intervals resample whole held-out blocks
within each session, pairing the models; simulated trajectories are averaged
within block, not treated as new monkeys. They condition on the saved fits
and the single, already inspected split, not variability across model refits.

Saved figures: [reversal comparison](figures/reversal_models.svg) and
[reward-conditioned stay](figures/reward_conditioned_stay.svg). The underlying
aggregate values and intervals are in
[`behavioral_simulations.json`](data/behavioral_simulations.json).

## Main results

| Monkey | Source | Choose **new** favored option, trials +10 to +19 | Stay after **no reward** | Stay after **reward** |
| --- | --- | ---: | ---: | ---: |
| V | Observed | 0.844 | 0.675 | 0.870 |
| V | Q-learning | 0.727 | 0.526 | 0.836 |
| V | 1-unit GRU | 0.714 | 0.626 | 0.856 |
| V | 2-unit GRU | 0.729 | 0.645 | 0.879 |
| W | Observed | 0.721 | 0.759 | 0.874 |
| W | Q-learning | 0.698 | 0.517 | 0.780 |
| W | 1-unit GRU | 0.657 | 0.666 | 0.838 |
| W | 2-unit GRU | 0.679 | 0.682 | 0.834 |

For V, the two-unit GRU's probability of choosing the new favored option at
trials +10 to +19 is 0.115 below the observed value (paired, session-block
bootstrap 95% interval for model minus monkey: **−0.206 to −0.023**).
For W the analogous difference is −0.043, with interval **−0.184 to +0.117**;
these data cannot resolve the sign. On both monkeys, the fitted GRUs reproduce
reward-conditioned repetition more closely than the fitted two-value
Q-learning baseline after unrewarded trials, although they still understate
the observed stay frequency. These summaries show a mismatch that a good
held-out negative log-likelihood alone can conceal.

These numbers belong to this project's simulated 70/30 reward task and its
saved fits, not to the paper's published 190-block group plot. A difference
between a simulated policy and observed behavior could reflect the learned
policy, the simplified task simulation, a small test sample, or a mixture.

## Reproduce from the saved checkpoints

Run from the repository root, with the eight Bartolo MAT files under
`data/bartolo-monkey/`. Place the *existing* V and W result directories
containing `split.json`, `metrics.json`, `gru1.pt`, and `gru2.pt` at the paths
shown below, or replace `--v-run` and `--w-run` with their locations:

```bash
python -m monkey_reversal.behavioral_simulations \
    --data-dir data/bartolo-monkey \
    --v-run results/monkey-v-long --w-run results/monkey-w \
    --output results/behavioral-simulations \
    --rollouts 200 --bootstrap 4000 --seed 2026
```

Outputs: `reversal_models.png` and `reward_conditioned_stay.png` (also SVG
versions), plus `behavioral_simulations.json`. Aggregated data and SVG copies
from the original seed 2026 run are saved under `reports/data/` and
`reports/figures/` for review. The runner validates every block identifier
against the saved splits. A restricted NumPy checkpoint reader permits
running **these simulations** without PyTorch; fitting the models still
requires PyTorch. It only accepts this project's CPU float64 checkpoint
format and should be used with checkpoints produced by this project.

Verification in the analysis environment: the NumPy model reproduced the
previous PyTorch test NLL to less than 3e−16 for both GRUs and both monkeys;
the two-unit GRU's previously saved reversal curves for V and W agreed to
1.2e−16. Eight unit tests passed, with the PyTorch-dependent training
alignment check skipped where PyTorch was unavailable.

## Sources

- Li Ji-An, Marcus K. Benna and Marcelo G. Mattar, *Discovering cognitive
  strategies with tiny recurrent neural networks*, Nature 644 (2025),
  [doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4),
  Fig. 1f and Methods (inspiration for reversal summary and recurrent model).
- Bartolo and Averbeck, [Mendeley Data,
  doi:10.17632/p7ft2bvphx.1](https://doi.org/10.17632/p7ft2bvphx.1)
  (original observed choices, outcomes, and reversal markers).
- Authors' [`BartoloMonkeyDataset.py`](https://github.com/jil095/tinyRNN/blob/main/datasets/BartoloMonkeyDataset.py)
  (preprocessing reference). All simulation and visualization code here is
  independently written for this project; author checkpoints and figures are
  not reused.
