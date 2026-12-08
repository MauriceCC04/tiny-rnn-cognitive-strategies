> **Historical note (superseded).** This records the very first single-split Q-learning run, before the GRUs were trained and before nested cross-validation. Its numbers are not the project's results: see [`reproduction.md`](reproduction.md) and `results/figures/summary.md`. The `results/monkey-v-baseline` directory it mentions was never committed.

# First real-data check: monkey V

Command, run with the project's dependencies available:

```bash
python -m monkey_reversal --data-dir data/bartolo-monkey --monkey V \
    --models q --output results/monkey-v-baseline --seed 0
```

- Data: Bartolo and Averbeck Mendeley Data v1, the four monkey V MAT sessions;
  the loader identified 96 completed blocks of 80 original trials, retaining
  trials 10–69 from each. Session W was also loadable (94 blocks).
- One seeded split within each session: 64 training, 16 validation, 16 test
  blocks, or 3,840 / 960 / 960 retained choices.
- Two-value Q-learning baseline (Methods Eq. 8): fitted alpha = 0.42535,
  inverse temperature beta = 3.29517, action-0 logit bias = -0.09128.
- Mean negative log-likelihood per choice: **0.4512 train, 0.3461 validation,
  0.4242 test**. Test choice accuracy: **0.8083**.
- A free-running 70/30 reward simulation of this fitted baseline, evaluated
  at the 16 test blocks' programmed reversals, generated
  `results/monkey-v-baseline/figures/reversal_behavior.png`. Its empirical
  trace is noisy because there are only 16 held-out blocks; its simulation
  and observed traces are not expected to coincide exactly.

These are results from **this implementation and this single split**, not
the paper's reported model comparison, its uncertainty estimates, or evidence
of an RNN improvement. The GRU has not yet been run in the coding runtime
because PyTorch is unavailable there. Re-run with the default `--models`
argument in a Python environment with the declared dependencies to obtain
the GRU checkpoints, one-unit phase plot, and model comparison.
