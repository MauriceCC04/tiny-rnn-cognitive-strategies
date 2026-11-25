# Rerunnable whole-block nested cross-validation

The first V/W results used one inspected train/validation/test split. This
command uses **every block exactly once as outer test data**, without using
that block to choose a training epoch, initial seed, or L1 setting. It fits
the same three project models: two-value Q-learning, a one-unit switching
GRU, and a two-unit vanilla GRU. The GRUs still predict the recorded next
choice from past observed choices and rewards; this step measures prediction,
not a free-running decision simulation.

## Run on your computer

From the repository root, activate the Python environment used for your
previous fits, then install current project code if needed:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The eight Bartolo MAT files must be in `data/bartolo-monkey/`. Generate and
inspect both plans first; this step does not need PyTorch:

```bash
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey V --output results/nested-v --plan-only
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey W --output results/nested-w --plan-only
```

**First run one V outer fold to gauge time** on your Mac:

```bash
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey V --output results/nested-v --limit-outer 1
```

Then resume V and run W:

```bash
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey V --output results/nested-v
python -m monkey_reversal.nested_cv --data-dir data/bartolo-monkey \
    --monkey W --output results/nested-w
```

You may stop at any time and rerun the same command: every **completed outer
fold** is saved in `fold_XX/fold.json`, while `progress.json` tracks partial
runs. `summary.json` and `crossval_nll.png` are written only when all outer
folds complete. The run checks the saved fold plan and a SHA-256 fingerprint
of the source behavior before resuming. Use a new output directory for
different settings or source data.

## How this calculation works

The default is **five outer folds and two inner folds**, using session-
balanced complete 60-trial blocks, one GRU initialization, one prespecified
L1 strength (1e-5), a 2,000-epoch cap, and patience of 200 epochs. Per
monkey, this requests up to **35 model fits**: 5 Q-learning fits, 20 GRU
inner fits, and 10 GRU final fits. Duration depends on your CPU and where
early stopping occurs. The first completed fold's elapsed time is printed.

For each outer round:

1. Put one fold of whole blocks aside as test. Neither candidate selection
   nor final fitting uses those blocks.
2. In the remaining data, train each GRU with each inner validation fold.
   Inner validation NLL selects an L1 value and random seed; the average
   best-epoch count determines how long the final fit should train.
3. Refit that GRU on **all non-test blocks** for the chosen number of epochs;
   score each outer test block once. Fit Q-learning on the same non-test
   blocks, choosing numerical restarts by training likelihood only.
4. After all outer rounds, pool per-block test NLLs to calculate each model's
   trial-weighted mean. Error bars show s.e.m. across outer rounds. The
   session-stratified paired block intervals in `summary.json` condition on
   these folds and their fitted models.

The authors' published result used **ten outer and nine inner folds** and
searched additional hyperparameters/initializations (Ji-An et al., Methods,
Fig. 1c/e). Thus the default here is a practical nested evaluation of this
project's three models, not an exact recreation of their cross-validation
or their broader baseline comparison. For larger runs, `--inner-folds 4
--seeds 2 --l1 1e-5 1e-4` adds candidate fits; choose those settings **before
looking at new outer-test results**, and use a fresh `--output` path.

## Verification and what to send back

The fold builder was checked on all 96 V and 94 W blocks: each appears in one
outer test fold, with no test block used in either inner split. A baseline-
only real-data run confirmed that partial folds can resume and produce a
summary. Local tests passed without PyTorch; the full GRU run must be
executed in your environment. Share **both** `summary.json` files and
`crossval_nll.png` figures, plus the console lines that report any fit whose
best epoch reaches the 2,000-epoch cap. This will let us compare the new
cross-validated figures with the initial exploratory split and decide what
belongs in the 20-minute presentation.

## Sources

- Li Ji-An, Marcus K. Benna and Marcelo G. Mattar, *Discovering cognitive
  strategies with tiny recurrent neural networks*, Nature 644 (2025),
  [doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4),
  Methods (nested cross-validation) and Fig. 1c/e.
- [Bartolo and Averbeck monkey dataset, Mendeley Data](https://doi.org/10.17632/p7ft2bvphx.1)
  (original behavioral trials).
