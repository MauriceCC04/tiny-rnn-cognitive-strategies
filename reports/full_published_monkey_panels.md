# Toward a numerical reproduction of published monkey panels

Target: Li Ji-An, Benna & Mattar (2025), Nature, Fig. **1e (left), 1f (left),
and 3c**. This is a separate project from the completed five-outer/two-inner
fold comparison. The Fig. 1f *procedure* has now been run with two locally
refitted GRUs. All 40 points of its GRU curve match the **published PDF's
vector plot** within 0.000023 probability; see the
[numerical review](paper_fig1f_author_run_review.md). The unpublished raw
figure arrays and original checkpoint weights are not available for a
bit-for-bit identity check.

## Critical protocol corrections

| Panel | What the published analysis actually requires |
| --- | --- |
| Fig. 1e left | Group mean over both Bartolo monkeys; the original 10 outer × 9 inner folds, 3 seeds and L1 search, d=1 switching GRU and d=2,3,4,5,10,20 vanilla GRUs, plus the cognitive model variants. Plot the authors' train/validation-selected test NLL with their error-bar convention. Our existing 5×2-fold, 3-model chart is not this panel. |
| Fig. 1f left | 190 blocks pooled across V and W. The paper code replays **recorded** action/reward histories into particular fitted two-unit vanilla GRUs with **diagonal readout** and L1=0.0001, then aligns their output probabilities around reversal. Its curve is *not* the free-running 200-rollout simulation currently in our slides. |
| Fig. 3c | The one-unit switching GRU's logit-change portrait, using the authors' original plotting/score pipeline. The V outer-fold 1, inner-fold 4, seed-0 candidate now matches the published colour-trajectory raster to within one pixel for 99.3% four-colour F1. This is a rendered-panel numerical match; bitwise checkpoint identity remains unverified. See the [Fig. 3c review](paper_fig3c_author_run_review.md). |

Sources: [paper, Methods and captions](https://doi.org/10.1038/s41586-025-09142-4);
[authors' pinned repository](https://github.com/jil095/tinyRNN/tree/a8fc159a2b2d451be6756ae244b29b7d991aac1f);
[full V training configuration](https://github.com/jil095/tinyRNN/blob/a8fc159a2b2d451be6756ae244b29b7d991aac1f/training_experiments/exp_monkeyV.py);
[Fig. 1f plotting calculation and specific checkpoint paths](https://github.com/jil095/tinyRNN/blob/a8fc159a2b2d451be6756ae244b29b7d991aac1f/analyzing_experiments/ana_monkey.py);
[original analysis and plotting](https://github.com/jil095/tinyRNN/blob/a8fc159a2b2d451be6756ae244b29b7d991aac1f/plotting_experiments/plotting_monkey.py).
The scripts below *call* the authors' own training, scoring, selection and
plotting functions. The Fig. 1f statistics converter is an independent
implementation of the original `analyze_reversal_alignment` procedure. For
the Fig. 1f models, we select the **two author-specified folds** directly
using the author's ten-outer/nine-inner split indices and original trainer;
this skips the other 538 fits that contribute no model scores to this panel.

## The observed half of Fig. 1f and the locally refitted GRU trace

The actual eight Bartolo MAT sessions contain 96 complete V blocks and 94 W
blocks. Running

```bash
python -m monkey_reversal.paper_fig1f \
  --data-dir data/bartolo-monkey --output results/paper-fig1f-observed
```

generates the observed 40-point trace for **all 190 blocks**, a 95% pointwise
normal-approximation interval identical to the authors' formula (1.96 ×
population SD / √190), and CSV/JSON. We tested session order and alignment on
the actual MAT files. The authors' code orients each block from observed
before/after choice frequencies, not from the task's reward marker: these
rules disagree on 11/190 blocks. The earlier MAT-only JSON remains labelled
"observed-only". A later Mac run trained both selected folds and produced
the full locally refitted trace; see the [verified comparison](paper_fig1f_author_run_review.md).

## Set up the original code on a Mac

Run this setup **before** any `train_author_fig1f_selected.py`,
`export_author_fig1f_scores.py`, `recreate_author_fig1f.py`, or cognitive
Fig. 1e training commands.
Run from the root of this project. The author repository **must** be cloned
as `../tinyRNN`: its `goto_root_dir.py` requires that exact directory name.
Use Python 3.10 if possible (the authors' dependencies include pandas 1.5.3
and joblib 1.2.0). The original repo does not supply a complete lockfile.

```bash
git clone https://github.com/jil095/tinyRNN.git ../tinyRNN
git -C ../tinyRNN checkout a8fc159a2b2d451be6756ae244b29b7d991aac1f
python3.10 -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install 'numpy<2' 'scipy<2' 'pandas==1.5.3' \
  'joblib==1.2.0' torch scikit-learn statsmodels matplotlib \
  adjustText sigfig seaborn tqdm PyYAML
python -m pip install -e .
python scripts/configure_author_checkout.py \
  --author ../tinyRNN --data data/bartolo-monkey \
  --outputs results/paper-author-runs
python -m pip freeze > results/paper-author-runs/requirements-resolved.txt
```

The configure step checks all eight files and the author commit. It replaces
the **local clone's** Windows-only data/output paths, extends the authors'
pickle-path loader to macOS (which otherwise raises `NotImplementedError`
when resuming a saved model), and corrects one inference line: the authors'
score loader otherwise forces CUDA even on a Mac without CUDA. It also
replaces the abstract `np.integer` type with the concrete `np.int64` in the
authors' JIT compiled cognitive likelihood check: NumPy 2 rejects treating
`np.integer` as a dtype, and the Bartolo loader explicitly stores choices
as `int64`. These idempotent portability changes leave the model and
training mathematics for this dataset unchanged. `git -C ../tinyRNN diff`
shows exactly these local edits. Keep
`results/paper-author-runs` on a disk with ample space; all model fits and
their summaries are saved there.

If an earlier Fig. 1e run stopped with `set_os_path_auto: NotImplementedError`
on a Mac, update this branch, **rerun the same configure command above**, and
rerun the original grid command. The authors' trainer detects previously
saved `temp_summary.pkl`, `outerfold*_summary.pkl`, and
`allfold_summary.pkl` and resumes them; you do not need to delete any
checkpoints. The PyTorch Python 3.14 `FutureWarning` is distinct from this
path-loader error and need not be treated as the cause of that traceback.

If the cognitive Fig. 1e grid instead stops in Numba with
`Converting 'np.integer' or 'np.signedinteger' to a dtype is not allowed`,
update this project branch, rerun the `configure_author_checkout.py` command
above, and rerun the full grid command. The fix is restricted to the local
author checkout's `agents/RTS_RL_agents_v1/core.py`; previously saved RNN
fits are unaffected and the trainer resumes. Confirm the change with
`git -C ../tinyRNN diff -- agents/RTS_RL_agents_v1/core.py`.
Before a long run, compile the cognitive likelihood once to check the fix:

```bash
python - <<'PY'
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path('../tinyRNN').resolve()))
from agents.RTS_RL_agents_v1.core import _compute_loglik
assert np.isclose(_compute_loglik(np.array([0.4, 0.6]), np.int64(1)), np.log(0.6))
print('Cognitive likelihood JIT check passed')
PY
```

First run a small installation check; its `_smoke` output is kept separate
from the published-protocol output:

```bash
python scripts/run_author_monkey_grid.py \
  --author ../tinyRNN --monkey V --family fig1f_diagonal_gru --smoke --run
```

The full Fig. 1e grid has **29 model configurations × 10 outer folds × 9 inner
folds × 3 seeds = 7,830 training fits per monkey** (15,660 for both). Running
the entire separate Fig. 1f diagonal-readout grid would add 540 fits; the
published Fig. 1f trace uses only **two** of these. The full Fig. 1e grid is a
substantial CPU job on a Mac. The script first prints counts without running:

```bash
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V
```

## Run in stages; all outputs resume under the same paths

Train the Fig. 1f **selected folds** first (one fit per monkey), then the full
Fig. 1e grid when compute time permits. The authors' trainer saves
`temp_summary.pkl` for each individual fit and skips it on rerun; its full
grid also skips finished outer folds/configurations. Mac CPU runs may take
many hours or days; use the smoke run to estimate time rather than assuming
a duration.

```bash
python scripts/train_author_fig1f_selected.py --author ../tinyRNN --run &&
python scripts/export_author_fig1f_scores.py --author ../tinyRNN &&
python scripts/recreate_author_fig1f.py --data data/bartolo-monkey \
  --outputs results/paper-author-runs --figure-dir results/paper-fig1f-author
```

The resulting CSV has 40 rows, including both the observed and original-code
GRU choice probabilities. To verify every fit in the Fig. 1f model grid as
well, run `run_author_monkey_grid.py --family fig1f_diagonal_gru` for V and W;
the selected model fits will be reused. `--scores-v/--scores-w` can
alternatively be passed directly to `python -m monkey_reversal.paper_fig1f`.

### Stage the Fig. 1e grid on a Mac

The two successful Fig. 1f fits are useful, but a one-unit switching GRU
and a twenty-unit vanilla GRU can take different times. First time **one
real Fig. 1e fold** at the authors' full settings. It is saved under its
final model path and reused when that whole configuration runs. `--run` is
required; without it these are dry runs:

```bash
python scripts/train_author_fig1e_pilot.py --author ../tinyRNN --monkey V --run
python scripts/train_author_fig1e_pilot.py --author ../tinyRNN --monkey V \
  --rnn-type GRU --hidden-dim 20 --l1-weight 0.0001 --run
```

Each prints its elapsed time. This is a **timing sample**, not an estimate
of test performance and not an equivalent to Fig. 1e's 10 × 9 × 3 grid.
If a pilot already exists, choose a different `--inner` index; the authors'
trainer deliberately skips a finished fold.

Next, complete the **three L1 configurations of one-unit switching GRU**
for monkey V. This is 810 original fold/seed fits, including the timed
pilot. The authors' trainer resumes individual saved folds if interrupted.
Once all three configurations complete, Fig. 3c's ten original-selected
one-unit candidates can be drawn without waiting for all other models:

```bash
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V \
  --family fig1e_rnn --rnn-type SGRU --hidden-dim 1 --run
MPLBACKEND=Agg python scripts/collect_author_fig3c_candidates.py \
  --author ../tinyRNN --monkey V
```

The three L1 model paths are the *same paths* required by the full Fig. 1e
run. Other settings can be run in stages, e.g. `--rnn-type GRU --hidden-dim 2`
or `--family fig1e_cognitive --cog-type MB1`. A partial model set is **not**
Fig. 1e; run the complete RNN and cognitive grid for both monkeys and the
collector below before labelling it a reproduction of that panel.

For the Fig. 1e full grid:

```bash
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V --family fig1e_rnn --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey W --family fig1e_rnn --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V --family fig1e_cognitive --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey W --family fig1e_cognitive --run
MPLBACKEND=Agg python scripts/collect_author_fig1e.py --author ../tinyRNN
```

The collector checks the **58 configurations required for Fig. 1e** (29 per
monkey). The two extra diagonal-readout configurations belong to Fig. 1f,
whose published trace was already recreated from the authors' two specified
folds; completing their entire 540-fit grid is unnecessary for this panel.
The collector refuses to label a partial Fig. 1e grid as complete. It uses
the authors' 10×9-fold selection, subject averaging, and plot routine, writing
`results/paper-author-runs/figures/exp_monkey/fig1e_monkey_nll.pdf` and
machine-readable CSVs under `results/paper-author-runs/analysis/exp_monkey/`.
The authors' `plotting_monkey.py` replaces its original Fig. 1e style map
later during import with a smaller map for a different plot. The collector
supplies the original Fig. 1e labels, colours and marker sizes explicitly to
their plot function; this affects only presentation, not fitted values.

The **ten** one-unit phase-portrait candidates can also be regenerated after
the full grid if you have not already produced them from the complete
one-unit subset:

```bash
MPLBACKEND=Agg python scripts/collect_author_fig3c_candidates.py \
  --author ../tinyRNN --monkey V
```

Its CSV records every candidate's model path. The uploaded ten candidates
have now been compared directly with the paper's embedded raster: the fold-1
portrait matches its coloured dot trajectories almost exactly. See the
[numerical Fig. 3c review](paper_fig3c_author_run_review.md) and its script
for the image-scale checks. This match does not prove bitwise identity of
unpublished checkpoint weights.

## Numerical verification criteria and honest limits

1. Keep the `requirements-resolved.txt`, author commit hash, dataset checks,
   exact model path for every plotted panel, and model score arrays.
2. Verify 190 observed blocks and the 11 disagreements in block orientation.
   Verify that **Fig. 1f uses recorded-history model probabilities**.
3. Check all Fig. 1e candidate `allfold_summary.pkl` files exist and compare
   its group means/error bars with the original figure. Do not infer precise
   published numbers from the printed PDF unless author source data exist.
4. If means or portraits differ, report the numerical discrepancy. Identical
   bit patterns are not guaranteed across PyTorch/hardware/library versions.
   The V fold-1 portrait has now been matched to the Fig. 3c rendered panel;
   the original checkpoint tensors have not been independently compared.

On this runtime, the user's Mac fits have not been rerun. The user uploaded
the two selected Fig. 1f models and the complete V one-unit SGRU grid.
The Fig. 1f 40-point PDF paths and Fig. 3c's embedded coloured trajectories
have been independently checked against the published PDF. The latest Mac
collector reports that all 58 Fig. 1e summaries exist. Two successive
collector-only issues, an extra Fig. 1f completion check and an overwritten
author plotting style map, have been corrected in this branch. The corrected
collector still needs to finish on the Mac; its Fig. 1e numeric results have
not yet been reviewed against the published panel.
