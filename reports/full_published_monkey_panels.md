# Toward a numerical reproduction of published monkey panels

Target: Li Ji-An, Benna & Mattar (2025), Nature, Fig. **1e (left), 1f (left),
and 3c**. This is a separate project from the completed five-outer/two-inner
fold comparison. The Fig. 1f *procedure* has now been run with two locally
refitted GRUs; see [its numerical review](paper_fig1f_author_run_review.md).
Numerical identity with the authors' unpublished figure values or weights
has not been established.

## Critical protocol corrections

| Panel | What the published analysis actually requires |
| --- | --- |
| Fig. 1e left | Group mean over both Bartolo monkeys; the original 10 outer × 9 inner folds, 3 seeds and L1 search, d=1 switching GRU and d=2,3,4,5,10,20 vanilla GRUs, plus the cognitive model variants. Plot the authors' train/validation-selected test NLL with their error-bar convention. Our existing 5×2-fold, 3-model chart is not this panel. |
| Fig. 1f left | 190 blocks pooled across V and W. The paper code replays **recorded** action/reward histories into particular fitted two-unit vanilla GRUs with **diagonal readout** and L1=0.0001, then aligns their output probabilities around reversal. Its curve is *not* the free-running 200-rollout simulation currently in our slides. |
| Fig. 3c | The one-unit switching GRU's logit-change portrait, using the authors' original plotting/score pipeline. The article and public script do not name the exact checkpoint used for this representative example, so a regenerated candidate cannot honestly be described as identical to the published trained instance until its identity is established. |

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
`export_author_fig1f_scores.py`, or `recreate_author_fig1f.py` commands.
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
the **local clone's** Windows-only data/output paths and one CPU inference
line: the author's score loader otherwise forces CUDA even on a Mac without
CUDA. This portability change leaves the model and training mathematics
unchanged. `git -C ../tinyRNN diff` shows exactly these local edits. Keep
`results/paper-author-runs` on a disk with ample space; all model fits and
their summaries are saved there.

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

For the Fig. 1e full grid:

```bash
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V --family fig1e_rnn --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey W --family fig1e_rnn --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey V --family fig1e_cognitive --run
python scripts/run_author_monkey_grid.py --author ../tinyRNN --monkey W --family fig1e_cognitive --run
MPLBACKEND=Agg python scripts/collect_author_fig1e.py --author ../tinyRNN
```

The collector refuses to label a partial grid as Fig. 1e. It uses the
authors' 10×9-fold selection, subject averaging, and plot routine, writing
`results/paper-author-runs/figures/exp_monkey/fig1e_monkey_nll.pdf` and
machine-readable CSVs under `results/paper-author-runs/analysis/exp_monkey/`.

After that, generate the **ten** published-protocol one-unit portrait
candidates from the authors' code:

```bash
MPLBACKEND=Agg python scripts/collect_author_fig3c_candidates.py \
  --author ../tinyRNN --monkey V
```

Its CSV records every candidate's model path. We can compare them to the
published Fig. 3c, but the exact plotted checkpoint remains unidentified in
the released material. A visual match is not evidence of identical weights.

## Numerical verification criteria and honest limits

1. Keep the `requirements-resolved.txt`, author commit hash, dataset checks,
   exact model path for every plotted panel, and model score arrays.
2. Verify 190 observed blocks and the 11 disagreements in block orientation.
   Verify that **Fig. 1f uses recorded-history model probabilities**.
3. Check all Fig. 1e candidate `allfold_summary.pkl` files exist and compare
   its group means/error bars with the original figure. Do not infer precise
   published numbers from the printed PDF unless author source data exist.
4. If means or portraits differ, report the numerical discrepancy. Identical
   bit patterns are not guaranteed across PyTorch/hardware/library versions,
   and the original Fig. 3c model instance has not been identified.

On this runtime, PyTorch is unavailable and the public GitHub checkout cannot
be cloned with shell network access. The user trained the two selected
original-code fits on a Mac and uploaded the checkpoint summaries and output
scores. We independently recomputed their aligned Fig. 1f curve from the
uploaded score arrays and eight original MAT files. **The full Fig. 1e grid
has not been run.** The Mac fit itself has not been rerun in this runtime.
Do not replace the current presentation's verified five-fold results with
unexecuted author-protocol figures.
