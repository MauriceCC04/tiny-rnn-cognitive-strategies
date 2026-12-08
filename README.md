# Tiny RNNs on monkey reversal learning: a partial reproduction

This project reimplements the core method of Li Ji-An, Marcus K. Benna and
Marcelo G. Mattar, *Discovering cognitive strategies with tiny recurrent neural
networks*, Nature 644, 993–1001 (2025),
[doi:10.1038/s41586-025-09142-4](https://doi.org/10.1038/s41586-025-09142-4),
on one of its eight datasets: two monkeys doing a two-option reversal-learning
task (Bartolo and Averbeck). Every model predicts the monkey's **next choice**
from earlier choices and rewards; none is trained to earn reward.

It reproduces, with our own code and the real data, reduced versions of three
figure panels:

| Paper panel | What we make | Output |
|---|---|---|
| Fig. 1e, left (monkeys) | Held-out NLL of GRUs with d = 1–4 against model-free RL (d = 1, d = 2) and Bayesian inference (d = 1), nested CV | `results/figures/fig1e_nll_vs_d.png` |
| Fig. 1f, left (monkeys) | P(choose initially better option) around reversals, data vs d = 2 GRU, 190 blocks pooled | `results/figures/fig1f_reversal_pooled.png` |
| Fig. 3b,c | Phase portraits (logit change vs logit) of model-free RL, Bayesian inference and the one-unit GRU, for each monkey | `results/figures/fig3_phase_V.png`, `fig3_phase_W.png` |

Numbers, the dimensionality estimate d* and paired tests are written to
`results/figures/summary.md` and `summary.json`. A short write-up comparing
them with the paper is in [`reports/reproduction.md`](reports/reproduction.md).

## Data

The Bartolo and Averbeck dataset is on
[Mendeley Data, version 1](https://doi.org/10.17632/p7ft2bvphx.1); its eight
MAT sessions are in `data/bartolo-monkey/`. We read **only the behavioural Y
matrix**. Following the authors' loader we keep completed 80-trial blocks with
IDs 1–24, use column 0 (chosen image) for object blocks and column 1 (chosen
location) for location blocks, column 2 for reward, and trials 10–69 of each
block. That gives 96 blocks for monkey V and 94 for W (190 in total, as in the
paper's Fig. 1f). Each block starts from a zero hidden state.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v

# Nested CV, one monkey at a time (about 1-2 h per monkey on one CPU core;
# jobs for different models can run in parallel)
python -m monkey_reversal.cv --monkey V
python -m monkey_reversal.cv --monkey W
# e.g. one model only: python -m monkey_reversal.cv --monkey W --models gru2

# All figures and the summary, from the saved results
python -m monkey_reversal.figures
```

Seeds are fixed (`--seed 0` for fitting, `--seed 1` for simulation), so a
rerun reproduces the saved results up to floating-point differences.

## Models

All models share the paper's input/output structure (Fig. 1a): after trial t
they see (action, reward) and output P(choice at t+1) through a softmax.

* **GRU, d = 1:** switching GRU, where the (action, reward) pair selects one of
  four sets of recurrent weights and biases (Methods eq. 2). 40 parameters.
* **GRU, d = 2, 3, 4:** vanilla GRU with input (action, state, reward), where
  state = action in this task (eq. 1), and a linear readout to 2 scores.
* **Model-free RL, d = 1:** fully anti-correlated values, Q(A1) = −Q(A2) (eq. 7).
* **Q-learning, d = 2:** independent values; only the chosen one updates (eq. 8).
* **Bayesian inference, d = 1:** belief that A1 is the better option, updated by
  Bayes' rule with a per-trial switch probability (eqs. 5–6). The paper's text
  does not give the reward likelihood; we use a symmetric one with a fitted p.

The classical models have no extra bias term, as written in the paper. GRUs
are trained with full-batch Adam (lr 0.005), an L1 penalty of 1e-5 on recurrent
weights, and early stopping after 200 epochs without validation improvement
(cap 20,000 epochs; `summary.md` reports how many inner models hit the cap).

## Evaluation: nested cross-validation (paper Fig. 1c)

`monkey_reversal/cv.py` cuts each monkey's blocks, in recording order, into ten
folds of consecutive blocks. Outer round k holds out fold k for testing. Each
of the nine inner rounds trains on eight of the remaining folds and validates
on the ninth (early stopping). For each outer round, the inner model with the
lowest NLL on its training plus validation trials is selected and scored once
on fold k. Test blocks never enter fitting, stopping or selection
(`tests/test_cv.py` checks this). The reported NLL is trial-weighted over the
ten test folds; error bars are the s.e.m. across folds, as in the paper.

To keep the runtime manageable, the 90 inner GRUs of one (monkey, d) are
trained together as one batched ensemble (`ensemble.py`). Each member has its
own parameters and data masks, and Adam's update is elementwise, so this is
equivalent to training them one by one (`tests/test_cv.py` checks that one
member's data cannot change another member's weights).

## Differences from the paper

* One dataset (monkey reversal learning) out of eight; no rats, mice, humans,
  knowledge distillation (Fig. 2), two-unit vector fields (Fig. 4) or meta-RL
  (Fig. 5).
* GRU sizes d = 1–4 instead of 1–20; three classical models instead of 30+.
* One random seed per inner round (the paper uses three) and a fixed L1
  coefficient (the paper searches it).
* The Bayesian model's reward likelihood is our choice (see above).
* For Fig. 1f we show both a closed-loop simulation (the GRU makes its own
  choices in a simulated 70/30 task with each block's reversal time) and the
  one-step prediction on the real held-out choices. The paper's text does not
  say which of the two its panel shows.

## Code layout

| File | Role |
|---|---|
| `data.py` | Loads and checks the Bartolo blocks |
| `model.py`, `ensemble.py` | GRU (single and batched ensemble) |
| `cognitive.py` | Model-free RL, Q-learning, Bayesian inference; phase curves |
| `cv.py` | Nested cross-validation; writes `results/cv/monkey-*/` |
| `figures.py` | Fig. 1e, 1f, 3 analogues and the summary |
| `simulate.py` | Closed-loop simulation in the 70/30 task |
| `__main__.py`, `fit.py`, `baseline.py`, `plot.py`, `summary_plot.py` | Earlier single-split pipeline (`python -m monkey_reversal`), kept as a quick check |

The earlier single-split results (`results/monkey-v`, `monkey-v-long`,
`monkey-w`, `monkey-comparison`) were removed: several of their GRUs stopped at
the epoch limit while still improving, and one 70/15/15 split cannot give the
fold-level uncertainty of the paper. They remain in the Git history.

## Provenance

All code here was written for this project. The MAT column mapping, block
filtering and truncation follow the authors'
[`BartoloMonkeyDataset.py`](https://github.com/jil095/tinyRNN/blob/main/datasets/BartoloMonkeyDataset.py);
architecture and training settings follow the paper's Methods and the authors'
[`exp_monkeyV_minimal.py`](https://github.com/jil095/tinyRNN/blob/main/training_experiments/exp_monkeyV_minimal.py).
No trained weights, results or figure files from the authors are used. Cite the
paper and Bartolo and Averbeck's dataset when showing these results.
