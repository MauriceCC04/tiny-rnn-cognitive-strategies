# Reproduction report: monkey reversal learning

Source paper: Ji-An, Benna & Mattar, *Nature* 644, 993–1001 (2025).
Data: Bartolo & Averbeck, Mendeley Data, doi:10.17632/p7ft2bvphx.1.
All numbers below come from `results/figures/summary.md`, produced by
`python -m monkey_reversal.cv` and `python -m monkey_reversal.figures`.
Paper values marked "≈" were read by eye off the published figure and are
approximate.

## Fig. 1e: held-out prediction vs number of dynamical variables

Held-out NLL per trial, nested 10-fold CV, ± s.e.m. across outer folds.

| Model | d | Monkey V | Monkey W | Mean of 2 | Paper (≈) |
|---|---|---|---|---|---|
| Model-free RL | 1 | 0.401 ± 0.024 | 0.466 ± 0.018 | 0.434 | ≈ 0.43 |
| Bayesian inference | 1 | 0.472 ± 0.028 | 0.555 ± 0.010 | 0.513 | ≈ 0.52 |
| Q-learning | 2 | 0.430 ± 0.025 | 0.514 ± 0.012 | 0.472 | ≈ 0.43–0.51 (several d = 2 variants) |
| GRU (switching) | 1 | 0.397 ± 0.024 | 0.453 ± 0.018 | 0.425 | ≈ 0.43 |
| GRU | 2 | 0.382 ± 0.024 | 0.445 ± 0.017 | 0.413 | ≈ 0.41 |
| GRU | 3 | 0.379 ± 0.024 | 0.444 ± 0.018 | 0.411 | ≈ 0.41 |
| GRU | 4 | 0.384 ± 0.023 | 0.453 ± 0.017 | 0.418 | ≈ 0.42 |

What matches the paper:
* Ordering: GRU < model-free RL < Bayesian inference, for both monkeys.
* The 2-unit GRU is better than every classical model we fitted, for both
  monkeys (paired t-tests over the 10 outer folds, all p < 0.002).
* Applying the paper's d* rule to our folds gives **d* = 2 for both monkeys**:
  d = 2 beats d = 1 (V p = 0.0005, W p = 0.027), and d = 3 or 4 do not improve
  significantly on d = 2.
* Averaged over monkeys, our values are close to the published ones.

What differs or is uncertain:
* We fitted 3 classical models, not the paper's 9 for this task, so the
  claim "better than all classical models" is only tested against these 3.
* Our 3-unit GRU is numerically (not significantly) a little better than the
  2-unit one; the paper reports 2 units as best.
* One seed per inner round and a fixed L1 coefficient (paper: 3 seeds and an
  L1 search). Our Bayesian model's reward likelihood is our own choice.
* The fold s.e.m. is large compared with the differences between GRU sizes,
  because folds of consecutive blocks differ in difficulty; paired tests
  are therefore more informative than overlapping error bars.

## Fig. 1f: behaviour around reversals

190 blocks pooled over both monkeys; each block is handled by the d = 2 GRU
from the outer fold that held it out. Mean P(choose the initially better
option):

| | Before reversal | Trials +10 to +20 |
|---|---|---|
| Monkeys (data) | 0.756 | 0.206 |
| GRU, closed-loop simulation | 0.749 | 0.308 |
| GRU, one-step prediction | 0.763 | 0.248 |

The one-step prediction follows the data closely, as in the paper's panel.
In closed-loop simulation (the GRU makes its own choices and gets sampled
70/30 rewards) the pre-reversal level matches but the GRU re-learns more
slowly than the monkeys after the reversal. The paper's text does not say
whether its panel is a simulation or a prediction, so we show both and do not
claim either matches the published curve exactly. A plausible cause of the
slow simulated switch is that small prediction errors compound when the
model feeds on its own choices.

## Fig. 3b,c: phase portraits

`fig3_phase_V.png`, `fig3_phase_W.png`: one curve per outer-fold model, dots
for each model's held-out trials.

* Model-free RL: straight parallel lines; the two unrewarded inputs coincide
  and cross zero at indifference (L = 0). Matches the paper.
* Bayesian inference: "A1 unrewarded" and "A2 rewarded" coincide (and vice
  versa), with curved lines. Matches the paper.
* One-unit GRU (monkey V): model-free-like. Unrewarded inputs drive the logit
  toward about 0, light and dark curves are separate, curves are bent
  (state-dependent learning rate), and the rewarded-A1 curve reaches zero only
  at a high logit. This qualitatively matches the paper's Fig. 3c. For monkey W
  the curves vary more across folds, so we would not read fine detail into them.
* We did not quantify perseveration or bias, compute preference setpoints
  (Fig. 3d) or run the paper's targeted tests, so we do not claim to have
  reproduced those specific findings.

## What this reproduction supports

On the same monkey data and the same evaluation logic, tiny GRUs predict
held-out choices better than the classical models we fitted, behavioural
dimensionality comes out as about 2, and the fitted one-unit GRU's dynamics
resemble model-free RL more than Bayesian inference. It does not test the
paper's other datasets, the human results, knowledge distillation, the
two-dimensional analyses (Fig. 4) or the meta-RL agent (Fig. 5).
