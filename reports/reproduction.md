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
  monkeys (paired t-tests over the 10 outer folds: p < 0.002 against the
  paper's three forms; p = 0.047 (V) and 0.009 (W) against our model-free RL
  with bias and perseveration, see Robustness checks).
* Applying the paper's d* rule to our folds gives **d* = 2 for both monkeys**:
  d = 2 beats d = 1 (V p = 0.0005, W p = 0.027), and d = 3 or 4 do not improve
  significantly on d = 2.
* Averaged over monkeys, our values are close to the published ones.

What differs or is uncertain:
* We fitted 6 classical models (the 3 above, plus side-bias and perseveration
  variants; see Robustness checks), not the paper's 9 for this task, so the
  claim "better than all classical models" is only tested against these 6.
* Our 3-unit GRU is numerically (not significantly) a little better than the
  2-unit one; the paper reports 2 units as best.
* One seed per inner round in the main run (3-seed rerun of d = 1–2 in
  `results/cv-seeds3`: no meaningful change) and a fixed L1 coefficient (paper: 3 seeds and an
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
claim either matches the published curve exactly. The robustness checks below show that
model-free RL, model-free RL with perseveration and the Bayesian model all lag
in closed loop as well (0.26–0.29), so the lag is not specific to the GRU:
none of these models, simulated on its own, switches as fast as the monkeys.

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

## Robustness checks

All numbers: `results/checks/checks.md` (`python -m monkey_reversal.checks`).

1. **Fairer baselines.** The GRU readout has a bias term and the paper's
   classical set includes perseveration ("inertia") variants, so we added
   model-free RL + side bias (d = 1), Bayesian + side bias (d = 1) and
   model-free RL + side bias + perseveration trace (d = 2). The side bias adds
   nothing (fitted bias ≈ −0.01 to −0.03; P(choose A1) is 0.48–0.51 in every
   block type). Perseveration helps: held-out NLL 0.394 (V) and 0.462 (W),
   better than the 1-unit GRU for V. The 2-unit GRU still wins, but by less:
   0.013 (V, p = 0.047) and 0.017 (W, p = 0.009), instead of 0.020. Part of
   the GRU's advantage over plain model-free RL is therefore choice
   perseveration.
2. **Recovery test (synthetic data).** Model-free RL and Bayesian models
   fitted to all of monkey V's blocks generated synthetic choices on the same
   block structure; the whole nested-CV pipeline then ran on them. The 1-unit
   GRU came within 0.001 of the true generating model's held-out NLL in both
   cases, and its phase portraits show the generator's signature
   (`results/checks/recovery_phase.png`): for model-free data the two
   no-reward curves coincide and cross zero at indifference; for Bayesian data
   "A1, no reward" pairs with "A2, reward". So the phase portrait can tell
   these two strategies apart at this data size. Caveat: on model-free data,
   whose true curves are straight, the GRU's curves still bend and wobble at
   extreme logits, so mild curvature in the real-data portrait should not by
   itself be read as a state-dependent learning rate. The real-data curvature
   is much larger, but we did not test it formally.
3. **Block type.** Object (what) blocks are far easier to predict than
   location (where) blocks for monkey V (GRU d = 2: 0.311 vs 0.452) and
   somewhat easier for W (0.426 vs 0.463). The GRU's advantage over model-free
   RL is larger in location blocks (V: 0.029 vs 0.011). "A1" means image 0 in
   object blocks and location 0 in location blocks, so a "bias toward A1"
   would mix two different things; here there is no meaningful static bias in
   either block type.
4. **Closed loop.** See Fig. 1f above.
5. **Seeds.** Rerunning the 1- and 2-unit GRUs with 3 seeds per inner round
   (as in the paper) changes held-out NLL by at most 0.0035 per trial, and no
   change is significant at p < 0.05 (V: gru1 0.3970 → 0.3969, gru2 0.3815 →
   0.3850; W: gru1 0.4530 → 0.4525, gru2 0.4452 → 0.4424, p = 0.05). The
   2-unit GRU still beats the 1-unit GRU (V −0.012, p = 0.009; W −0.010,
   p = 0.006). The 3- and 4-unit GRUs were not rerun (compute), so d* itself
   was not re-estimated with 3 seeds. Details in `checks.md` section 5.

## Neuroscience context

Bartolo & Averbeck (2020, *Neuron* 106:1044–1054, doi:10.1016/j.neuron.2020.03.024),
who collected these data, found that a Bayesian change-point (state
inference) model predicted the monkeys' choices around reversals better than
Rescorla–Wagner and Pearce–Hall RL models, and that dorsolateral prefrontal
population activity encoded the inferred switch. Ji-An et al.'s one-unit
analysis, and ours, find the fitted dynamics closer to model-free RL than to
their latent-state Bayesian model. These are not necessarily in conflict:
the Bayesian models differ (Bartolo and Averbeck's change-point model can use
the knowledge that each block has one reversal; the latent-state model here
uses a constant switch probability), the comparisons differ (choices around
reversals vs all trials, Bayes factors vs held-out NLL), and in our closed-loop
simulations the monkeys switch faster than every fitted model, which is what
an inference-based strategy would predict. All of this is about behaviour;
none of our analyses touch the neural recordings.

## What this reproduction supports

On the same monkey data and the same evaluation logic, tiny GRUs predict
held-out choices better than the classical models we fitted, behavioural
dimensionality comes out as about 2, and the fitted one-unit GRU's dynamics
resemble model-free RL more than Bayesian inference. It does not test the
paper's other datasets, the human results, knowledge distillation, the
two-dimensional analyses (Fig. 4) or the meta-RL agent (Fig. 5).
