# Twenty-minute presentation outline: tiny RNNs and monkey reversal

**Goal.** Explain the paper's question and main results, then present our
reduced monkey reversal analysis without claiming an exact reproduction.
The assignment requests one implemented computational model and a
manageable selection of figures in a 20-minute talk. Primary source:
Li Ji-An, Benna and Mattar, [*Discovering cognitive strategies with
tiny recurrent neural networks*](https://doi.org/10.1038/s41586-025-09142-4),
Nature 644 (2025). Behavioral data: Bartolo and Averbeck,
[Mendeley Data v1](https://doi.org/10.17632/p7ft2bvphx.1).
Keep this talk at 20 minutes; allow questions afterward.

| Slide | Time | Title | Figure or main point |
| --- | ---: | --- | --- |
| 1 | 0:30 | Discovering cognitive strategies with tiny RNNs | Paper title and project scope |
| 2 | 1:30 | Predicting choices to study learning | Classical RL and Bayesian models versus flexible behavioral prediction |
| 3 | 1:30 | The monkey reversal task | Paper Fig. 1d left, source data and our block selection |
| 4 | 2:00 | A tiny GRU predicts the next choice | Previous choice, state and reward; 1- and 2-unit models; GRU memory |
| 5 | 2:00 | Training and fair evaluation | Choice NLL, Q-learning baseline, whole-block train/validation/test |
| 6 | 1:30 | Paper result: animal choice prediction | Paper Fig. 1e,f, two monkeys and ten nested outer folds |
| 7 | 3:00 | Our held-out model comparison | Two-monkey NLL plot, paired block intervals and their interpretation |
| 8 | 1:30 | Behavior around a reversal | Our V and W held-out simulated versus observed choice curves |
| 9 | 2:00 | One-unit preference dynamics | Our one-unit phase portrait, compared conceptually with paper Fig. 3c |
| 10 | 2:00 | Results beyond this reproduction | Paper Fig. 2 human/distillation results and Fig. 5 meta-RL analysis |
| 11 | 1:30 | What this reproduction can establish | One baseline, one split each, fixed-model block intervals, no neural data |
| 12 | 1:00 | Takeaways | Better held-out likelihood in this analysis; interpretability and limits |

## Speaking prompts

1. **Title (0:30).** Name the question: can a very small RNN predict an
   individual's choices and reveal how recent outcomes alter preference?
   Explain that the paper studies several species/tasks; our replication
   focuses on two monkeys' reversal learning. Cite the paper on the slide.

2. **Why predict choice (1:30).** A Q-learning model is understandable
   because it stores action values, but its learning rule is specified by
   the researcher. The paper fits flexible small networks directly to
   observed choices and then interrogates their update dynamics. Neither
   predictive superiority nor a phase plot alone identifies the animal's
   true neural mechanism. Cite the paper's Introduction.

3. **Task (1:30).** The animal repeatedly chooses between two options whose
   reward probabilities reverse. Show paper Fig. 1d left or a clearly
   labelled redraw. Our data include 96 complete V blocks and 94 complete W
   blocks; we retain trials 10–69 of each 80-trial block. Our free-running
   simulation samples outcomes using a 70/30 schedule and recorded reversal
   times. Credit Bartolo and Averbeck's data and the paper.

4. **Architecture (2:00).** Walk through one trial: hidden memory predicts
   the action, then the observed action, state and reward update memory for
   the following trial. In this task the second-stage state equals action.
   Explain the GRU in plain terms: a reset gate chooses how much old memory
   enters the new candidate, and an update gate mixes the candidate with
   the old memory. Show `previous action/reward -> GRU memory -> softmax next
   choice` and optionally `h(next) = z*h(now) + (1-z)*candidate`.
   One-unit uses the paper's switching GRU; two-unit uses a standard GRU.
   Do not call the number of units the number of fitted parameters.

5. **Evaluation (2:00).** We train by minimizing negative log-likelihood of
   observed choices, not by maximizing task reward. Baseline: two Q values
   updated by prediction error, with three fitted parameters. The one-unit
   GRU has 40 fitted parameters and the two-unit GRU has 48. Blocks are
   divided within sessions into train/validation/test; validation chooses
   the epoch. We extended the limit to 2,000 epochs based on V validation
   curves, then used those settings for W. Cite Methods and the project
   README. Describe the first retained choice as predicted from zero state.

6. **Published animal result (1:30).** In the paper's monkey Fig. 1e,
   the two-unit RNN had the best mean held-out NLL among tested variants.
   This published estimate used two monkeys, ten outer rounds of nested
   CV, and many more cognitive-model variants than our comparison.
   Fig. 1f used 190 blocks across both monkeys to summarize reversal
   behavior. Cite the published panels visibly; their error bars are
   s.e.m. across outer rounds, not our block-bootstrap intervals.

7. **Our comparison (3:00).** Insert
   `results/monkey-comparison/figures/heldout_two_monkeys_ci.png`.
   V test NLL: Q 0.424, one unit 0.379, two units 0.355 (16 test blocks).
   W: 0.526, 0.414, 0.402 (14 test blocks). Explain the y-axis:
   lower NLL means more probability assigned to the actual choice.
   The paired Q-minus-two-unit NLL differences are V 0.069
   [0.050, 0.091], W 0.124 [0.089, 0.157]. These intervals hold
   the fitted networks and split fixed while resampling paired test
   blocks within sessions. The plotted single-model intervals overlap
   because block difficulty varies in common across models. Do not
   claim the two-unit model is significantly better than one unit;
   that paired contrast was not estimated. Cite the data, paper and
   [our analysis](paired_bootstrap_analysis.md).

8. **Reversal response (1:30).** Show V and/or W local plots at
   `results/monkey-v-long/figures/reversal_behavior.png` and
   `results/monkey-w/figures/reversal_behavior.png`. The fitted two-unit
   GRU samples its own choices and rewards, rather than replaying animal
   choices. Both curves change after reversal, although V adapts more
   slowly than observed: trial +10 initially better action probability
   0.346 simulated versus 0.250 observed. W has 14 noisy held-out
   blocks. Compare qualitatively to the paper's much larger Fig. 1f.

9. **Phase portrait (2:00).** Show V's
   `results/monkey-v-long/figures/one_unit_phase.png`, with a reference
   to the paper's Fig. 3c. Horizontal axis: current log odds favoring A1;
   vertical axis: change in those log odds following one action/reward
   outcome. Each curve fixes that input and varies the model state.
   Rewarded A1 generally pushes toward A1, rewarded A2 toward A2;
   the effects vary with current preference. A zero crossing is a fixed
   point for repeated exposure to that input when the direction of
   change converges. This is a fitted policy's dynamics, not a direct
   recording of a monkey's neural state.

10. **Other paper results (2:00).** Briefly situate our experiment:
    paper Fig. 2 studies knowledge distillation and three human tasks;
    student RNNs can exploit across-subject information when single
    subjects have few trials. Fig. 4 uses dynamical regression to analyze
    larger RNNs. In Fig. 5, an RNN separately trained through meta-RL
    to maximize reward showed dynamics resembling a Bayesian agent.
    Distinguish that agent from the GRUs fitted to observed choices in
    our study. Cite each published figure; we did not reproduce them.

11. **Limitations (1:30).** Our analysis uses one session-stratified split
    per monkey, and V's test split was inspected while adjusting the
    training budget. The conditional bootstrap cannot represent
    uncertainty from refitting on other splits or subjects. We fit only
    one simple Q-learning baseline, while the paper tested a family of
    cognitive models with nested CV. We used behavioral columns, not
    neural recordings. Avoid inferring the monkey's exact internal
    algorithm solely from the phase portrait.

12. **Takeaways (1:00).** The local fits are genuinely trained on monkey
    choices, and each GRU has better test NLL than our Q-learning model
    on both subjects' single splits. Free-running simulations reverse
    their choices, with visible discrepancies. The one-unit dynamics
    give testable descriptions of how choice preference updates.
    Close with the stronger scope of the published result and the
    more limited scope of ours.

## Questions to rehearse

- **Does a two-unit GRU have only two parameters?** No. Two hidden
  variables evolve across trials, but that model has 48 learned weights
  and biases. Q-learning has two values but only three fitted parameters.
- **Why do the bar intervals overlap if paired differences are positive?**
  The three fits see the same easy and hard test blocks. Pairing removes
  part of that shared block variation when calculating their difference.
- **Are these the paper's cross-validation error bars?** No. Our intervals
  resample held-out blocks for fixed fits and inspected splits; the
  paper's reported errors summarize repeated outer CV rounds.
- **Does the GRU maximize rewards?** Our behavioral GRUs minimize choice
  NLL. The paper separately trained a meta-RL agent to maximize reward.
- **Do preference curves reveal the monkey's exact algorithm?** They
  describe what the fitted model does. Alternative models can generate
  similar choices, so mechanisms need additional validation.
