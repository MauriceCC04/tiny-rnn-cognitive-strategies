# Completed monkey reversal cross-validation: verified results

This report reviews the V and W `results.zip` supplied by the project owner.
It compares the project's Q-learning baseline, one-unit switching GRU, and
two-unit vanilla GRU on recorded choices from the Bartolo monkey task. These
are **held-out next-choice predictions**, separate from the free-running
reversal simulations reported elsewhere.

## Protocol and verification

- Both runs used 5 outer folds, 2 inner folds, seed 2026, one prespecified
  recurrent L1 value (1e-5), a maximum of 2,000 epochs, and patience 200.
  The inner folds select training duration. Each whole block is held out once.
- V: 96 blocks × 60 choices = 5,760 test choices across the outer folds.
  W: 94 blocks × 60 choices = 5,640 choices. The models were fitted
  separately for V and W.
- I rebuilt the fold plans and behavioral fingerprints from the Bartolo MAT
  files. For all ten outer folds, the saved Q-learning and GRU per-block test
  losses match independent rescoring from their saved parameters/checkpoints
  to numerical precision. Both summary files recompute exactly from the
  individual fold scores.

[Combined presentation figure](figures/nested_cv_two_monkeys.svg); saved
[V summary](data/nested_cv_v_summary.json),
[W summary](data/nested_cv_w_summary.json), and
[paired comparison](data/nested_cv_review.json).

## Results

Lower negative log-likelihood (NLL) means better held-out predictions.
Numbers are **NLL per choice**; error bars in the figure are standard errors
over five outer folds.

| Monkey | Q-learning | One-unit GRU | Two-unit GRU | Paired Q minus two-unit GRU (95% block interval) |
| :--- | ---: | ---: | ---: | ---: |
| V | 0.4295 | 0.3971 | **0.3948** | **0.0347** [0.0236, 0.0466] |
| W | 0.5150 | 0.4559 | **0.4531** | **0.0619** [0.0480, 0.0771] |

The two-unit model scores best for both monkeys, but its advantage over the
one-unit model is small: **0.0024 NLL/choice** for V (paired 95% interval
−0.0016 to 0.0064) and **0.0028** for W (0.0004 to 0.0052). V's interval
includes zero. W's interval is positive under this *conditional block
bootstrap*, with a small effect. These intervals resample blocks within
sessions, pairing all model scores, while holding the fitted models and the
one fold assignment fixed. They do not account for rerunning training with
new splits or initializations.

The earlier, inspected single test split gave Q minus two-unit GRU gaps of
0.0692 (V) and 0.1235 (W), around twice these cross-validated gaps. Use the
cross-validated estimates as the main predictive results in the talk. The
single-split results remain an exploratory comparison on fewer test blocks.

## Training-budget limitation

Across ten inner fits for each architecture and monkey, the **one-unit GRU's
best validation epoch reached the 2,000-epoch cap** in 5/10 V fits and 6/10
W fits. The two-unit model did so in 0/10 V and 1/10 W fits. Therefore the
small one-versus-two-unit gap depends in part on a training protocol that
may leave the one-unit model short of its best attainable fit. This limits
claims that two hidden variables are *necessary* to explain these monkeys.
Raising the cap after inspecting these outcomes would be a sensitivity
analysis, not a fresh confirmatory test.

## What to say in the presentation

> On the Bartolo reversal task, tiny GRUs predict held-out monkey choices
> better than our simple Q-learning baseline in a five-outer-fold evaluation.
> A two-unit GRU has the lowest error, though its margin over one unit is
> small. This is a focused reproduction of the paper's model-comparison
> logic; it uses fewer folds, fewer candidate models, and a restricted
> training search.

Use the combined figure for the predictive result, then show the previously
generated reversal simulation to discuss whether the fitted model also
produces animal-like behavior. A good prediction score and a plausible
simulation answer related but different questions. The earlier V simulation
adapted more slowly than the observed monkey on trials 10–19 after reversal;
include that discrepancy in the discussion.

The [paper](https://doi.org/10.1038/s41586-025-09142-4), Methods and Fig. 1,
uses ten outer folds, nine inner folds and a much broader comparison of
cognitive models. Observed behavior and reversal markers come from the
[Bartolo and Averbeck data](https://doi.org/10.17632/p7ft2bvphx.1). The
project's own model and plot code produced all numbers and figures reported
here; no published result was digitized or substituted.

## Recreate this review

After running both nested CV commands, from the repository root:

```bash
python -m monkey_reversal.cv_review \
    --v-run results/nested-v --w-run results/nested-w \
    --output results/nested-comparison --draws 10000 --seed 2026
```

This checks fold identities, recomputes the paired one-versus-two-unit
interval, and writes `review.json`, `nested_cv_two_monkeys.png`, and SVG.
