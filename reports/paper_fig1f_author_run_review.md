# Fig. 1f left: review of the locally refitted author-code GRUs

**Status:** The two specified GRUs have now been trained on a Mac with the
authors' model/trainer, and the 190-block reversal trace has been reproduced
from the uploaded score arrays. This is a reproduction of the **released
procedure**, not a demonstrated numerical identity with the paper's
unreleased trained weights. Fig. 1e and Fig. 3c remain outstanding.

## Inputs and identities

The uploaded `results(1).zip` has SHA-256
`078316cefe4baab88e1b4d9366b8f051ae2ff21201bee9b01ec5d2e6a235e33f`.
Both saved `config_easyread.json` files specify the eight Bartolo sessions,
60 trials per completed block (crop 10:70), a two-unit vanilla GRU with
**diagonal** readout, recurrent L1 = 0.0001, 10 outer × 9 inner folds,
3 candidate seeds, and CPU. Only seed 0 in the *two selected folds* was
trained, consistent with the source code's Fig. 1f path references:

| Monkey | Plotted checkpoint | Blocks | Train / validation / test blocks | Selected fold's test NLL |
| --- | --- | ---: | ---: | ---: |
| V | `outerfold2_innerfold2_seed0` | 96 | 76 / 10 / 10 | 0.29918 |
| W | `outerfold8_innerfold0_seed0` | 94 | 75 / 10 / 9 | 0.46623 |

The indices in both saved configurations **exactly** match the pinned author
trainer's `KFold(10, shuffle=True, random_state=1)` and the inner
`KFold(9, shuffle=True, random_state=outer_fold)`. The single-fold test NLLs
above must **not** be presented as the cross-validated means in Fig. 1e.

## Reversal alignment and comparison

Recomputing from the two uploaded `total_scores.pkl` files and our original
eight MAT files yielded 96 V and 94 W score arrays, each shaped 60 × 2 and
finite. The uploaded observed means/95% pointwise CI half-widths equal the
independently computed 40-point arrays **exactly**; the GRU means agree up
to `2.22e-16` floating-point difference. The observed means also match our
earlier MAT-only result exactly. The original procedure aligns each block
using observed pre/post reversal choices; this differs from the task's true
best initial option in 11 of the 190 blocks.

The following averages are taken over the **20 plotted trial offsets** on
each side of reversal. MAE is over the 40 points of each monkey's averaged
model-versus-observed curves, not a per-block predictive error:

| Animal | Before: observed / GRU | After: observed / GRU | 40-point MAE |
| --- | ---: | ---: | ---: |
| V | 0.7891 / 0.7921 | 0.3161 / 0.3711 | 0.0454 |
| W | 0.7388 / 0.7286 | 0.3644 / 0.3919 | 0.0358 |
| Pooled | 0.7642 / 0.7607 | 0.3400 / 0.3814 | 0.0310 |

The pooled GRU follows the observed switch around reversal, but on average
assigns the previously preferred option a probability **0.0414 higher**
than the observed choice rate over offsets 0…19. At offset +19, the observed
choice rate is 0.1737 and the GRU probability is 0.2071. These are
descriptive comparisons, not a hypothesis test: the 40 offsets are
correlated and the plotted GRU probabilities include training and validation
blocks. Across both subjects, **151 of 190 blocks** were in the selected
models' training sets, 20 in validation, and 19 in testing. The panel
illustrates the fitted models' behavior; the independent held-out performance
claim belongs to the full nested cross-validation in Fig. 1e.

The figure closely resembles the published Fig. 1f left visually, including
the time course of the reversal and the model's positive late offset. The
published article does not provide the 40 numerical plotted GRU probabilities
or its trained checkpoint weights, so we cannot establish an *exact numerical
match* to the published blue curve. Different PyTorch/runtime versions can
also change a local fit despite matching configuration, splits and seed.

## Files and provenance

- [Verified 40-point data](data/paper_fig1f_author_190.csv) and
  [machine-readable values](data/paper_fig1f_author_190.json).
- [Figure](figures/paper_fig1f_author_190.svg), labelled as a local fit
  using the authors' code.
- Original score SHA-256: V
  `17f3ff83cc3a1c2f817df6c77f53eb73f4f3aee5c33e894a2c5b77ca6ae529d5`;
  W `0b0d323e0ff0589e1a6977f6ecb5f9cef16bcaad526bf6081751527cc8095e31`.
- Training/scoring code: [pinned `jil095/tinyRNN` commit](https://github.com/jil095/tinyRNN/tree/a8fc159a2b2d451be6756ae244b29b7d991aac1f),
  [authors' reversal alignment](https://github.com/jil095/tinyRNN/blob/a8fc159a2b2d451be6756ae244b29b7d991aac1f/analyzing_experiments/ana_monkey.py),
  and [paper Fig. 1f and Methods](https://doi.org/10.1038/s41586-025-09142-4).
  The 40-point converter and figure are our independent implementation;
  the original author's model/training/scoring functions produced the scores.

The uploaded ZIP did not include `requirements-resolved.txt`, so exact Mac
package versions have not been archived. Full Fig. 1e still requires the
separate two-monkey model comparison; Fig. 3c additionally needs the
published example's specific checkpoint identity to claim numerical identity.
