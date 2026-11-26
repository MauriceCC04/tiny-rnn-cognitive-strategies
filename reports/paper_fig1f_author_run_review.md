# Fig. 1f left: review of the locally refitted author-code GRUs

**Status:** The two specified GRUs have now been trained on a Mac with the
authors' model/trainer, and the 190-block reversal trace has been reproduced
from the uploaded score arrays. The resulting 40 GRU points match the
**published PDF's vector plot** to a maximum difference of 0.000023 in
choice probability. This establishes a numerical reproduction of the
*rendered Fig. 1f left* to its plotting precision; the original raw figure
array and trained weights have not been released. Fig. 1e remains
outstanding; [Fig. 3c's data layer has since been matched separately](paper_fig3c_author_run_review.md).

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

### Numerical check against the published figure

The attached article PDF contains the actual 40-vertex gray and blue paths
and the 80-vertex gray confidence band for Fig. 1f left. We identified them
by panel position, colour and vertex count, and converted their y-coordinates
to choice probabilities using the
**panel's own vector y-axis endpoints**, independently of our observed or
GRU values. The paper's gray path matches our original-MAT observed values
with maximum absolute difference **0.0000146**; both edges of its 95% band
match our computed interval with maximum difference **0.0000267**. The published blue path
matches the locally refitted GRU's 40 values with mean absolute difference
**0.00000941** and maximum absolute difference **0.0000222**. This verifies
the published plotted panel numerically to the precision permitted by its
PDF vector geometry; the nonzero differences are consistent with line and
axis coordinate rounding in the PDF. The original underlying 40-point
source data and trained weights are not available, so weight identity and
bit-for-bit equality of unpublished numerical arrays cannot be established.

The check is independently reproducible with
[`compare_fig1f_paper_pdf.py`](../scripts/compare_fig1f_paper_pdf.py), the
attached article PDF and our archived Fig. 1f CSV; PyMuPDF is needed to
read the vector paths. The exact PDF used has SHA-256
`dd14b0020796c4086cb9e402659494777b33ec11b914ebb9b57624204d1b3544`.

## Files and provenance

- [Verified 40-point data](data/paper_fig1f_author_190.csv) and
  [machine-readable values](data/paper_fig1f_author_190.json).
- [40-point PDF vector comparison](data/paper_fig1f_pdf_vector_comparison.csv)
  and [error summary](data/paper_fig1f_pdf_vector_comparison.json).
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
separate two-monkey model comparison; Fig. 3c's published colour trajectories
have now been matched by an original-code model generated from V data.
