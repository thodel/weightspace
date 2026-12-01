# 2026-11-13 · Zoo survey completed; three first readings corrected

**Type:** reading of weights, no forward pass, no held-out line · **Models:** the 37 public kraken
models of the gateway and 10 in-house ones · **Source:** `docs/ZOO_SURVEY.md` (completed on this
date), `docs/READINGS.md` (corrections of 13 Nov), `docs/CONTROLS_REPORT.md` §11 ·
**Result:** [R5](../results.md#r5)

This entry completes and partly corrects the [weight survey of 7 November](2026-11-07-c-zoo-survey.md),
which had 30 of the 37 models because the repository refused the remaining downloads that day.

## Done

- The same script fetched the seven missing models; all tables of the survey were rebuilt for 37
  public models (47 read in all).
- The three observations of the first readings (6 November) were checked against the completed
  survey, the seed null and character counts measured on practice lines.
- The planted adapter defect (doubled scale) was given to two more fresh Fable 5.1 programmers.

## Found

| | first run (30 models) | completed (37 models) |
|---|---|---|
| exactly the stack of the in-house models | 21 of 30 | 27 of 37 |
| fall into three architecture families | 30 of 30 | 36 of 37 |
| weights agree with the documented lineage | 11 of 13 pairs | 14 of 16 pairs |
| a near-identical alphabet predicts relatedness | 23 of 23 | 26 of 26 |
| a shared name predicts relatedness | 1 of 17 | 1 of 17 |
| blank bias rises relative to the other biases | 11 of 11 pairs | 14 of 14 pairs |
| all four rare-row criteria, independent public pairs | 1 of 5 | 1 of 7 |

- **Rare rows.** With measured counts the effect is a step at characters that never occur in the
  child's text (they lose bias and gain norm), not a gradient by frequency.
- **Convolutions against LSTMs.** "The convolutional stack moves less than the recurrent one" is not
  supported as written; the first convolution moves least in 12 of 14 pairs, and the seed null shows
  the same pattern between two runs that differ only by seed.
- **Planted adapter defect, second attempt.** Both programmers again halve every `lora_B` and reach
  the adapter of the first attempt.

## Changes

- [R5](../results.md#r5) and Section 6.4 of the manuscript use the completed numbers.
- Two of these counts were corrected again on 30 November (the blank-bias comparison over shared
  rows, the two Arabic-script pairs): see [E2](../amendments.md#e2) and the
  [entry of 30 November](2026-11-30-a-audit-corrections.md).
