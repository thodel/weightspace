# 2026-11-14 · C4 control: retraining on the uncorrected pairs

**Type:** control retrain (no programmer) · **Models:** `kraken-bern-combined-v1`, 5 epochs, lr 1e-5 and
5e-5, seeds 1–3 · **Held-out touched:** once per final (`bern-eval`, 545 lines) · **Source:**
`docs/C4_UNCORRECTED.md`, data `docs/c4u/` · **Result:** [R14](../results.md#r14)

## Plan

[C4](2026-11-08-b-c4-retrain.md) gained −0.55 to −0.99 points by retraining on the corrected Hertwig
pairs, but did not show whether the correction or the extra training caused it. This control runs the
same recipe on the 44 Hertwig pages as the original job saw them: text unchanged, the image another
page's for 40 of 44. Preregistered before any run.

## Found

| lr | uncorrected, mean Δ (seeds) | corrected (R11) | Hertwig lines, uncorrected / corrected |
|---|---|---|---|
| 1e-5 | −0.07 (−0.05, −0.13, −0.04) | −0.55 | −0.10 / −1.30 |
| 5e-5 | −0.03 (−0.10, −0.07, +0.07) | −0.99 | 0.00 / −2.22 |

- Every uncorrected seed is above every corrected seed; neither arm harms.
- Validation accuracy stays flat (0.858–0.862), where it rose in R11.

## Changes

- **The correction is what helps,** not the extra training.
- Limits: the pairing is fully broken, not mildly noisy; one subject, three seeds.
