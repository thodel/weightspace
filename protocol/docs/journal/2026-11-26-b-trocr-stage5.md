# 2026-11-26 · TrOCR stage 5: retraining as the comparator

**Type:** comparators (no programmer) · **Subjects:** A and B of stage 4 · **Held-out touched:**
discovery half only, once per final; the confirmation half was not read · **Source:**
`docs/TROCR_STAGE5_PREREG.md` (amendments 1–3), tables `docs/trocr/stage5_results.md` · **Result:**
[R19](../results.md#r19)

## Plan

Arm I won stage 4. Is it a ceiling, or does ordinary training do better? Comparators: continued
training on the 1,194 practice lines (C4-small), one epoch on the whole BLB train side (C4-big, 38,463
lines, audited disjoint from held-out), an average with the six same-recipe seed reruns of stage 2 (A),
and interpolation toward the other family members (B). Defaults approved by Tobias on 25 Nov.

## Found

| comparator | A (arm I −4.09) | B (arm I −3.36) |
|---|---|---|
| C4-small, lr 1e-5 | −5.45 [−6.22, −4.66] | −5.53 [−6.77, −4.35] |
| C4-big, lr 1e-5 | −9.38 [−10.51, −8.28] | −11.28 [−13.09, −9.52] |
| sibling average | −2.40 [−3.04, −1.78] | – |
| B toward `from-kurrent-v2` | – | −9.40 [−10.88, −7.84] |

Seed sd 0.03–0.21 points; all 30 shams null. The first C4-big run crashed on a 3-pixel crop; 11 such
crops were dropped (amendment 3) and the run repeated.

## Changes

- **Retraining beats interpolation on both subjects,** and beats every programmer result of stage 4.
  An average with siblings reaches about 60 % of arm I.
- **For the article:** on these models weight-space programming is beaten by retraining on the practice
  material at every setting run; what remains for it is the case without data or training.
- Open for Tobias: whether the confirmation half is read for stage 5.

*Added 30 Nov:* both halves were read once, A on 28 Nov and B on 29 Nov (B's a second use); arm I and
retraining's lead replicate on both. Numbers in [R19](../results.md#r19).
