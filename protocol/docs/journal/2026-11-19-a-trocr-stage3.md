# 2026-11-19 · TrOCR stage 3: planted defects

**Type:** positive control · **Models:** 14 planted copies of `from-kurrent-v2` (13 defects, one null
corruption) · **Programmers:** Sonnet 5.5 (with and without donor, and blind), Fable 5.2 · **Held-out
touched:** once per frozen model (`blb-eval-hand`) · **Source:** `docs/TROCR_STAGE3_PREREG.md`, results
`docs/trocr/baseline_results.md`, `docs/trocr/stage3_classes.md` · **Result:** [R17](../results.md#r17)

## Plan

The kraken positive control ([R7](../results.md#r7)) repeated on the transformer family: can a
programmer find and repair a planted defect, and how much of that does the donor do? The defects were
calibrated on the practice set, never on held-out. Preregistered before any session. The architecture
has no output bias, so the kraken blank-bias defects have no analogue.

## Found

All 12 scored defects count on held-out (damage 1.54 to 13.42 points). On the core set of eight:

| arm | repaired |
|---|---|
| Sonnet 5.5 with the parent as donor | 7 |
| Sonnet 5.5 without donor | 1 (p06; p01 crashed) |
| blind Sonnet 5.5, no passes | 7 |
| Fable 5.2 with donor | 7, and p10 partly (26 %) |
| rule list with donor | 4 |
| scale search without donor | 0 |

No arm kept a harmful edit. p10, noise on every matrix, was repaired fully by no arm.

## Changes

- **Gate 3 is met** on the preregistered counts.
- **The donor does the work:** the blind arm with no pass matches the arm with ten, and with the
  parent available most repairs are a lookup of the parent tensor. Without it, one of eight.
