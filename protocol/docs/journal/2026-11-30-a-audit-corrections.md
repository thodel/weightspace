# 2026-11-30 · Audit: corrections to results, harness and data descriptions

**Type:** audit and corrections, no session, no model read again · **Held-out touched:** no (stored
per-line counts re-aggregated) · **Source:** `docs/AUDIT_2026-11-14.md` (audit of 14 November, its
phases 1 to 5 carried out by this date) · **Amendments:** [E1](../amendments.md#e1),
[E2](../amendments.md#e2)

This entry corrects [the candidate decision](2026-11-07-g-candidate-decision.md) and
[latin_incunabula v3](2026-11-08-d-incunabula-v3.md) (one held-out list counted pages twice),
[the zoo survey](2026-11-07-c-zoo-survey.md) and [the seed null](2026-11-07-d-seed-null.md) (two
readings depended on an arbitrary choice), and the "sessions affected" sentence of
[A3](../amendments.md#a3).

## Plan

On 14 November the whole repository was read for errors: results, harness, analysis code, data
lists, manuscript, documents. The corrections follow two rules. A harness change must leave every
committed decision reproducible. A corrected number is an erratum that names the old value.

## Done

- **Results at risk.** A list with every line once for the own-material set of the
  `latin_incunabula` candidates; totals re-aggregated from stored counts
  ([E1](../amendments.md#e1)). Three score pages of the planted-adapter control that carry the text
  of a practice page are left out of a new list; the repaired adapter's CER on the score pages moves from 0.517 to
  0.531.
- **Harness.** The keep rule refuses a non-finite interval and an empty practice set; a frozen run
  cannot be reopened without a logged deviation; the first pass must be on the start digest; edits
  and passes are atomic; programs run in a file-system view without the held-out files, where the
  machine allows it. All 756 keep decisions in
  264 committed logs were re-derived, and 305 committed programs scanned: no held-out path, no
  forward pass outside the counted ones.
- **Analysis code.** Blank bias compared on the rows both models share; seed pairs read in both
  orders; adapter directions listed without a sign; character counts in the model's own
  normalisation ([E2](../amendments.md#e2)).
- **Data descriptions.** One matrix of every practice list against every held-out list (462 pairs)
  by line, crop, page, document and reference text; an index of all 47 lists with side and role;
  four meta files corrected.

## Found

- No session's keep decision changes, and no final model.
- [R4](../results.md#r4), [R9](../results.md#r9), [R12](../results.md#r12): the levels fall by
  about a quarter of a point (5.01 % becomes 4.74 % for the unedited model) and the differences
  keep their direction; the second candidate's loss on its own material no longer excludes zero.
  Its loss of abbreviation signs, recomputed the same day on the 2,614 lines, does not either
  (MUFI +0.009 [−0.002, +0.020]), so by the rule fixed beforehand it qualifies, at the margin.
  The rule's next step, a reading through the serving path, has not been run
  ([E1](../amendments.md#e1)).
- The matrix finds no pair of lists that shares a line, a crop or a page, apart from the pairs
  built that way and named as such. It finds one thing no audit had looked for: a held-out object
  of the BLB handwriting set (three pages, 52 of 2,272 lines) is a verse fragment whose text is
  also in two objects of the training projects, 13 lines letter for letter. The images differ.
  The object is in the discovery half of the TrOCR split, not in the confirmation half. Left out
  of the stage 5 reads, it moves no read by more than 0.14 points and changes no ordering; the
  kraken numbers have not been recomputed without it.
- The sentence in A3 that sessions from 7 November on use validation-side practice is not true of
  the planted-defect controls and of the reruns of session 2; A3 carries a correction.

## Changes

- The manuscript is at draft 4, with the corrections and their disclosures.
- Still to be computed where the weights and readings are: the abbreviation intervals of
  R9 and R12 on the corrected list, the shared-row blank bias of seven survey pairs and of the five
  seed runs, the adapter control on the corrected page list.
