# Protocol amendments

Every change to [the rules](method.md), newest first. A session is judged by
the rules in force when it was preregistered; sessions affected by a change
are named.

## E1 — Erratum: a held-out list held 42 of its 58 pages twice { #e1 }

**Date:** 2026-11-30. An erratum to results, not a change of the rules.

**What was wrong:** `reichenau-heldout`, the own-material held-out set of the
`latin_incunabula` candidates, listed 4,374 rows for 2,614 lines. 42 of its 58
pages are in the source under two document ids, with the same line keys, texts
and crops, so every score on the list counted those pages twice. An audit of
the whole project found it on 14 November; no check of the list itself had
looked for repeated lines.

**Corrected:** a list with every line once (`reichenau-heldout-unique`, its own
hash); the old list is kept unchanged and marked superseded, because the
sessions of 7 and 8 November were scored on it. The stored per-line counts are
re-aggregated on the unique lines; no model is read again. Building a list
now refuses repeated line keys, and the overlap audit reports them.

**Results affected:** [R4](results.md#r4) 5.01 % → 4.99 % becomes 4.74 % →
4.72 % (−0.02 [−0.07, +0.04]), still within noise. [R9](results.md#r9): v2's
change on its own collection becomes +0.04 [−0.01, +0.08] and no longer
excludes 0; v2 is then disqualified by one abbreviation interval alone.
[R12](results.md#r12): v3 −0.01 [−0.06, +0.03], unchanged in direction.

**Recomputed the same day** from the stored readings: v1 still loses
abbreviations (MUFI +0.10 [+0.08, +0.12]); v2 no longer does (MUFI +0.009
[−0.002, +0.020]), so by R9's rule it qualifies, at the margin. The rule's
serving-path reading of v2 followed on 4 Dec 2026: not worse (58 pages, median
page delta 0.00 [−0.04, +0.03]); v2 is registered and disabled. v3's stored readings were not
found, so its abbreviation criterion is still on the repeated rows.

## E2 — Erratum: four readings that depended on an arbitrary choice { #e2 }

**Date:** 2026-11-30. An erratum to results, not a change of the rules. No
held-out score, keep decision or final model is affected.

**What was wrong,** found by the audit of 14 November and corrected in the
analysis code on this date:

- **Blank bias "relative to the other biases"** ([R5](results.md#r5),
  [R6](results.md#r6)) was the blank's bias minus the mean over all other rows
  of each model. A child whose alphabet grew has rows its parent lacks, so the
  two means were over different characters. It is now taken over the shared
  rows, with the old figure beside it.
- **"Rare rows grow and lose bias in 3 and 2 of 10 seed pairs"**
  ([R6](results.md#r6)): the two criteria compare the second model with the
  first, and two seeds have no order. Swapped, the counts are 7 and 8 of 10.
- **"This direction lowers the end-of-turn token"** (adapter readings of
  phase 5, [R10](results.md#r10)): the sign of a singular vector is arbitrary,
  so the weights say how strongly a token loads on a direction, not whether
  the direction raises or lowers it.
- **The rare-character proxy** ("outside basic Latin") is inverted for the two
  Arabic-script pairs of the survey: every Arabic letter counted as rare.

**Corrected:** 7 of the 14 pairs have their shared-row value from committed
files (all rise; `german-xix-v1` → `german-xix-blb-v1` is +0.57, not +0.16);
the seed-null table shows both orientations; the adapter readings list
directions by size in a stated orientation; the two Arabic-script pairs are
marked, and the tallies are given without them (all four criteria in 1 of 5
public pairs, not 1 of 7).

**Still open:** the shared-row value of the other 7 pairs and of the five
seed runs against their parent, the swapped criteria (c) and (d), and the
Arabic-script pairs with a proxy of their own script. All need the weight
files and one run of the survey.

**Also corrected, without effect on a reported result:** a token count in the
TrOCR baseline table that counted padding; character classes of one figure
that were counted in the wrong Unicode normal form (five rows of 567 change
class); five places where two lists were paired by position without a check.

## A5 — A sham noise floor for page-level sessions { #a5 }

**Date:** 2026-11-11. **Status:** *proposed, not adopted.*

**Proposed:** in a session whose passes read whole pages of a
vision-language adapter, each candidate edit is also compared with several
seeded random edits of the same module and norm (C5). It is kept only if it
beats their spread, not only the last kept state. The practice set should hold
enough looping pages (about 200–300 pages for 15–20 loops). Stopping should be
measured without decoding to the end: the end-of-turn margin at the
reference's true end, in one teacher-forced pass.

**Why:** whether a long page loops flips under any small change. In the
[Fable replicate](journal/2026-11-11-a-phase5-fable.md) of the phase 5 adapter
session, one of three random
directions passed the keep rule on 64 practice pages (−5.7 points
[−11.8, −1.2]). The edit kept in both sessions gained nothing on held-out pages.

**Sessions affected:** none yet; both phase-5 adapter sessions ran without it.

## A4 — Intervals clustered by page { #a4 }

**Date:** 2026-11-07, adopted (in the protocol file since 2026-11-09). In use
for every result since the [controls](journal/2026-11-07-e-controls.md).

**Change:** every interval is also reported with a two-stage cluster bootstrap
by page. The keep rule keeps the line-level interval so that earlier decisions
stay reproducible; **a claim needs the page-level interval.**

**Why:** lines of one page share a hand, an image and a segmentation; treating
them as independent makes intervals too narrow. The best `combined-v1` edit
(−0.39 points) excludes 0 by lines and not by pages.

## A3 — Donor rule and practice side { #a3 }

**Date:** 2026-11-07. **Status:** *proposed, not adopted.*

**Proposed:**

1. A *donor* is any model whose weights an edit copies, transplants, averages
   or interpolates toward. It must not have been trained on the lines the keep
   rule is computed on: an edit that uses a donor is judged on the practice
   lines **unseen by that donor**; where that part is too small, the edit is
   not tried.
2. The practice set should be lines the subject was not trained on (validation
   pages, or evaluation-side pages disjoint from the held-out set). A practice
   set from the training side must be labelled so in the preregistration.

**Why:** in [phase 3](journal/2026-11-06-e-phase3.md) the keep rule accepted an
output-layer transplant from the parent because the practice lines were the
parent's own training lines; on held-out pages it was a loss. On training
lines a model has already fitted what an edit could still gain.

**Sessions affected:** sessions from 7 November onward use validation-side
practice sets and say so; earlier sessions used training-side lines.

*Correction, 30 Nov 2026.* The sentence above holds for the fourteen
validation sessions of 7 and 9 November (practice `blb-val-300` and
`bern-val`) and for the adapter sessions, which practise on validation pages.
It does not hold for two groups of later sessions. The planted-defect
controls on `german-xix-blb-v1` (7, 11, 20 and 26 November) practise on
`blb-train-300`, lines the subject was trained on. The seven reruns of
session 2 (11 to 24 November) practise on `bern-train-300`, as the session
they repeat did. The TrOCR sessions practise on lines of a corpus their
subjects are not recorded to have been trained on. Every run record names its
practice list by hash; the list of all sets with their side is in the
repository under `data/README.md`. A3 is still proposed, not adopted.

## A2 — Stricter collapse detector { #a2 }

**Date:** 2026-11-07, adopted.

**Before:** a line counted as collapsed if its hypothesis was under half or
over twice the reference length, or if any character trigram occurred six
times.

**After:** the length test is unchanged; a repetition loop now needs the most
frequent trigram at least six times **and** at least twice as often as in the
reference, plus two.

**Why:** the old test flagged correct long lines (` . `, ` , `, `en `) — 142 of
the 428 "collapsed" held-out lines in [phase 4](journal/2026-11-06-f-phase4.md).

**Sessions affected:** the collapsed checks of the phase 1 and phase 3 sessions
used the old test; their decisions stand as recorded. Counts on the committed
baselines, old → new: `blb-eval`, `german-xix-blb-v1` 428 → 286; parent 455 →
436; `blb-train-300` 10 → 9; every Bern set unchanged.

## A1 — Keep rule requires a minimum effect { #a1 }

**Date:** 2026-11-06 (evening), after phase 1, before any further session.

**Before:** keep an edit if practice CER falls and the collapsed-line count
does not rise; ties revert.

**After:** additionally, the paired 95 % bootstrap interval of the CER
difference against the last kept state must lie entirely below
−*min_effect* (preregistered, default 0). Enforced by the harness.

**Why:** with a budget of 10 passes on 300 practice lines, the old rule kept
two edits whose effects (−0.016 and −0.008 CER points) were far inside their
intervals — it kept noise. See the [phase 1 entry](journal/2026-11-06-b-phase1.md).

**Sessions affected:** `20261106-german-xix-blb-v1-b10-1` ran under the old
rule and is reported as such; under A1 it would have kept nothing.
