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

**Still open:** the abbreviation-block intervals of R9 and R12 need the
candidates' readings and are being recomputed. Until then the decision on v2
is open; v3's choice stands on the criteria recomputed so far.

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
