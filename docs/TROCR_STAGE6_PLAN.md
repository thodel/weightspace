**Status 30.11.2026 (CET):** the report is drafted and fact-checked once (`docs/trocr/stage6_report_factcheck.md`). The article section 7.12 and 6.8 were meanwhile added to main by another session (PR #63); step 3 is therefore a correction of that text, not a new section. Merge and the deletion of the stage-5 finals wait for Tobias.

# TrOCR stage 6: the write-up, plan (draft)

Draft of 30.11.2026 (CET) for Tobias. Nothing in it is written into the repository, the report or the article until he has read it and answered the decisions in section 6. Inputs: RESULTS R15 to R19, the preregistrations of stages 2 to 5 with their amendments, the epic `docs/epics/EPIC_TROCR_TRACK.md` (stage 6: `docs/TROCR_REPORT.md`; "a section for the article if the results change a claim, or a second short paper if they do not fit"), `paper/STATUS.md`.

## 0. Scope

Stage 6 **runs nothing**. No model is read, trained or edited: both confirmation halves of the BLB hand are used (A once, B twice, R18 and R19), so no unread held-out data is left for this hand, and every number in the write-up must come from a merged results file. What stage 6 produces:

1. `docs/TROCR_REPORT.md`, the track's report: question, subjects, what carries over from the kraken protocol, the results of stages 1 to 5 in one place, what each result supports and what it does not, and the ledger of deviations and approvals.
2. A section for the article (decision 1), with the edits it forces elsewhere in the manuscript.
3. Bookkeeping: epic status, `PROJECT_STATE`, `paper/STATUS.md`, a pointer in RESULTS.

Out of scope: the second architecture family (the Swedish and CATMuS fine-tunes, "at the end, after the Bern chain", Tobias, 11.11.2026), new experiments, the length cut of the manuscript (decision 5 of `paper/STATUS.md`), the playbook epic.

## 1. What the track found (the facts the write-up rests on)

| Stage | Finding | Source |
|---|---|---|
| 1 | The lineage of the Bern TrOCR family is recoverable from the weights; the encoder separates it best | R15, `docs/TROCR_READINGS.md` |
| 2 | Seed null: magnitude traces reproduce across seeds, move directions do not; held-out retraining noise sd 0.14, so edits under about 0.5 CER points are noise | R16 |
| 3 | Planted defects (14 models of A): with the parent as donor 7 of the core eight are repaired, without it 1; blind programmer 7, Fable 5.2 7; rule list 4, scale search 0; the diffuse defect p10 by no arm; with the donor a repair is mostly a lookup | R17, Gate 3 met |
| 4 | On healthy models one global interpolation toward the donor (arm I: A −4.09, B −3.36 on discovery) beats every exchange cell and every programmer result; one donor-free edit on B (`cross.o` ×1.15) is small (−0.70, then −2.06 on the confirmation half); Gate 4 not met on either subject | R18 |
| 4, confirmation | Arm I replicates: A −3.57 [−4.40, −2.72], B −7.36 [−9.19, −5.47]; the `cross.o` edit confirms but stays far below arm I | R18, R19 |
| 5 | Continued training on the 1,194 practice lines beats arm I on both subjects (A −5.45, B −5.53; lr 5e-5 on A only matches); training on the BLB train side beats it by a wide margin (−9.38, −11.28; confirmation half A −10.00, B −15.87); a six-sibling average on A reaches about 60 % of arm I (−2.40, below arm I); ceiling comparators for B beat arm I (−9.4, −9.2); 30 shams null | R19 |

Headline for the article, as already written in R19: weight-space programming on these models is beaten by retraining on the practice material at every setting that was run; what remains for it is the case where no data and no training are available.

## 2. Claims the write-up may make, and the limits it must state

May make: the lineage and seed-null readings; the donor does the repair work in the planted-defect control; on healthy models a programmer adds nothing to one interpolation in these runs; arm I replicates on unread lines for both subjects; retraining beats it on both subjects, on discovery and on confirmation; sibling averaging explains about 60 % of arm I on A.

Must state as limits:

- **One hand, two subjects.** Every gain is within the BLB hand (the held-out and practice sets share it); nothing is claimed for other material or other architectures.
- **C4-big is not like for like.** It uses 38,463 lines against the programmers' 1,194; only C4-small is a same-data comparison. The cost comparison (C4-small about 2.3 min of training per run; the stage-4 grid 6.7 h on card 0; programmer session times to be taken from the run logs) is reported as measured, not as a claim about method cost in general.
- **Interpretation is not established.** "Interpolation is a weight-averaging or data effect" is supported by the C4 and sibling results but not tested further; the remaining 40 % of arm I that siblings do not give is unexplained and attributed to the parent only as a hypothesis (one α, one parent).
- **Unauditable independence.** B's donor and the parents' corpora cannot be audited (the question to the model authors is open); B's practice set independence likewise.
- **B's confirmation half has seen four models** (unedited, edit, arm I, `c4big-B-lr1e-5-s2`); the intervals there are not independent of choices made in two sessions.
- **Unexplained item from stage 3:** the over-100 % recovery on p07.
- **Class name.** "Below arm I" (a gain whose paired interval against arm I is above 0) is the term used in R18 and R19; section 7 of the stage-4 preregistration never defined it.

## 3. The ledger (a section of the report)

Everything that deviated or was decided outside the plan, as a table with date, what, who approved, where recorded: stage-4 amendments 1 to 6 (including the false statement in amendment 1 that no same-recipe sibling existed; the harness defect and the move of the card gate into the runner, amendment 3, with the discarded first results); stage-5 amendments 1 to 3 (the C4-big crash on a 3-pixel crop, 11 crops dropped); the two confirmation reads of B and one of A; the PR #59 merge by the seed-null session; the stage-4 grid run and the B confirmation read that were approved in a session other than the planning session; the unpushed duplicate-grid branch that was deleted (hash `a6a7ace`, reflog only). Approvals are recorded as given, and where the planning session could not see the instruction the ledger says "stated by Tobias in session X, not seen by the planning session".

## 4. Steps

1. **Fact table** from RESULTS R15 to R19 and the result files: one row per number the text will use, with file and line. (This session, no GPU. About 1 h.)
2. **Report draft** `docs/TROCR_REPORT.md`: sections 0 question, 1 subjects and models, 2 method carried over, 3 results by stage, 4 what the results support, 5 limits, 6 ledger, 7 reproduction (commands and run folders). (About half a day.)
3. **Article text.** Under decision 1 (recommended: a compact section "7.12 A second architecture: TrOCR" of at most about 900 words with one table of the stage-5 comparators, plus the sentences it forces in the abstract, RQ2, 9.1, 9.2 limits and the conclusion). The manuscript is at about 21,900 words against an editor's about 7,000; the section adds to the problem, so it is written to be cut or moved with the data-findings material.
4. **Second-instance fact-check** of the report and the article section against the result files, by a session that did not write them (the fact-check session of the manuscript has done this before). It also covers the C4-control sentences in 7.11 that were never checked.
5. **Review** by Tobias; merge only on his word, in a temp worktree as before.
6. **Close the track's stage 6** in the epic status, `PROJECT_STATE` and `paper/STATUS.md`.

Cost: no GPU time, no asteraix work. The only machine actions are read-only (run logs for session durations) and, after decision 6, the removal of the stage-5 finals.

## 5. Risks

- **Overclaiming from one hand.** The headline is easy to over-read; the limits above go in the abstract sentence too, not only in the report.
- **Length.** See step 3.
- **Provenance.** The approval trail has gaps the planning session could not verify; the ledger states them plainly rather than smoothing them.
- **Stale numbers.** R18 and R19 were corrected twice for confirmation reads; the fact table is built from the merged files, not from earlier messages or session notes.
- **Reading sentence in R19.** "The held-out hand is close to the train side's hand and the subjects are not adapted to it" is an interpretation; it is reworded as a hypothesis in the report.

## 6. Decisions for Tobias

1. **Where it goes.** (a) A compact section in this article plus the full report in the repository (proposed); (b) a separate short paper on the TrOCR track, the article keeping one paragraph; (c) the report only, no change to the article.
2. **Headline wording.** Keep R19's sentence as the headline, or a gentler one ("programmer edits did not add to interpolation or to retraining in these runs").
3. **The class name.** Keep "below arm I" with the definition above, or give it another name (not "merge").
4. **Parents' corpora question** (`docs/trocr/STAGE0.md` §8, item 4) to the model authors: I draft it for your reading before the report is finalised, and you send it; the report then states the answer or that none came.
5. **Fact-check by a second instance** before anything is merged: yes (proposed).
6. **The 21 stage-5 finals** (1.3 GB each, about 27 GB, on asteraix): keep until the fact-check is done, then delete all but the two C4-big finals used on the confirmation halves? Proposed; deletion only on your word.
7. **Who writes.** This session (proposed: it holds the ledger) or a fresh session with a written brief.

Order once approved: fact table; report draft; article section; fact-check; review and merge.
