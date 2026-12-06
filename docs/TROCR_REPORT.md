# TrOCR track: report (stages 1 to 5)

**Draft of 30.11.2026 (CET), checked once by a second session, not yet reviewed by Tobias.** Every number below is copied from a merged results file (`docs/RESULTS.md` R15 to R19 and the tables named in each section); where a number has no source here it is not used. The check (`docs/trocr/stage6_report_factcheck.md`, 30.11.2026 CET, against main 4352473) found 10 mismatches and 6 over-claims; they are corrected below. Corrections that touch R18 or R19 themselves (the sibling-average label in R19, the "all half-way" sentence in R18) are listed in section 8 and are not yet made there. Times are CET, the logs are UTC. Stage 0 (fetch, subject, C0, Gate 0) is `docs/trocr/STAGE0.md`.

## 0. Question and answer

The kraken track asked what can be read from, and edited in, the weights of text recognition models, and whether an LLM programmer's weight edits beat cheaper alternatives. This track repeats the questions on a different architecture: TrOCR (a transformer encoder–decoder with a tied embedding and output projection, 334 M parameters) in the in-house Bern family, on the Kurrent hand of the BLB material.

Short answer, for these models, this hand and these runs:

1. **Reading.** The lineage of the family is partly recoverable from the weights (exploratory: the minimum spanning tree recovers 4 of 6 documented edges, and direction readings do not separate finer than "same recipe or not"); the encoder separates it best (R15). Magnitude traces of a fine-tune reproduce across seeds; directions do not (R16).
2. **Positive control.** On planted defects the programmer repairs 7 of the core eight with the parent as donor but 1 without it; a blind programmer with no measurement passes also repairs 7. With a donor a repair is mostly a lookup (R17).
3. **Healthy models.** One global interpolation toward the donor (arm I) beats every exchange cell on practice (and each of the six cells read on discovery) and every programmer result; Gate 4 is not met on either subject (R18).
4. **Comparators.** Continued training on the same 1,194 practice lines matches or beats arm I at every setting (beats it at the primary rate on both subjects and at the higher rate on B; matches it at the higher rate on A); training on the whole BLB train side beats it by a wide margin; the uniform average of A and its six siblings reaches about 60 % of arm I. On the confirmation half arm I replicates on both subjects, and the one C4-big final read per subject keeps its class "beats" (R19). C4-small and the other seeds were not read there.

No programmer result beat arm I, and retraining on the practice material matched or beat arm I at every setting that was run. The programmer results were compared with arm I and the retrains with arm I; a programmer result was never paired directly with a retrain, so "retraining beats the programmers" holds by transitivity only. Whether weight-space programming still has a use where no data and no training are available was not tested; it is an interpretation, not a result. The limits in section 5 apply to every sentence above.

## 1. Subjects, sets and fixed settings

- **Subjects.** A = `from-kurrent-v2` (donor: its parent `trocr-kurrent-XVI-XVII`); B = `trocr-kurrent` (donor: its documented ancestor `microsoft/trocr-base-handwritten`, English IAM). C0 on the held-out hand: A 19.74 %, parent 19.83 %, B 26.41 % (`docs/trocr/c0_summary.json`).
- **Practice set.** 1,194 lines of the BLB train side (759 pages, 216 documents), the lines programmers and C4-small saw. **Held-out `blb-eval-hand`**, 2,272 lines, split by object in stage 4 into a **discovery half** (17 objects, 1,147 lines) and a **confirmation half** (12 objects, 1,125 lines). Practice and held-out are disjoint by object (`data/practice/overlap-trocr-blb-train-1200.json`, `data/heldout/overlap-blb-eval-hand-trocr-practice.json`: no shared document, key or exact line of 20 or more characters). `docs/trocr/audit_trained_overlap_1200.json` is a different audit: practice and held-out against the parents' training data (clean, with a list of what cannot be audited).
- **Pinned generation.** Beam 4, 256 new tokens, no-repeat-ngram 3, length penalty 1.0, early stopping, float32, batch 8. Readings are deterministic.
- **Statistics.** Δ = CER(model) − CER(unedited subject) in points; page-clustered paired bootstrap, 95 % interval. Keep rule (stage 4, section 3): a pass since the edit and a page-clustered paired interval of CER(after) − CER(last kept) entirely below −0.005 (a CER fraction, that is 0.5 points, the seed-null floor of R16), 2,000 resamples, on lines the donor did not train on. The class "gain" of section 7 of that preregistration is Δ ≤ −0.5 with the interval below 0.
- **Where things ran.** Model runs on asteraix (card 0 only with at least 12 GB free and no trainer job waiting; card 1 never; nothing registered; no HF or trainer-registry writes). h1 has no torch; its tests cover the harness code only.

## 2. What carries over from the kraken protocol

Practice versus held-out, preregistration before any read, the keep rule with a minimum effect, the donor rule, shams of the same tensors and the same Frobenius norm, planted-defect controls, block exchange, the retrain comparator (C4) and Gate rules. New for this architecture: the planted defects were redesigned for the tied embedding (no output bias, so the blank-bias and output-row analogues do not exist; a bias defect lives in the embedding layer norm); the no-donor rule of stage 4 is enforced by a Landlock sandbox, not by the brief; the held-out set was split by object so one half stays unread until a rule says otherwise.

## 3. Results by stage

### Stage 1, readings (R15; `docs/TROCR_READINGS.md`, tables `docs/trocr/`)
Thirteen models (seven Bern, six third-party), weights only. The minimum spanning tree of all-tensor distances recovers 4 of 6 documented parent–child edges; on weight matrices alone every small fine-tune sits nearest its documented parent, with two tiny margins (`kurrent` 0.228 to `base` against 0.230 to `v2`). The unused ViT pooler is an exact lineage marker. The decoder moves 3–5 times more than the encoder after 20 epochs (*corrected 30.11.2026: 4.7 to 7.6 times by table T4, and 2.5 to 3.0 without the embedding table; see `docs/TROCR_READINGS.md`*); the tied embedding moves most. Limit: the pooling was chosen after seeing the data (exploratory). Gate 1 passed.

### Stage 2, seed null (R16; `docs/TROCR_NULLS.md`, preregistration `docs/TROCR_NULLS_PREREG.md`)
Six reruns of the recorded recipe of A (seeds 1–5 and a repeat of seed 42). Held-out CER 20.04 % mean over seeds 1–5, sd 0.14, range 19.93–20.26 (recorded 19.74 %). Magnitudes reproduce almost exactly; directions do not (same-recipe pairs share a move cosine of 0.36 in the encoder, 0.19 in the decoder without embedding). Held-out differences below about 0.5 points are within retraining noise. Gate 2 passed (qualified: magnitude and depth usable as hypotheses, direction not; R16). Limit: one recipe, one parent, five seed samples. These six checkpoints are on the host and were used as siblings in stage 5.

### Stage 3, planted defects (R17; `docs/TROCR_STAGE3_PREREG.md`, `docs/trocr/stage3_classes.md`)
Fourteen planted models of A (13 defects and one null corruption), calibrated on practice. Of the core eight (p01 six token rows zeroed, p03 one cross-attention output zeroed, p05 one encoder attention output zeroed, p06 one encoder FFN output ×0.5, p07 noise on one decoder layer, p08 embedding-norm bias shift, p10 20 % noise on every matrix, p12 every encoder FFN output ×0.7): Sonnet 5.5 with donor repairs 7, without donor 1 (p06 only), blind Sonnet 5.5 (no passes) 7, Fable 5.2 7 and p10 partly (26 %); the rule list repairs 4, scale search 0; no harmful keep in the arms with donor. p10, diffuse noise, is repaired by no arm. Gate 3 met. Recoveries above 100 % (p07 115 % blind and 110 % Fable, p05 and p04 101 %) are ratios over small damage: p07's damage is 1.54 points, so 115 % is a final CER of 19.50 against the unplanted 19.74 (−0.24; Fable 19.58, −0.16), p05 is −0.11 and p04 −0.03, all under the 0.5-point floor of R16. The class interval compares the final with the corrupted model, not with the unplanted subject, so it does not test "better than unplanted". A plausible source, not tested: the p07 repairs pulled the decoder-8 matrices toward the parent (blind: 85 % toward it; Fable: the parent plus a shrunk SVD of the difference), and a pull toward the parent already helps this hand on healthy models (arm I, R18). No per-page held-out data for these finals against the unplanted model are in the repository, so the interval of that difference was not computed.

### Stage 4, healthy models (R18; `docs/TROCR_STAGE4_PREREG.md` with amendments 1–6; tables `docs/trocr/stage4_*.md`)
Exchange grid on practice (224 passes, 6.7 h on card 0): large gains; the largest are half-size whole-block moves (A decoder, all blocks at 0.5: −2.41; B −1.80 on practice), but full-size cells gain too, and half-size cells beat full-size ones almost everywhere. **Arm I** (one global interpolation toward the donor, α by practice): A α 0.6, discovery Δ −4.09 [−5.13, −3.10]; B α 0.3, −3.36 [−4.51, −2.23]; it beats all 56 cells per subject on practice, and each of the six cells per subject read on discovery (best discovery cell A −2.17, B −1.30).

| arm | A discovery Δ (vs arm I) | B discovery Δ (vs arm I) |
|---|---|---|
| P1 Sonnet 5.5, donor | −3.73 (+0.37) | 0 |
| P2 Fable 5.2, donor | −1.67 (+2.42) | −0.70 (+2.66) |
| P3 donor absent (Landlock) | 0 (both models) | Fable −0.70 (same `cross.o` ×1.15 edit); Sonnet crashed on its own program bug, counted 0 |
| blind, no passes | 0 | 0 |
| replay by a fresh programmer | −3.09 (+1.01) | −0.70 (same edit) |

Gate 4 is not met on either subject: no frozen model beats arm I. On A every kept edit is a pull toward the donor. On B the one donor-free edit (cross-attention output ×1.15 in all 12 layers, found by three Fable 5.2 sessions: one without donor access, one a fresh replay of P2's family, same weight digest) is real (five shams, best +0.10 and −0.11) and about a fifth of arm I's gain. **Confirmation half, B only (25–26.11.2026):** unedited B 29.83 %; the edit −2.06 [−2.86, −1.31] (best sham +0.07, so it confirms); arm I −7.36 [−9.19, −5.47] (replicates); edit minus arm I +5.30. "Below arm I" in stage 4 means worse than arm I with the difference interval above 0 (amendment 4, point 3); the stage-4 preregistration did not define it. Stage 5 defines it more widely (next section); stage-4 sessions are not re-classed by that definition.

### Stage 5, comparators (R19; `docs/TROCR_STAGE5_PREREG.md` with amendments 1–4; `docs/trocr/stage5_results.md`, `stage5_summary.md`, `stage5_reads.jsonl`)
Discovery-half Δ against the unedited subject (arm I: A −4.09, B −3.36); class by the preregistered rule (stage-5 preregistration, lines 48–58): **beats** = paired interval against arm I entirely below 0; **matches** = interval contains 0, own Δ below −0.5 and own interval below 0; **below arm I** = paired interval entirely above 0, including comparators with no gain of their own; **harms** = own interval entirely above +0.5; **unresolved** = none of these (no model is). The class is set at the setting level (three-seed mean).

| comparator | A | class | B | class |
|---|---|---|---|---|
| C4-small lr 1e-5 (1,194 lines, 5 epochs, 3 seeds) | −5.45 [−6.22, −4.66]; vs arm I −1.35 | beats | −5.53 [−6.77, −4.35]; −2.17 | beats |
| C4-small lr 5e-5 | −5.20 [−6.30, −4.20]; −1.10 [−2.49, +0.24] | matches | −5.65 [−7.27, −4.20]; −2.29 | beats |
| C4-big lr 1e-5 (BLB train side, 38,463 lines, 1 epoch, 3 seeds) | −9.38 [−10.51, −8.28]; −5.29 | beats | −11.28 [−13.09, −9.52]; −7.92 | beats |
| sibling average `sibavg7` (A and its six same-recipe siblings, uniform weights, no α; the best of 8 variants read on discovery) | −2.40 [−3.04, −1.78]; +1.69 [+0.95, +2.45] | below | – | – |
| sibling mean `sibmean` (six siblings, α 0.6 as in arm I) | −2.22 [−2.80, −1.63]; +1.87 [+1.13, +2.65] | below | – | – |
| ceiling, B toward `from-kurrent-v2` / `XVI-XVII` | – | – | −9.40 / −9.17; −6.04 / −5.81 | beats |

Seed sd of Δ 0.03 to 0.21; no setting harms; all 30 shams have intervals containing 0 (Δ −0.11 to +0.18). **Confirmation half:** A (28.11.2026): unedited 20.40 %, arm I −3.57 [−4.40, −2.72], `c4big-A-lr1e-5-s3` −10.00 [−11.36, −8.51], vs arm I −6.43 [−7.76, −5.03]. B (29.11.2026): `c4big-B-lr1e-5-s2` −15.87 [−18.75, −12.89], vs arm I −8.51 [−9.93, −6.97]. Arm I replicates on both subjects, and the one C4-big final read per subject keeps its class (beats). Single-pair averages (`sibpair`, one sibling at α 0.6) gain −1.20 to −1.52, 29–37 % of arm I (`stage5_summary.md`). C4-small, its other seeds and the other seeds of C4-big were not read on the confirmation half.

## 4. What the results support

- **Supported:** lineage recoverable from the weights (R15); the seed-null noise floor (R16); the donor does the repair work in the planted-defect control (R17); on healthy models no programmer edit beat arm I, and no edit was tried on top of it (R18); arm I replicates on unread lines for both subjects; retraining matches or beats arm I at every setting on discovery, and the selected C4-big final per subject beats it on the confirmation half (R19); the uniform average of A and its six siblings reaches about 60 % of arm I on A (−2.40 of −4.09; one variant of 8, chosen on discovery).
- **Not established:** that interpolation is "only" a weight-averaging or data effect (consistent with C4 and the sibling result, not tested further); that the remaining 40 % of arm I comes from the parent (one α, one parent, a hypothesis; `stage5_results.md` states it more strongly than this report does); that the programmers are beaten where no data or training exist (not tested); anything about other hands, other architectures or lines outside the BLB hand.

## 5. Limits

- One hand, two subjects, one donor each. Every gain is inside the BLB hand; that train side and held-out share the hand, so that the subjects are not adapted to it, is the reading in R19, an interpretation and not a tested result.
- **C4-big is not like for like:** 38,463 lines against the programmers' 1,194. Only C4-small compares at equal data. Cost: the stage-4 exchange grid took 6.7 h of card 0 (`stage4_discovery.md`). The C4-small training time per run is not recorded in the repository (the preregistration estimated 4–5 min; the training logs are on asteraix), so no training cost is claimed here; programmer session durations are in the run logs and are not summarised.
- **Unauditable independence:** the parents' own corpora (and so B's donor and practice independence) cannot be audited; the question to the model authors is open.
- **B's confirmation half has been used twice** (stage 4: unedited, the `cross.o` edit, arm I; stage 5: `c4big-B-lr1e-5-s2`); the intervals there are not independent of choices made in two sessions. A's half was used once (unedited, arm I, `c4big-A-lr1e-5-s3`).
- Intervals rest on 17 and 12 objects; the recoveries above 100 % (stage 3) are small excursions below the unplanted model, inside the noise floor, with an untested likely source (section 3, stage 3).

## 6. Ledger: deviations, incidents and approvals

Approvals are recorded as given. "Not seen" means the planning session could not read the instruction and relies on the session's statement.

| date | what | who approved, where recorded |
|---|---|---|
| 11.11. | Subjects A and B in parallel; stage-2 seeds and stage-5 retrain "through the trainer"; second architecture family at the end | Tobias, answers in the epic. Stage 2 and stage 5 ran the trainer's own script directly on card 0, nothing registered (epic status 15.11.; stage-5 plan decision 1) |
| 20.11. | Stage-4 decisions 1–7 | Tobias, "Defaults OK, go ahead" |
| 20.11. | Stage-4 amendment 1 (1,000 resamples in the grid; the missing same-recipe sanity pair; top-six discovery reads not yet approved), amendment 2 (the "norms" cell; ceiling comparators for B not run in that step, not excluded for good), amendment 3 (harness defect: the card gate read the watcher's state file inside the Landlock sandbox, PermissionError; gate moved into the runner, so a trainer job starting mid-session is no longer caught inside a session; first results of four A runs discarded and rerun) | preregistration amendments, merged; quoted approvals "Yes, discovery reads" (am. 2) and "Yes, A first" (am. 3), both 20.11. |
| 21.11. | Stage-4 amendment 4: shams, margins, replay on A; defines "below arm I" for stage 4 (point 3) | preregistration amendment, merged |
| 24.11. | Stage-4 amendment 5: the B sessions, the P3-Sonnet crash counted 0; process incidents: a blind agent printed pack files by shell, two agents had a grep of `wsp/session.py` refused (none saw held-out data) | "approved by Tobias, relayed by the planning session" (am. 5) |
| 14.11., 18.11. | Stage-2 amendment (mis-based stop limit); stage-3 amendment (model id of the second family, test count) | RESULTS R16, R17 |
| stage 4, amendment 1 | It said no same-recipe sibling exists on the host; the six seed-rerun checkpoints do exist | corrected in R18 (`2c2db73`) |
| 25–26.11. | Stage-4 amendment 6 and the B confirmation read (edit, arm I) | "Approved by Tobias in this session on 25.11.2026" (stage-4 preregistration, amendment 6); not seen by the planning session. PR #59 was merged on 26.11.2026 10:55 CET (merge f97f6ec); that the seed-null session did it itself is its own statement, not checkable from main, and the authorisation is not recorded in the planning session |
| 25.11. | Stage-5 plan decisions 1–6 | Tobias, "Take proposed defaults" |
| 26.11. | Stage-5 amendments 1 and 2: B's confirmation half had already been read once; the arm-I replay is A only; any further read of B's half is a second use; the stage-4 "sibling" statement corrected | preregistration amendments, merged |
| 26.11. (date not recorded in a file) | Stage-5 runs, stopping before the confirmation read | Tobias, "Yes, run stage 5" (quoted in RESULTS R19, undated; consistent with the runs of 26.11.) |
| 26.11. | Stage-5 amendment 3: first C4-big run crashed on a 3-pixel-high crop; 11 crops dropped (none in practice or held-out); rerun | preregistration amendment |
| 28.11. | A confirmation read | Tobias, "Read A only" |
| 29.11. | B confirmation read (`c4big-B-lr1e-5-s2`), second use of that half | requested by Tobias in the stage-5 session (amendment 4); R19 says he confirmed it afterwards to the planning session; no file dates that confirmation. The planning session had not approved the read when it ran |
| 28.11. | Duplicate-grid branch `claude/trocr-stage4-run` (two commits, never pushed) deleted by the seed-null session | not decided by Tobias; hash `a6a7ace`, which is not in the h1 checkout's object store, so which clone's reflog still holds it is not known |
| 30.11. | Stage-5 amendment 4 records both confirmation reads after the fact | preregistration, written after the reads |

## 7. Reproduction

- Runs: `runs/trocr-planted/`, `runs/trocr-seed-null/`, `runs/trocr-stage4/{A,B}` and the dated `runs/2026111*-trocr-*` folders; tables in `docs/trocr/`.
- Scripts: stage 3 `run_trocr_planted.py`, `run_trocr_programmer.py`, `trocr_stage3_classify.py`; stage 4 `trocr_stage4_{grid,followup,discovery,confirm}.py`, `run_trocr_stage4_session.py`; stage 5 `trocr_stage5_{train,read,zerocheck,summary,shams,confirm_A,confirm_B}.py` and `trocr_stage5_{c4,variants,shams}.sh`. Harness: `wsp/stage4.py`, `wsp/stage5.py`, `wsp/landlock.py`; tests `tests/test_stage5.py` (7 pass on h1).
- The 21 stage-5 final models (1.3 GB each) are in `~/atr-cache/trocr/stage5/` on asteraix; they are not in the repository. Model reads need asteraix (torch, GPU or CPU); h1 cannot rerun them.

## 8. Open items

The parents' corpora question to the model authors; the name of the class "below arm I" (confirm or rename); the second architecture family (Swedish and CATMuS fine-tunes), after the Bern chain.

Corrections still to be made outside this report (from `docs/trocr/stage6_report_factcheck.md`):
- `docs/RESULTS.md` R19 (line 430): the label "sibling average at α 0.6" mixes `sibavg7` (−2.40, no α) with `sibmean` (α 0.6, −2.22); R19's headline sentence repeats "beaten by retraining at every setting"; "explains" for "reaches".
- `docs/RESULTS.md` R18 (line 403): "all half-way moves".
- `paper/manuscript.md` 7.12 (on main, PR #63): the closing sentence of the retraining paragraph ("beaten ... at every setting"; "what remains for it"); "beats every cell of the grid"; "so much of what interpolation toward the parent gives is plain averaging"; the limits paragraph omits that B's retrained model was also read on the confirmation half.
- `paper/manuscript.md` 7.11 and elsewhere: items 5a to 5e of the check (rule description, three unhedged summary sentences about the uncorrected-pairs control, "30 of 37", Appendix A wording).
