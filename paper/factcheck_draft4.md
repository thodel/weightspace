# Fact-check for draft 4 of `paper/manuscript.md`

30 November 2026 (CET). Part of phase 4 of the audit (`docs/AUDIT_2026-11-14.md`, step 6).

**What was checked.** The sections that the fact-check of draft 3 (`paper/factcheck_draft3.md`) had not covered, and the passages added since: Sections 1 to 6 (with 6.6 to 6.8), 7.1 to 7.5, the reruns in 7.4 and 7.6, 8.1 to 8.3, 9.1, 9.2, the cross-vendor sentences of 9.3, Section 10, the Declarations and the appendices. Five separate model instances each read one part of the manuscript at commit `46a928b` against the reports, tables and JSON files of the repository and reported what did not match. The session that edited the manuscript then checked the findings rated medium or high against the source before changing the text.

**What was not done.** Nothing was recomputed from weights or from readings of the models; the machine used has neither. Section 7.12 was not checked again (it had its own check on 30 November, `docs/trocr/stage6_report_factcheck.md`). What cited works say was compared with the project's reading notes only, not with the publications.

**How to read the tables.** "Line" is the line of the manuscript at `46a928b`. "Done" says what draft 4 does about the finding.

## A. State of the findings of the draft-3 fact-check

All findings listed as open in the second addendum of `paper/factcheck_draft3.md` (14 November) were found fixed in the text at `46a928b`: N1, N2, N3 (9.3), findings 6, 7, 10, 12, 13, 15, 16, 17 and 18, the Table 1 line count, the stale sentence in 7.7 and the unexplained "47 models". One was left: "a week later" in 6.4 (six days), corrected in draft 4.

## B. Sections 6.1 to 6.5

About 150 claims checked, about 118 matched.

| Line | Finding | Source | Done |
|---|---|---|---|
| 168 | Table 3, Kurrent row: the conv and LSTM ranges (0.12 to 0.30, 0.26 to 0.27) are pooled over weights, the four Bern rows are block means per tensor with biases. Two definitions in one column; the Kurrent recurrent layers looked twice as mobile only because of that. | `docs/readings/diff_german-xix-v1__german-xix-blb-v1.md`, `docs/READINGS.md`, `docs/ZOO_SURVEY.md` T7 | Row set to the definition of the other rows (0.13 to 0.63; 0.14). Caption states the definition and gives the pooled values of all five pairs. |
| 174 | "in the four in-house parent-child pairs it rises by 0.16 to 0.57": figures over all rows; the low end is an artefact of 72 new rows. | `docs/ZOO_SURVEY.md` T6, correction of 30 Nov | 0.40 to 0.59 on shared rows for three pairs, `hertwig-v1` open; the all-rows range kept as the earlier figure. |
| 174 | "+0.53 to +0.55", "+0.52": all-rows figures. | `docs/SEED_NULL.md`, correction of 30 Nov | Said so; `hertwig-v2` +0.54 on shared rows; the five runs marked `[TODO]`. |
| 196 | "14 of 14 (7 of 7 public)": over all rows; on shared rows confirmed for 7 pairs. | `docs/ZOO_SURVEY.md` T6 | Both stated; the 7 open pairs marked `[TODO]`. |
| 196 | "13 of 14", "7 of 14 (3 of 7)": the proxy is inverted for the two Arabic-script pairs. | `docs/ZOO_SURVEY.md`, note of 30 Nov | 11 of 12 and 12 of 12; 7 of 12 (3 of 5 public; the public subset is counted from T5, the source does not state it). |
| 196, 190 | The 14 (and 16) documented pairs include `hertwig-v1` → `hertwig-v2`, which 6.3 calls sibling runs. | `docs/ZOO_SURVEY.md`, `docs/MODELS.md` | Stated at the first count. |
| 190 | "The other 22 models are singletons": the lineage table of the source lists 24 models in 7 lineages, which leaves 19. | `docs/MODEL_FAMILY.md` (its prose says 22, its table and `docs/family/weights.json` give 19) | 19. The source's sentence is corrected with a dated note. |
| 176, 196 | "The convolutional stack does not move less than the recurrent one": pooled over weights it does in 11 of 14 pairs, and between seeds in 10 of 10. | `docs/READINGS.md`, `docs/ZOO_SURVEY.md`, `docs/SEED_NULL.md` point 4 | Reworded: not supported as a trace of fine-tuning; both counts given. |
| 174 | "grow and lose bias only from the parent": the direction also appears between seeds, the size does not. | `docs/SEED_NULL.md`, correction of 30 Nov | "by a size seen only from the parent", with both ranges. |
| 156 | "the parent's most frequent confusion is an insertion of a space": true of the Bern parent; the Kurrent parent deletes the space. | `docs/BASELINES.md` | Both stated. |
| 154 | Table 2 caption: the Hertwig lines as "training lines of `combined-v1`". It was trained on their text with another page's image for 44 of 50 pages. | `docs/MODELS.md`, `docs/PHASE0_REPORT.md` | Stated. |
| 172 | "A reviewer pointed out that two independent runs … differ almost as much as the sibling pair": the reviewer compared the sibling pair with the true fine-tunes and asked for a null. | `paper/review/internal_review_2026-11-07.md` | Corrected. |
| 172 | "0.10 to 0.21 in individual convolutional blocks": the minimum is 0.094. | `docs/seed-null/readings.json` | 0.09 to 0.21. |
| 202 | "strongly inflated rare rows": the median norm ratio is 1.08; the bias fell by 0.74 at the median. | `docs/ZOO_SURVEY.md` T5 | Reworded with the bias figure. |
| 147 | Table 2, `hertwig-v1` 17.7: the value is 17.647. | `docs/baselines/bern-hertwig-train-300.json` | 17.6. |
| 134, 136, 160, 174, 178, 186, 190, 192, 194, 196, 198 | Eleven small points: pooling after three of four convolutions; the blank's row; index-wise comparison would not have failed in these pairs; which pairs share a model; epochs as well as learning rate; "every pair" for the fall of the other biases; the figure includes the sibling pair; one refused download and six days; the two models without a base named; the group norm among the identical parameters; "falls with depth" not monotone; "weakest rows"; "nothing was scored". | as cited in the agents' reports | All reworded. |

Not checkable here: the figures themselves, the trainer's job records, and everything that needs weights.

## C. Sections 6.6 to 6.8 and their repeats

About 115 claims checked, about 101 matched. No wrong number in 6.6 or in the seed-null paragraph of 6.8.

| Line | Finding | Source | Done |
|---|---|---|---|
| 226 | "All share architecture and tokenizer": two of the 13 (the pre-training root and a Swedish model) have another decoder configuration. | `docs/TROCR_READINGS.md` | Stated. |
| 228 | "every small fine-tune lies nearest its documented parent, two of them by a margin below 0.01": the two narrow margins (0.002, 0.009) belong to the two 20-epoch fine-tunes, and "nearest" holds among non-descendants. | `docs/TROCR_READINGS.md` | Rewritten. |
| 228 | "The decoder moves three to five times more than the encoder": the report's prose says so, its table gives 4.7 to 7.6 times (2.5 to 3 without the embedding). | `docs/trocr/readings_tables.md` T4 | "about five to seven times (2.5 to 3 without the embedding table)". The report's prose is not changed here. |
| 222, 259 | Steps past the child "are losses in every block but the last convolution": true of point estimates; a page interval excludes zero only for the second LSTM layer. "+0.39" is cited to 6.7, which did not give it. | `docs/viz/alpha-overlay-kraken-german-xix-blb-v1__blb-val-300.json` | Intervals added in 6.7 and 7.2; 6.7 now has the +0.39. |
| 222 | "up to 5.5 points" read as a number of the first run; it is from the 212 parent-trained lines of the repetition. | `docs/viz/README.md` | Reworded. |
| 222 | "costs from the third convolution on": the first LSTM layer's interval includes zero. | same | Stated. |
| 218 | "repeats the sweep of Section 7.2 at α = 0": 7.2 ran 0.5 and 1.5. | `docs/viz/README.md` | "with α = 0 added". |
| 218–220, 206–214 | Probe and atlas numbers come from the alignment that splits umlauts (about 0.7 % of characters); corrected in code on 30 Nov, not rerun. | `docs/viz/README.md`, note of 30 Nov; `wsp/atlas.py` calls the same function | Caveat and `[TODO]` in 6.7. |
| 15, 450, 468 | "beats that interpolation on both models" without the learning rate; "the weights recover lineage" unqualified. | `docs/RESULTS.md` R19, `docs/TROCR_READINGS.md` | Qualified. |
| 226 | "twenty public German datasets": no source calls all of them German. | `docs/MODELS_TROCR.md` | "most of them German". |

Not checkable here: recomputation from weights; the six CERs of the TrOCR seed null have no committed per-run file in `docs/trocr/`.

## D. Sections 7.1 to 7.5 and 8.1 to 8.3

About 430 claims checked (each table cell once), about 405 matched. Tables 6 and 8 were recomputed from the stored per-line counts. The paragraph on the reruns of Session 2 matches its sources in every number.

| Line | Finding | Source | Done |
|---|---|---|---|
| 238 | "A resampling by page … has not been done": done on 7 Nov for both sessions and the sweep. | `docs/controls/cluster_intervals.md` | Rewritten (audit E3). |
| 242 | "Before any edit we measured …": the sweep ran after Session 1 and before Session 2. | commits `017e7d8`, `4b6f567`; `docs/PHASE1_REPORT.md` | Stated. |
| 293–303, 438 | Session 2 has two records of its expectations: the preregistration file (as in Table 7) and the predictions the program logged, which for H1 and H7 are conditional gains (H7: −0.5 to −2 points; measured −0.42). Both entered the repository in one commit. | `runs/20261106-bern-combined-v1-b10-1/preregistration.md`, `log.jsonl` | Stated in 7.4 and 8.1. |
| 320 | Reruns "with the same … budget and keep rule": the rerun programmers wrote programs in rounds and saw earlier results; a first Fable 5.1 attempt was set aside before any pass; the readings given to every programmer named the interpolation along the parent axis as an untested idea. | `docs/KRAKEN_S2_FABLE.md`, `docs/KRAKEN_S2_FABLE52.md`, `docs/XVENDOR_REPORT.md` | All three stated in 7.4; the rounds also in Section 10 and Appendix B. |
| 320 | "All four kept a move … toward the parent": Gemini and GPT kept blends that give the sibling more weight than the parent (50/20/30 and 35/30/35). | `docs/XVENDOR_REPORT.md`, `docs/s2_repeats.json` | "a move that gives weight to the parent"; the blends given; the abstract, RQ2, 9.1, 9.2 and the conclusion follow. |
| 320 | "Thirty-five shams" placed before the repeats: 20 belong to the four runs, 15 to the repeats. | reports of the reruns | Reworded. |
| 345 | "the absence of a kept edit in the first two sessions": they kept two and one. | run summaries | Reworded (audit E3). |
| 446 | "the 428 collapsed lines … were defects of the held-out set": 286 were, 142 were false alarms of the test. | `docs/PHASE4_REPORT.md` | Stated. |
| 277 | Practice interval of Session 1, [−0.34, +0.30], is the session's 500-resample value; with 2,000 it is [−0.32, +0.31]. | `docs/controls/cluster_intervals.md` | Both given. |
| 253, 271, 273, 289 | Table 4 one bound (+0.25 → +0.24); Table 5 "a tie reverts" and "as the step above"; Table 6 caption 9.553 before (9.554). | baseline and run files | Corrected. |
| 236, 263, 318, 324, 436, 438, 442 | Seven small points: object-level held-out sets (pages for Bern); the notes on a further blank size; the harness bug touched two edits; one archived model, not several; the factor 25 to 50 holds for practice only; 16 hypotheses registered, 15 tested; margins on the reduced held-out set, step 0.113, "every confusion table". | as cited in the agents' reports | All reworded. |

Not checkable here: the per-hand practice columns of Table 7 (per-pass readings are not committed); that predictions preceded the first pass (same commit as the results, now stated in 3.2).

## E. Sections 1 to 5 and the Declarations

About 240 claims checked (49 citation keys, 24 cells of Table 1), about 205 matched. Section 3.1 agrees in every figure with a saved copy of the blog post; the copy lies outside the repository.

| Line | Finding | Source | Done |
|---|---|---|---|
| 59 | Table 1: parent of `german-xix-v1` "to be confirmed". | `docs/MODELS.md` (confirmed 13 Nov) | `bohemian_19th`. |
| 88 | "Only the round trip, the parent and the interpolation were run. The others are open": all were run later, each for some subject. | `docs/CONTROLS_REPORT.md`, `docs/C4_RETRAIN.md` | Rewritten with where each is reported (audit E3). |
| 78, 80 | Sandbox "without … training data", held-out set "never seen": the practice set is training data, and the sandbox did not hide held-out files in these sessions. | `docs/DESIGN.md`, audit B3 | "without network access and without an optimiser"; disclosure with the scan of 305 programs. |
| 86, 517 | Programmers of the controls given as Sonnet (and Opus, Haiku) only. | reports of the reruns | Completed in 3.2 and in the Declarations. |
| 515 | "the sparse differences are [in the repository]": omitted where an edit touches every weight (41 run folders). "decide whether the six model files can be deposited": two are public, one private. | `runs/*/DIFF_OMITTED.txt`, `docs/MODELS.md` | Both stated. |
| 108 | `ty_scene_2023` listed under CTC recognisers; its six models have attention decoders. | reading notes | Sentence restructured. |
| 108, 118, 114, 124, 26 | Five statements about cited works stronger than the reading notes: "only one study" (one candidate paper read in abstract only); blank-dominated CTC output "shown in speech recognition" (Zeyer: proof and simulation); "about five characters" (up to); "in language models" (also vision models); the paraphrase of the humanities introduction. | `docs/related_work/notes/` | Reworded to what the notes support. |
| 86 | CPU "because the program requests it"; the GPU variable "not ruled out as a template"; 20 seconds for both sessions. | `wsp/run.py` at `c093059`, session logs | Corrected (default device; fixed string; 20 and 14 seconds). |
| 15, 24, 33, 47, 62, 64, 66, 78, 88, 104 | Ten small points of wording and cross-reference. | as cited in the agents' reports | All reworded. |
| refs | "Chaqué" for Chagué; publisher "2021" in `terras_inviting_2021`; three `@misc` entries with a `journal` field. | `paper/references.bib` | Corrected in the file. |

Left open: the novelty claim of 5.4 must be rechecked against the databases the search could not reach (`docs/RELATED_WORK.md` says so); `amirgaliyev_comparative_2026` should be read in full before submission; the entries `karamolegkou_reading_2026` (title) and `liang_visual_2026` (author list) differ from the reading notes and need a look at the sources; what the background works of Sections 1 and 5.3 say has no reading notes.

## F. Sections 7.6 (other programmers), 9, 10 and the appendices

About 240 claims checked, about 200 matched.

| Line | Finding | Source | Done |
|---|---|---|---|
| 462 | "in all 11 pairs of the survey", "in at most 3 of 10 seed pairs": superseded (audit E4, C4). | `docs/ZOO_SURVEY.md`, `docs/SEED_NULL.md` | Rewritten with the sizes. |
| 505 | "30 of 37 downloadable models". | `docs/ZOO_SURVEY.md` | Corrected upstream on the same day; kept. |
| 532 | A.1 "the retraining on corrected data … was not run". | Section 7.11 | Rewritten: continued training gained 1.30 and 2.22 points on the Hertwig lines; the run from the parent was not made. |
| 360, 478, 511 | The diffuse noise "repaired by interpolation … by two of four models": GPT's repair has no interpolation (two bias edits and a correction of the first convolution, all referring to the parent). | `runs/20261126-planted-k9-noise-all-10pct-a-o1-b10-1/log.jsonl` | Corrected in 7.6, 9.2 and the conclusion. |
| 464 | "freezability is not additive" stated across the family and not reported in 7.10: it rests on one pair, on practice and confirmation lines. | `docs/MODEL_FAMILY.md` | Reported in 7.10; 9.1 limited to that model. |
| 503 | "Non-interactive programs": the reruns and one adapter replicate ran in rounds. | reports of the reruns, `docs/PHASE5_FABLE_REPORT.md` | Stated in Section 10, RQ2 and Appendix B. |
| 505 | "nor was a retraining … for the other families": the TrOCR models were retrained. "a second attempt per planted-defect cell": other models were run. | `docs/RESULTS.md` R19, `docs/XVENDOR_REPORT.md` | Reworded. |
| 532 | "168 pages, of which the 44 mismatched Hertwig pages are 26 percent": 151 training pages, 40 of them mismatched. | `docs/C4_RETRAIN.md`, `docs/C4_UNCORRECTED.md` | Corrected. |
| 493 | "neither of two sessions": five sessions kept an edit, three distinct edits. | `docs/RESULTS.md`, `docs/XVENDOR_REPORT.md` | Corrected, also in the abstract and the conclusion. |
| 466, 467, 497 | Three comparisons loosely worded: the retraining's gain "larger" than the reruns' on the Hertwig pages (it is about the same); distances cited to 6.4, which gives cosines; "beat every edit" (not a paired comparison) and "the best edit" (the preregistration names the interpolation edit). | as cited | Reworded. |
| 560–575 | Appendix B incomplete: no row for the adapter track, the first block-exchange rule, the added planted defects, pass counting, the TrOCR amendments, the reruns in rounds, the second proposed amendment, or the corrections of 29 and 30 Nov. Three rows imprecise (keep rule, date and scope of the page intervals, the 1,718 lines). | `docs/PROTOCOL.md`, `protocol/docs/amendments.md`, the reports | Fifteen rows added, three corrected. The TrOCR amendments are summarised in one row, not listed singly. |
| 360, 463, 477, 478, 480, 501, 506, 530, 536, 552, 558, 564, 568 | Thirteen small points of wording. | as cited in the agents' reports | All reworded. |

## G. Disagreements inside the sources, found on the way

Not changed in this pass unless noted; for phase 5 of the audit.

- `docs/MODEL_FAMILY.md` says "the other 22 models are singletons"; its own table and `docs/family/weights.json` give 19. A dated note is added there.
- `docs/TROCR_READINGS.md` and `docs/RESULTS.md` R15 say the decoder moves "3 to 5 times" more than the encoder; table T4 gives 4.7 to 7.6 times. A dated note is added to `docs/TROCR_READINGS.md`.
- `docs/RESULTS.md` R5 still gives the blank-bias count of the first 30-model run ("11 of 11") without a note.
- `docs/RELATED_WORK.md` says kraken's default has "three convolutional layers"; the specification and the reading note list four.
- `docs/MODELS.md` gives the kraken+ figures of the earlier project (11,097,600 of 15,193,853); the manuscript's figures are those of the probe checkpoint (`docs/RESULTS.md` R1).
- `docs/CONTROLS_REPORT.md` section 8 gives 418 lines in one place and 372 in another for the margins; `docs/controls/margins.json` has 418.
- `docs/PHASE1_REPORT.md` says the sandbox command had an empty `CUDA_VISIBLE_DEVICES`; the run summaries have `0`.
- `docs/READINGS.md` says the rare rows of `combined-v1` "grew by 40–100 %"; the table of that reading gives 31 to 73 percent for the twelve rows that moved most.
- The audit's E7 says `gt-fraktur-heldout` shares 10 documents with its practice set; counted from the lists it is 9 of 10.

## H. What draft 4 still owes

- Five numbers that need the weights or the stored readings (marked `[TODO]`): the blank bias on shared rows for the five seed runs and for seven survey pairs; the abbreviation counts and intervals of the three incunabula candidates on 2,614 lines, and with them the second candidate's verdict; the clean and the corrupted adapter on 61 pages; the probes and the atlas with the corrected alignment.
- The changes of this pass were made by the session that edited the text and were not read again by a second instance.
