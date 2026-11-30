# Fact-check of docs/TROCR_REPORT.md (draft dffbe7f, 30.11.2026 CET) against main

Checked 30.11.2026 (CET) by the fact-check session. Read-only: nothing in the repository was edited, committed, pushed or merged; no asteraix run; no test run (test counts are `def test` counts).
Sources are `origin/main` at 4352473 (the draft's base is 856bbbf; the TrOCR result files, preregs, RESULTS R15-R19 and the stage-5 amendments 1-4 are unchanged between the two). Line numbers are those of the file on main; "R:n" is the line of `docs/TROCR_REPORT.md` as on the draft branch. `RESULTS.md:n` is the line of docs/RESULTS.md. Paths without a directory are in `docs/trocr/` or `docs/`.
Verdicts: OK, mismatch (correct value), unsupported (no source in main), overstated.

## 0. Summary

- Almost every number matches: C0, stage 1-3, all stage-4 and stage-5 tables, both confirmation reads, seeds, sham ranges, steps, counts. 7 mismatches in the numbers or the sources (M1-M7), 3 further wording problems (M8-M10), 6 over-claims (O1-O6), and gaps in the ledger.
- The two that change a sentence of the answer: (M1) "beaten by retraining ... at every setting that was run" is wrong, the preregistered class of C4-small lr 5e-5 on A is "matches" (stage5_results.md:21 itself says "matches or beats"); (M2) the confirmation half was read only for the one selected C4-big seed final per subject, not for "the retrains" or C4-small.
- The sibling-average row mixes two variants (M3). The keep rule is misquoted (M4). One cost number has no source (M6).
- Section 7.11 of the manuscript (item 5): all numbers match `docs/C4_RETRAIN.md`, R11 and R14, except one description of the reading rule (5a). The control paragraph is correct and hedged; three summary sentences elsewhere are not hedged (5c).
- paper/manuscript.md section 7.12 (on main) repeats M1, M3, O1 in nearly the same words; fix it together with the report.

## 1. Mismatches first

| # | claim | report line | source file:line | verdict |
|---|---|---|---|---|
| M1 | "Weight-space programming on these models is therefore beaten by retraining on the practice material at every setting that was run" (also R:14 "continued training ... beats arm I on both subjects") | R:14, R:16, R:69 | stage5_results.md:21 ("matches or beats arm I on both subjects at every setting"); stage5_results.md:8 and stage5_summary.md:30 (C4-small lr 5e-5, A: −5.20, vs arm I −1.10 [−2.49, +0.24], class **matches**); RESULTS.md:428; TROCR_STAGE5_PREREG.md:55 (matches = diff interval contains 0) | mismatch. Correct: "matches or beats arm I at every setting; beats it at the primary rate (lr 1e-5) on both subjects, and at 5e-5 on B; matches it at 5e-5 on A". Programmer results were compared with arm I, never paired directly with C4 (the statement is transitive, say so) |
| M2 | "Arm I and the retrains replicate on the confirmation half"; "retraining beats arm I on both subjects on discovery and confirmation" | R:14, R:69 (R:65 is correct) | stage5_confirmation_A.md:11-14; stage5_confirmation_B.md:13-16; TROCR_STAGE5_PREREG.md:64-65 (arm I plus at most one other model per subject); Am4 :121-123 | mismatch. Only one retrain per subject was read on the confirmation half: `c4big-A-lr1e-5-s3` and `c4big-B-lr1e-5-s2`, a seed final each, class "beats". C4-small (either rate) and the other seeds were not read there. Correct: "arm I replicates on both subjects; the selected C4-big final keeps class beats" |
| M3 | Sibling-average row: "A, six same-recipe siblings, α 0.6: −2.40 [−3.04, −1.78]; vs arm I +1.69 [+0.95, +2.45], below"; "about 60 % of arm I" | R:62, R:14, R:69-70 | stage5_summary.md:18-19, 20-25; stage5_results.md:10-12; TROCR_STAGE5_PREREG.md:24; RESULTS.md:430-431 | mismatch. −2.40 is `sibavg7`, the **uniform average of A and the six** (no α; about 6/7 of the way to the mean), and the best of 8 variants read on discovery. The α 0.6 variant is `sibmean`: −2.22 [−2.80, −1.63], vs arm I +1.87 [+1.13, +2.65] (54 % of arm I). `sibpair` (one sibling, α 0.6): −1.20 to −1.52 (29-37 %). "About 60 %" (58.7 %) holds for sibavg7 only. R19 (RESULTS.md:430) carries the same conflation |
| M4 | Keep rule "interval entirely below −0.005 and Δ at most −0.5, the seed-null noise floor" | R:23 | TROCR_STAGE4_PREREG.md:27 (keep rule); :73 (class gain: Δ ≤ −0.5, interval below 0); RESULTS.md:395 | mismatch. The keep rule is only: a pass since the edit and the page-clustered paired interval of CER(after) − CER(last kept) entirely below −0.005 (a CER fraction, = 0.5 points, the seed-null floor), 2,000 resamples, on the lines the donor did not train on. "Δ ≤ −0.5" is the class "gain" of section 7, not part of the keep rule; −0.005 and −0.5 are the same threshold in two units |
| M5 | "Practice and held-out are disjoint by object (`docs/trocr/audit_trained_overlap_1200.json`)" | R:21 | data/practice/overlap-trocr-blb-train-1200.json (0 shared documents, 0 keys, 0 exact lines of 20+ characters); data/heldout/overlap-blb-eval-hand-trocr-practice.json; STAGE0.md:99 (0 shared objects, 0 shared pages); TROCR_STAGE4_PREREG.md:23 | wrong file cited. `docs/trocr/audit_trained_overlap_1200.json` audits practice and held-out against the parents' training data (`clean`: true, plus a `not_auditable` list). The claim itself is OK |
| M6 | "C4-small about 2.3 min of training per run (12 runs)" ("cost as measured") | R:75 | not in main. TROCR_STAGE5_PREREG.md:87 and TROCR_STAGE5_PLAN.md:62 estimate about 4-5 min; stage5_reads.jsonl `seconds` are *read* times (c4small-A-lr1e-5-s1: practice 123.5 s, discovery 103.1 s); training logs are on asteraix only | unsupported. Contradicts the report's own header ("where a number has no source here it is not used"). Cite the log or drop it |
| M7 | "Exchange grid ... large gains, all of them half-way moves toward the other model" | R:42 | stage4_grid.md:11-16 (A: dec_all@1.0 −1.68 [−2.17, −1.18], enc.04@1.0 −0.89, enc.03@1.0 −0.72); stage4_grid.md:26-29 (B: dec.11@1.0 −1.41 [−1.93, −0.84]); stage4_discovery.md:27-30, 39 (three of A's top six and one of B's are full-size); RESULTS.md:403 | mismatch (inherited from R18). Correct: the largest are half-size whole-block moves (A dec_all@0.5 −2.41, enc_all@0.5 −1.90; B dec_all@0.5 −1.80), but full-size cells also gain; "half-size cells beat full-size ones almost everywhere" is the supported sentence |
| M8 | "Open item: one recovery above 100 % (p07) is unexplained" | R:39, R:78 | stage3_classes.md:31-36 (p07: 100 % ad, 115 % b, 110 % f); stage3_classes.md:19, 21, 24 (p05: 101 % in three arms); RESULTS.md:397 (names p07 in the blind and Fable arms) | imprecise. p07 recovers 115 % (blind) and 110 % (Fable); p05 is also 101 % (three arms). "One recovery" should read "p07 in two arms (115 %, 110 %); p05 101 %" |
| M9 | "(cross-attention output ×1.15 in all 12 layers, found by three independent sessions)" | R:52 | stage4_B_results.md:8, 10, 12, 14; RESULTS.md:415 | overstated. The three are P2, P3-Fable (no donor) and R, the replay of P2's family: all Fable 5.2; R was designed as a replay. Correct: "three Fable 5.2 sessions, one without donor access, one a fresh replay, same weight digest" |
| M10 | Class gloss "below arm I (a gain whose paired interval against arm I is above 0)" is used for stage 4 and for stage 5 | R:52 (stage 4); R:57-63 (stage 5) | TROCR_STAGE4_PREREG.md Am4(3) :121 (stage-4 gap, "worse than arm I with the difference interval above 0"); TROCR_STAGE5_PREREG.md:54 and :58 (stage-5 definition: diff interval entirely above 0, includes comparators with no gain; "adds nothing to section 7 of stage 4, stage-4 sessions are not re-classed") | OK for stage 4, incomplete for stage 5. State the stage-5 definition (wider) where the stage-5 table uses "below", and that the stage-4 sessions are not re-classed by it |

## 2. Over-claims and unsupported statements (item 4)

| # | statement | report line | what the files support | verdict |
|---|---|---|---|---|
| O1 | "What remains for it is the case in which no data and no training are available" | R:16 | Nothing was run on that case. Donor-free sessions: A nothing kept (RESULTS.md:411, stage4_A_results.md:9-10); B one small edit (+0.70 on discovery) that confirms (stage4_B_confirmation.md:8, 18); stage 3 no donor repaired 1 of 8 (RESULTS.md:395). The sentence is an interpretation, not a result. Same sentence in paper/manuscript.md 7.12 | unsupported as a conclusion; mark as interpretation or delete |
| O2 | "a sibling average explains about 60 % of arm I on A" | R:69 | "reaches about 60 %" (RESULTS.md:421 title; stage5_results.md:21). "Explains" asserts a mechanism. The report correctly lists the remaining 40 % as a hypothesis (R:70); stage5_results.md:21 says "the remaining 40 % or so is something the parent gives that siblings do not", which is stronger than the report. See M3 for the variant | overstated: use "reaches" |
| O3 | "Every gain is inside the BLB hand, where train side and held-out share the hand" stated as fact; R:79 calls the same reading "an interpretation, not a tested result" | R:74 vs R:79 | stage5_results.md:21 gives it as the reading ("what it measures is that the held-out hand is close to the train side's hand"); no test of the hand's similarity exists | inconsistent within the report: make R:74 an interpretation too |
| O4 | "[arm I] beats every exchange cell" | R:13, R:42 | On practice arm I beats all 56 cells per subject (stage4_discovery.md:9-17 vs stage4_grid.md:11, 26: −4.44 vs −2.41 on A, −4.70 vs −1.80 on B). On discovery only the top six cells per subject were read (TROCR_STAGE4_PREREG.md Am2 :107-108; stage4_discovery.md:25-30, 37-42) | imprecise: "every cell on practice and every one of the six read on discovery" |
| O5 | "The lineage of the family is recoverable from the weights, the encoder separating it best (R15)" | R:11 | RESULTS.md:385: MST recovers 4 of 6 documented edges; nearest parent on weight matrices only after a pooling "chosen after seeing the data (exploratory)"; two margins tiny (0.228 vs 0.230). TROCR_NULLS.md:48: same-recipe sibling (0.108) is farther than the parent (0.088), so direction readings cannot separate finer than "same recipe or not" (RESULTS.md:389). R:33 has these caveats, R:11 and R:69 do not | overstated in §0 and §4; carry the caveats ("exploratory, 4 of 6, not finer than same recipe") |
| O6 | "on healthy models a programmer does not add to one interpolation (R18)" | R:69 | R18 shows no frozen model *beats* arm I (RESULTS.md:415). No run tests an edit on top of arm I, and the donor-free B edit is real and confirmed (stage4_B_confirmation.md:18) | reword: "no edit beats arm I; none was tried on top of it" |

Checked and consistent with the sources (not over-claimed): "one hand, two subjects" (R:74), "C4-big is not like for like: 38,463 lines against 1,194" (R:75), "B's half used twice / A's half used once" (R:77; stage5_confirmation_B.md:5, PREREG:122), "interpretation of arm I as a weight-averaging or data effect is a hypothesis only" (R:70; PREREG:60 wrote that reading in advance, the report is more cautious than the prereg), "unauditable independence" (R:76; STAGE0.md §8 item 4 as cited by RESULTS.md:397), "intervals rest on 17 and 12 objects" (R:78).

## 3. Class wording against the stage-5 prereg (item 2)

| wording | report line | source | verdict |
|---|---|---|---|
| beats = diff interval entirely below 0 | R:59-61, 63 | TROCR_STAGE5_PREREG.md:53 | OK. C4-small A lr1e-5 diff [−2.46, −0.30] (stage5_summary.md:28); B both rates, C4-big both, ceilings: all diff intervals below 0 (stage5_summary.md:57-61, 55-56) |
| matches = diff interval contains 0, own Δ below −m, own interval entirely below 0 | R:60 | PREREG:55 | OK: A lr 5e-5, diff [−2.49, +0.24], own [−6.30, −4.20] (stage5_summary.md:30) |
| below arm I = diff interval entirely above 0 (also comparators with no gain) | R:62; R:52 gloss | PREREG:54 | OK for sibavg7 (diff [+0.95, +2.45]); gloss incomplete, see M10 |
| harms (own interval entirely above +m) | R:65 "no setting harms" | PREREG:52; stage5_results.md:16 | OK |
| unresolved | not used | PREREG:56 | OK (no model is unresolved; none appears) |
| classes taken at the arm level (3-seed mean) for C4 settings; every single seed has its setting's class except the three A lr 5e-5 seeds, which are "matches" as the setting is | R:59-61 | PREREG:45; stage5_results.md:16 | OK |
| "class by the preregistered rule" | R:55 | PREREG:48-58 | OK |

## 4. Numbers that match (item 1), file:line

| claim | report line | source file:line | verdict |
|---|---|---|---|
| C0 on blb-eval-hand: A 19.74, parent 19.83, B 26.41 | R:20 | c0_summary.json:131, 162, 193 (0.19736, 0.19827, 0.26406); STAGE0.md:124-126 | OK |
| Practice 1,194 lines, 759 pages, 216 documents; held-out 2,272 lines; halves 17 obj / 1,147 lines and 12 obj / 1,125 lines | R:21 | RESULTS.md:401; TROCR_STAGE4_PREREG.md:21-24; data/practice/overlap-trocr-blb-train-1200.json | OK |
| Pinned generation: beam 4, 256 tokens, no-repeat-3, length penalty 1.0, early stopping, float32, batch 8 | R:22 | TROCR_STAGE4_PREREG.md:26 | OK |
| Where it ran: card 0 only, 12 GB free, no trainer job waiting, card 1 never, nothing registered | R:24 | TROCR_STAGE5_PREREG.md:79-80; TROCR_STAGE4_PREREG.md:86 | OK (h1 has no torch: not checkable from the repo) |
| Landlock no-donor rule in stage 4; split by object | R:28 | TROCR_STAGE4_PREREG.md:22, Am3 :113-117; RESULTS.md:395 ("enforced by the brief" is stage 3) | OK |
| Stage 1: 13 models (7 + 6); MST 4 of 6; kurrent 0.228 vs 0.230; pooler exact marker; decoder 3-5x; Gate 1 | R:33 | RESULTS.md:385; TROCR_READINGS.md:16 | OK |
| Stage 2: 20.04 mean seeds 1-5, sd 0.14, range 19.93-20.26, recorded 19.74; cosines 0.36 / 0.19; <0.5 points noise; limits; six checkpoints used in stage 5 | R:36 | RESULTS.md:389; TROCR_NULLS.md:44; TROCR_STAGE5_PREREG.md:75 | OK. "Gate 2 passed": TROCR_NULLS.md:44 and RESULTS.md:389 give a qualified outcome (magnitude and depth usable as hypotheses, direction not); EPIC_TROCR_TRACK.md:122 says passed |
| Stage 3: 14 planted models (13 defects + 1 null), core eight with descriptions, with donor 7, without donor 1 (p06), blind 7, Fable 7 + p10 partly 26 %, rule list 4, scale search 0, no harmful keep, p10 repaired by no arm, Gate 3 met | R:12, R:39 | RESULTS.md:393, 395, 397; stage3_classes.md:3-8, 19-24, 45-50 (p10 f: 26 %, partly); baseline_results.md:32 (unplanted 19.74) | OK |
| Stage 4 arm I: A α 0.6 −4.09 [−5.13, −3.10]; B α 0.3 −3.36 [−4.51, −2.23]; best cells A −2.17, B −1.30; 224 passes, 6.7 h | R:42 | stage4_discovery.md:25, 31, 38, 43; TROCR_STAGE4_PREREG.md:101; RESULTS.md:403 | OK (but see O4, M7) |
| Stage 4 table: P1 A −3.73 (+0.37), B 0; P2 A −1.67 (+2.42), B −0.70 (+2.66); P3 0 / Fable −0.70, Sonnet crash counted 0; blind 0/0; replay A −3.09 (+1.01), B −0.70 | R:44-50 | stage4_A_results.md:7-12; stage4_B_results.md:7-12; RESULTS.md:409-413 | OK |
| Gate 4 not met on either subject; on A every kept edit a pull; B edit about a fifth of arm I (0.70 / 3.36); five shams best +0.10 and −0.11 | R:52 | stage4_A_results.md:16; stage4_B_results.md:14-18; RESULTS.md:415 | OK |
| B confirmation: unedited 29.83; edit −2.06 [−2.86, −1.31]; best sham +0.07; arm I −7.36 [−9.19, −5.47]; edit minus arm I +5.30; 25-26.11. | R:52 | stage4_B_confirmation.md:7-16; RESULTS.md:419 | OK |
| "the stage-4 preregistration did not define 'below arm I'" | R:52 | TROCR_STAGE4_PREREG.md Am4(3) :121; RESULTS.md:417 | OK |
| Stage 5 table: C4-small 1e-5 A −5.45 [−6.22, −4.66], vs arm I −1.35; B −5.53 [−6.77, −4.35], −2.17; lr 5e-5 A −5.20 [−6.30, −4.20], −1.10 [−2.49, +0.24]; B −5.65 [−7.27, −4.20], −2.29; C4-big A −9.38 [−10.51, −8.28], −5.29; B −11.28 [−13.09, −9.52], −7.92; ceilings −9.40 / −9.17, −6.04 / −5.81; sibavg7 −2.40 [−3.04, −1.78], +1.69 [+0.95, +2.45] | R:59-63 | stage5_results.md:7-14; stage5_summary.md:18, 26-31, 55-62; RESULTS.md:427-433 | OK (row labels: see M3) |
| C4-small 1,194 lines, 5 epochs, 3 seeds; C4-big 38,463 lines, 1 epoch, 3 seeds | R:59-61 | TROCR_STAGE5_PREREG.md:22-23; Am3 :115 (38,474 → 38,463, 4,808 steps) | OK |
| Seed sd 0.03 to 0.21; no setting harms; all 30 shams contain 0, Δ −0.11 to +0.18 | R:65 | stage5_results.md:16-17; stage5_summary.md:29, 31, 58, 60, 62; :37, :68 | OK |
| Confirmation A (28.11.): unedited 20.40, arm I −3.57 [−4.40, −2.72], c4big-A-s3 −10.00 [−11.36, −8.51], vs arm I −6.43 [−7.76, −5.03] | R:65 | stage5_confirmation_A.md:9-11 | OK |
| Confirmation B (29.11.): c4big-B-s2 −15.87 [−18.75, −12.89], vs arm I −8.51 [−9.93, −6.97] | R:65 | stage5_confirmation_B.md:13 | OK |
| B's half used twice, A's once; 17 and 12 objects | R:77-78 | stage5_confirmation_B.md:5; TROCR_STAGE5_PREREG.md:122 | OK |
| 21 stage-5 finals, 1.3 GB each | R:104 | stage5_results.md:23; TROCR_STAGE5_PREREG.md:75, 81 | OK |
| Scripts, harness files, run folders listed in §7 | R:102-103 | all exist on origin/main (checked by name); tests/test_stage5.py has 7 `def test` | OK (pass status not re-run; the h1 run is the report's own statement) |

## 5. Ledger (section 6, item 3)

Rows "not seen" were left as they are. Everything below is checked against main only.

| report line | what the report says | source | verdict |
|---|---|---|---|
| R:87 | 11.11. Tobias: A and B in parallel; stage-2 seeds and stage-5 retrain "through the trainer"; second family at the end; later run directly | EPIC_TROCR_TRACK.md:113-118 (answers, Tobias, 2026-11-11), :122 (status 15.11.); TROCR_STAGE5_PLAN.md:80 (decision 1); TROCR_STAGE5_PREREG.md:3 | OK |
| R:88 | 20.11. stage-4 decisions 1-7, "Defaults OK, go ahead" | RESULTS.md:401; TROCR_STAGE4_PREREG.md:22, 30 | OK |
| R:89 | 20-24.11. stage-4 amendments 1-5: 1,000 resamples; "norms" cell; ceiling comparators for B excluded; harness defect; four A runs discarded and rerun | TROCR_STAGE4_PREREG.md:100 (Am1 20.11.), :104 (Am2 20.11.), :113 (Am3 20.11.), :119 (Am4 21.11.), :123 (Am5 24.11.) | dates OK. Content mapping loose: "ceiling comparators for B excluded" is Am2 item 3 (:109, "not run in this step", not a permanent exclusion); Am1 also records the missing same-recipe sanity pair and that top-six discovery reads were not yet approved; Am4 (21.11.) is shams, margins, replay on A; Am5 (24.11.) is the B sessions and the P3-Sonnet crash (:125) |
| R:90 | stage-4 amendment 1 said no same-recipe sibling exists; corrected in R18 (2c2db73) | TROCR_STAGE4_PREREG.md:101; RESULTS.md:417; TROCR_STAGE5_PREREG.md:107 (Am2 point 4); commit 2c2db73 (26.11.2026 14:54 UTC = 15:54 CET) changes the R18 reading paragraph | OK. Note the stage-4 prereg text itself is not amended; the correction lives in R18 and in stage-5 Am2 |
| R:91 | 25-26.11. stage-4 Am6 and B confirmation read; approval stated by Tobias in the seed-null session; that session also merged PR #59 itself | TROCR_STAGE4_PREREG.md:127-131 ("Approved by Tobias in this session on 25.11.2026"); RESULTS.md:419; merge f97f6ec "Merge pull request #59" 26.11.2026 10:55:28 CET | approval OK. "That session merged PR #59 itself": not verifiable from main (the merge commit's author is "Tobias Hodel", as for every session commit); only the time is checkable |
| R:92 | 25.11. stage-5 plan decisions 1-6, "Take proposed defaults" | TROCR_STAGE5_PREREG.md:3; RESULTS.md:423 | OK |
| R:93 | 26.11. stage-5 runs, "Yes, run stage 5" | RESULTS.md:423 (quote, no date) | date unsupported. Consistent with 26.11. (C4-small and variants had run before the 18:26 crash of 26.11., TROCR_STAGE5_PREREG.md:111-113) but no file dates the approval |
| R:94 | 26.11. Am3: first C4-big run crashed on a 3-pixel crop; 11 crops dropped (none in practice or held-out); rerun | TROCR_STAGE5_PREREG.md:109-115 | OK (the crash time "18:26" there carries no zone label) |
| R:95 | 28.11. A confirmation read, "Read A only" | stage5_confirmation_A.md:3; PREREG Am4 :121 | OK, 16:38-16:42 CET |
| R:96 | 29.11. B read (`c4big-B-lr1e-5-s2`), second use; requested by Tobias in the stage-5 session; "confirmed to the planning session on 29.11." | stage5_confirmation_B.md:3-5; PREREG Am4 :122; RESULTS.md:437 | read, 09:27-09:31 CET, request and second-use OK. The date of Tobias's confirmation to the planning session is not in any file (RESULTS.md:437: "confirmed afterwards"; it also states the planning session had not approved the read when it ran) |
| R:97 | 28.11. duplicate-grid branch `claude/trocr-stage4-run` deleted by the seed-null session; recoverable by hash `a6a7ace` | none on main. In the h1 checkout `git cat-file -t a6a7ace` fails ("Not a valid object name") and no ref of that name exists | unverifiable from h1; the hash is not in this repository's object store. Say which clone holds it |
| R:98 | 30.11. Am4 records both confirmation reads after the fact | TROCR_STAGE5_PREREG.md:117-124 | OK |

Rows missing from the ledger although the sources record them (not mismatches, completeness):
- Stage-5 **Amendment 1 and Amendment 2** (26.11.): B's confirmation half had already been read once; the arm-I replay is A only; any further B model read is a second use (TROCR_STAGE5_PREREG.md:93-107). The ledger lists Am3 and Am4 only.
- Stage-4 approvals that are quoted in the amendments: Am2 20.11. "Yes, discovery reads" (:106), Am3 20.11. "Yes, A first" (:115), Am5 24.11. "approved by Tobias, relayed by the planning session" (:125).
- Stage-3 amendment of 18.11. (model id of the second family, test count; RESULTS.md:393) and stage-2 amendment of 14.11. (mis-based stop limit; RESULTS.md:389).
- Stage-4 process incidents: a blind agent printed pack files by shell and two agents had a grep of `wsp/session.py` refused, none saw held-out data (TROCR_STAGE4_PREREG.md Am5(5) :125; RESULTS.md:417). Stage 5: the C4-big data build first failed (wrong venv) and was rerun before any training (stage5_results.md:25).

## 6. paper/manuscript.md section 7.11, C4-control sentences (item 5)

Section on main starts at paper/manuscript.md:408; paragraphs at :410 (set-up), :412 (results), :414 (reading), :416 (control on the uncorrected pairs). Sources: `docs/C4_RETRAIN.md` (CR), `docs/C4_UNCORRECTED.md` (CU), RESULTS R11 (:254-256) and R14 (:381).

Mismatches:

| # | sentence | manuscript | source | verdict |
|---|---|---|---|---|
| 5a | "The reading rule fixed beforehand called a gain detectable at −0.20 points or below in all three seeds, and equal to the interpolation edit between −0.57 and −0.21" | :410 | CR:45-46: *detectable* if the **mean** Δ over seeds is ≤ −0.20 **and** all three seeds are negative; *equal* if the mean lies between −0.57 and −0.21 | mismatch (low): the −0.20 threshold is on the three-seed mean, the per-seed condition is "negative". Correct: "detectable if the mean over the three seeds is −0.20 or below and every seed is negative" |
| 5b | "(arm B) ... a page interval that reaches zero" and, in my edit of 15 Nov., "not separable from zero at the page level" | :412, :414 | CR T2:88-90: page-clustered intervals of B vs the interpolation edit [−1.32, +0.04], [−1.34, −0.01], [−1.33, +0.09]; CR:104 "touching 0" | OK with a note: seed 2 excludes zero by 0.01. "reaches or touches zero in all three seeds" is exact |
| 5c | "a control on the uncorrected pairs gained nothing, so the gain comes from the correction" and "attributes that gain to the correction of the pairs and not to more training" | :452 (RQ2), :497, :511 (conclusion) | CU:105-106 (B.3 (3a), (3d)): fully broken pairing for 40 of 44 pages; a control with another schedule on the corrected pages was not run, so "more training at a small rate cannot give the gain" is shown only for broken pairs; attribution "under (a) and (d)" | overstated: the paragraph at :416 is hedged correctly, these three summary sentences are not. Add "for this subject and recipe, with a fully broken pairing" |
| 5d | "The readings of the zoo are of 30 of 37 downloadable models" | :505 | ZOO_SURVEY.md:11 (all 37 read); manuscript 6.4 and 9.1 ("all 37 public") | stale (outside 7.11): finding 19 of the first fact-check, one place missed |
| 5e | "the retraining on corrected data that would give the clean comparison was not run" | :532 (Appendix A) | CR/7.11: a retraining on corrected data was run (C4) | ambiguous: presumably "retraining of the child from its parent on corrected data"; say so, it reads as a contradiction of 7.11 |

Matches (7.11 numbers and the control paragraph):

| claim | manuscript | source | verdict |
|---|---|---|---|
| Preregistration committed before any run or held-out score; subject `combined-v1` | :410 | CR:3-5, :59 (commit 2ea91a3) | OK |
| Training side of its own job: 151 pages, 4,927 lines; Hertwig from the 22 Oct export; validation = the trainer's 17 pages; held-out the same 545 lines of 14 pages | :410 | CR:18-21, 63; RESULTS.md:256 | OK |
| Arm A 5 epochs lr 1e-5, three seeds; arm B secondary 5e-5; batch 16, augmentation, NFD, kraken 7.0.2; scored on CPU; nothing registered | :410 | CR:26-34 | OK |
| Runs took 2 min 41 s to 4 min 49 s | :410 | CR T1:70-75 | OK |
| Arm A 19.33 → 18.77-18.79; −0.54, −0.56, −0.56; page intervals about [−1.1, −0.1], each excluding zero | :412 | CR T2:85-87; RESULTS.md:256 | OK |
| Interpolation edit −0.39, page interval includes zero; A equal by the rule; difference −0.15 to −0.18 inside the intervals | :412 | CR:12, 84, 103 | OK |
| Arm B −0.99 on average (−0.98 to −1.02), page interval about [−1.7, −0.3]; larger than the edit by 0.6 | :412 | CR T2:88-90; T3:97; B.2:104 | OK |
| Seed sd 0.01-0.02 within an arm, range 0.04 in B; seed null 0.18; reason (batch order, augmentation, dropout) | :412 | CR T3:96-97; :13, 105 | OK |
| Gain on Hertwig lines −1.30 (A), −2.22 (B) of 287; Schlussredaktion +0.04, −0.01 of 258 | :412 | CR T3:96-97; B.2:106 | OK |
| Collapsed lines 34 → 24-28 | :412 | CR T2:83-90 | OK |
| A retraining of a few minutes does at least what the one surviving edit does, without search, programmer or keep rule | :414 | CR B.3:111; B.4:117 | OK |
| "Fourteen held-out pages, six of them Hertwig, give intervals about one point wide" | :414 | CR B.3(b):112 ("about 1.0 to 1.4") | OK |
| Control: same recipe, seeds, pages, line texts; Hertwig images as the original job had them, another page's image for 40 of 44; texts identical in all 44; preregistered before any run | :416 | CU:3-5, 53 (B.1), commit d24d0ce (CU:49); RESULTS.md:381 | OK |
| Control held-out Δ −0.07 (−0.05, −0.13, −0.04) at 1e-5; −0.03 (−0.10, −0.07, +0.07) at 5e-5; against −0.55 and −0.99; Hertwig −0.10 and 0.00 against −1.30 and −2.22 | :416 | CU T3:90-91; T2:73-78; RESULTS.md:381 | OK |
| Every control seed above every corrected seed; page interval of the same-seed difference excludes zero in five of six | :416 | CU:32, 95, 98 (UA seed 2: [−0.03, +0.94]) | OK |
| Validation accuracy flat 0.858-0.862 over five epochs where it rose; neither arm made the model worse; "by the preregistered rule, the correction is what helps" | :416 | CU:99, 97, 95-96; RESULTS.md:381 | OK |
| Limits: fully broken pairing, one subject, three seeds, five epochs, two rates, no other schedule | :416 | CU:43, 105 | OK (the corrected-pages-with-another-schedule gap, CU:105 (d), is covered by "no other schedule" but not named) |

R11 (RESULTS.md:256) still ends "Not shown: that the correction ... causes the gain (no control on uncorrected pairs)"; R14 (RESULTS.md:381) answers it, R11 carries no pointer. Cosmetic.

## 7. Suggested order of fixes for the planning session

1. M1, M2, M3, O1, O2 (they change what the short answer says), and the same sentences in manuscript 7.12.
2. M4, M5, M6, M7 (wrong quote, wrong file, unsourced number, "all half-way").
3. M8-M10, O3-O6, ledger additions (stage-5 Am1/Am2, R:93 and R:96 dates, R:97 hash).
4. Manuscript: 5a, 5c, 5d, 5e.
