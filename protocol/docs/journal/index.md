# Journal

Dated entries in the order the work happened. Each entry says what was
planned, what was done, what was found and what it changes. Entries are not
edited after the fact except for typos and links; a correction is a new entry
that names the one it corrects.

| date | entry | in one line |
|---|---|---|
| 2026-11-06 | [Phase 0: harness, practice sets, baselines](2026-11-06-a-phase0.md) | Harness verified, a lossless 11 M-parameter rewrite, and a data defect that explains a bad fine-tune |
| 2026-11-06 | [Phase 1: first budgeted session](2026-11-06-b-phase1.md) | Output-layer edits do not move the model; no gain |
| 2026-11-06 | [Keep rule gets a minimum effect](2026-11-06-c-keep-rule.md) | Protocol amendment A1 |
| 2026-11-06 | [C3 per-block α-sweep](2026-11-06-d-alpha-sweep.md) | The fine-tune's gain is held jointly; only the last LSTM extrapolates |
| 2026-11-06 | [Phase 3: target 1 on correctly paired pages](2026-11-06-e-phase3.md) | The "broken" model is the best of its family; the kept transplant was a donor artefact |
| 2026-11-06 | [Phase 4: the collapsed lines are a data question](2026-11-06-f-phase4.md) | 0 of 428 collapsed lines are model failures; half the test set was a printed book |
| 2026-11-07 | [Phase 5: collapse detector and a handwriting held-out set](2026-11-07-a-phase5.md) | Amendment A2; `blb-eval-hand`, 2,272 lines |
| 2026-11-07 | [The served kraken family compared as networks](2026-11-07-b-model-family.md) | 43 models: front end generic, recurrent stack individual; a first exchange candidate |
| 2026-11-07 | [Weight survey of the kraken zoo](2026-11-07-c-zoo-survey.md) | Lineage readable from weights; names mislead, codecs don't |
| 2026-11-07 | [Seed-variance null](2026-11-07-d-seed-null.md) | Which fine-tuning traces survive five seeds |
| 2026-11-07 | [Controls for the article](2026-11-07-e-controls.md) | Planted defects repaired by everyone; the one gain is a merge |
| 2026-11-07 | [Where xix-blb-v1 finds and loses characters](2026-11-07-f-layer-probes.md) | Each LSTM has a job: find, distinguish, space |
| 2026-11-07 | [Which latin_incunabula candidate: neither](2026-11-07-g-candidate-decision.md) | Better on Fraktur, worse on abbreviations |
| 2026-11-07 | [Adapter track A0–A4](2026-11-07-h-adapter-track.md) | Looping is chaotic; −11.5 points held-out, in stopping, not reading |
| 2026-11-08 | [Phase 5 adapter session](2026-11-08-a-adapter-session-v2.md) | One attention direction; −10 points on practice |
| 2026-11-08 | [C4: retraining combined-v1 on corrected data](2026-11-08-b-c4-retrain.md) | The cheap gradient alternative beats the best edit |
| 2026-11-08 | [Phase 5 adapter session: no held-out gain](2026-11-08-c-adapter-heldout.md) | +0.24 points on 733 pages; the edit swaps which pages loop |
| 2026-11-08 | [latin_incunabula v3](2026-11-08-d-incunabula-v3.md) | Abbreviations spared, Fraktur gain kept; qualifies |
| 2026-11-08 | [Exchange on out-of-domain material and across lineages](2026-11-08-e-exchange-ood.md) | Real but small; unrelated models cannot exchange |
| 2026-11-09 | [A Fable programmer on the validation sessions](2026-11-09-a-fable-attempt.md) | Larger practice gain, no held-out gain |
| 2026-11-11 | [Phase 5 with a Fable programmer](2026-11-11-a-phase5-fable.md) | Same direction, same adapter, same held-out null; a random direction passes the keep rule |
| 2026-11-11 | [Kraken session 2 with a Fable programmer](2026-11-11-b-kraken-s2-fable.md) | Same direction as Opus, smaller step: −0.57 points held-out |
| 2026-11-11 | [TrOCR track, stage 0](2026-11-11-d-trocr-stage0.md) | Seven models fetched, tokenizers identical, embedding tied; C0 deterministic, 19.7–26.4 % |
| 2026-11-11 | [TrOCR track, stage 1: the family as weights](2026-11-11-e-trocr-stage1.md) | Lineage readable for small fine-tunes; decoder moves, encoder hardly; data does not set the direction |
| 2026-11-11 | [Planted defects with a Fable programmer](2026-11-11-c-planted-fable.md) | Localised defects repaired again, by both arms; the diffuse-noise repair does not reproduce |
| 2026-11-12 | [The readings of 7 November on unseen lines](2026-11-12-a-readings-unseen.md) | Probes hold; "each LSTM has a job" and "only the last LSTM extrapolates" do not: corrects the entries of 7 Nov (layer probes) and 6 Nov (α-sweep) |
| 2026-11-13 | [Zoo survey completed; three first readings corrected](2026-11-13-a-zoo-complete.md) | All 37 public models: lineage 14 of 16 pairs, alphabets 26 of 26; rare rows are a step at absent characters |
| 2026-11-14 | [C4 control on the uncorrected pairs](2026-11-14-a-c4-uncorrected.md) | −0.07 and −0.03 against −0.55 and −0.99: the correction, not the extra training, gives the gain |
| 2026-11-15 | [Kraken session 2 with a Fable 5.2 programmer](2026-11-15-a-kraken-s2-fable52.md) | Same parent line as Fable 5.1 at twice the step: −0.65 held-out, page interval includes 0 |
| 2026-11-15 | [TrOCR stage 2: the seed null](2026-11-15-b-trocr-stage2.md) | Magnitudes reproduce across seeds, directions do not; held-out noise about 0.5 points |
| 2026-11-19 | [TrOCR stage 3: planted defects](2026-11-19-a-trocr-stage3.md) | With the parent as donor 7 of 8 repaired, without it 1; the donor does the work; Gate 3 met |
| 2026-11-20 | [Programmers from other vendors (E1, E2)](2026-11-20-a-xvendor-e1-e2.md) | Gemini and GPT take the same parent step and the same adapter edit; −0.65 and −0.57 held-out, adapter null |
| 2026-11-24 | [Kraken session 2, repeated with one programmer model](2026-11-24-a-kraken-s2-repeats.md) | Four Fable 5.2 runs: same parent step every time, held-out −0.47 to −0.67; model differences not interpretable, 0 of 4 pass A4 |
| 2026-11-24 | [Kraken session 2: the parent step at fixed sizes](2026-11-24-b-kraken-s2-parent-sweep.md) | α 0.10–0.30 with no programmer: held-out −0.49 to −0.70, lowest at 0.20; step size accounts for the run spread, practice cannot choose it |
| 2026-11-24 | [TrOCR stage 4: programmers on healthy models](2026-11-24-c-trocr-stage4.md) | One interpolation toward the donor beats every edit and every exchange cell; Gate 4 not met |
| 2026-11-26 | [Planted-defect controls with Gemini and GPT (E3)](2026-11-26-a-xvendor-e3.md) | the parent-donor defects are repaired by every programmer; GPT leads on the unrelated donor (one attempt); Gemini loses 4 of 30 cells to empty or crashing programs |
| 2026-11-26 | [TrOCR stage 5: retraining as the comparator](2026-11-26-b-trocr-stage5.md) | Continued training beats interpolation on both subjects, and every programmer result |
| 2026-11-30 | [Audit: corrections to results, harness and data descriptions](2026-11-30-a-audit-corrections.md) | No decision changes; one held-out list counted pages twice, two readings depended on an arbitrary choice; one matrix of all practice and held-out lists |
