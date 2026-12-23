# Project state (22 December 2026, CET)

One page for anyone who opens the repository cold. Details are in the files it names.

- **Main:** since 28 Nov: the stage-5 confirmation reads of A and B, the harness guards and pinned runs of the 14 Nov audit (phase 2, step 3.1), audit phase 1 (Reichenau held-out list, twin pages), and the article brought up to date with every merged result (#62, #63). On 28 Nov the protocol journal, the results page of the site and the status pages were brought up to date (#61).
- **Remote branches:** only `main`. `claude/article-title` (#69) and `claude/factcheck-addendum3`, both merged on 9 Dec, were deleted the same day. `claude/sklearn-110` and `claude/ci-pins`, merged directly on 10 and 12 Dec, were local branches and never on the remote. `fix/sklearn-penalty` held a second version of the scikit-learn fix; its pull request #71 was closed unmerged on 10 Dec, because the fix was already in `main`, and the branch was deleted on 12 Dec. The six merged branches left before that (`claude/audit-phase1`, `-phase3`, `-phase4`, `-phase5`, `-phase6` and `claude/manuscript-trocr-check-fixes`) were deleted on 4 Dec, the 17 older ones on 30 Nov; every commit of them is in `main`.
- **Open pull requests:** none.
- **Tests (10 and 12 Dec):** CI failed on `main` from 08089b6 (9 Dec) to 6c2173c: the runner installed scikit-learn 1.10, which no longer takes `LogisticRegression(penalty=...)`. `wsp/atlas_select.py` now builds the L1 probe for every release (`penalty="l1"` up to 1.7, `l1_ratio=1` from 1.8, `alpha=1/C` from 1.10; the same objective, and the recorded results were fitted with 1.7.2). Since d78ac11 the workflow installs exact versions from `.github/constraints/` (README), so a new release cannot break it unnoticed. Green since 6c2173c.
- **Article, short version (9 Dec):** `paper/manuscript_short.md`, about 10,700 words from abstract to conclusion, condensed from draft 4 without new results; Tobias chose one short article over a split. `paper/manuscript.md` stays as the extended version. Checked against draft 4 by script and by a second model instance; not yet read by a person. Details in `paper/STATUS.md`, decision 5.
- **Merged since 14 Nov:**
  - kraken session 2 rerun with a Fable 5.2 programmer (#44);
  - cross-vendor replicates, E1 and E2, with Gemini 4 Argon and GPT-6.2 Astra as programmers (plan #43; runs and report #53, #54, #55; `docs/XVENDOR_REPORT.md`), and E3, the planted-defect controls (#60);
  - kraken session 2 repeated by three more Fable 5.2 runs (#57, `docs/S2_REPEATS.md`) and the parent step at fixed sizes (#58, `docs/S2_PARENT_SWEEP.md`);
  - TrOCR stage 3, the planted-defect control (R17), and stage 4 with its preregistration, harness and results (R18, `3f75d8f`; B's confirmation read #59), and stage 5 with its preregistration, harness, discovery-half results and the confirmation reads of A (28 Nov) and B (29 Nov, a second use of B's half; R19, Amendment 4);
  - the atlas synthesis and manuscript Section 6.6 (#42), the atlas explorer (#45, #48);
  - the public Quarto site (#46, #52), licences (#47, #49), dataset provenance (#50) and public model identifiers (#51);
  - documentation to 28 Nov (#61) and the record of the stage-5 confirmation reads (#64);
  - the article: session-2 reruns, cross-vendor planted defects and adapter replicates (#62, 29 Nov); the TrOCR track as 6.8 and 7.12 and the epic #3 readings on unseen lines as 6.7 (#63, 30 Nov);
  - from the audit of 14 Nov (`docs/AUDIT_2026-11-14.md`), merged directly into `main` on 29–30 Nov:
    - phase 2: the harness guards (persistent freeze, held-out log, one keep rule, refused bad first passes, a sandbox that hides held-out files, `wsp.logcheck`: 372 of 372 logged decisions re-derived) and step 3.1 (`wsp.runselect`, 119 pinned cells);
    - phase 1: a Reichenau held-out list without duplicates, errata to R4, R9, R12 and R13, the Kurrent twin pages, two counts in the controls report;
    - phase 3: the analysis code (blank bias on shared rows, seed pairs in both orders, adapter directions without a sign, counts in the codec's normalisation) and the tables that could be regenerated without weights;
    - phase 4: draft 4 of the manuscript, with a fact-check of the sections never covered (`paper/factcheck_draft4.md`);
    - phase 5 (documents and data descriptions): an index of all 47 data lists with side and role (`data/README.md`), one overlap matrix of every practice list against every held-out list (`data/OVERLAP.md`, 462 pairs, nothing unrecorded), four meta files corrected, the planted subjects' start digests (`models/PLANTED_DIGESTS.md`), R5 and the protocol site brought to the completed zoo survey, journal entries for 12, 13 and 30 Nov, a correction to amendment A3, dated notes on eight disagreements inside the documents. New on the way: held-out object K 2912,28 of `blb-eval-hand` carries the text of two training objects (`data/heldout/README.md`; it changes no stage 5 read by more than 0.14 points);
    - phase 6 (engineering, 1 Dec): one place for the two outside locations (`wsp/paths.py`: `WSP_ROOT`, `WSP_CACHE`; 106 hard-coded paths in 70 modules and scripts and 40 lines of shell replaced, defaults unchanged), caches of the seven scoring scripts keyed by model files, lists and spec (`wsp/cachekey.py`), `scripts/build_schluss_pool.py` rerunnable to the recorded split, declared dependency groups, a lint configuration (errors only; clean), a CI workflow (`.github/workflows/tests.yml`; first run on 3 Dec, passed on Python 3.10 and 3.12), and tests for `exchange`, `replay`, `permute`, `rewrite`, `data`, `candidates` (301 tests with the CI dependencies, none failing). Open: the manifest of the files the tables are made from (`scripts/cache_manifest.py write`) has to be written on asteraix, and whether score caches are committed is undecided.
    - phase 7 (before publication, 4 Dec; the repository had been public since 18 Nov): no credential pattern in any of the 410 commits; a second, machine-independent hash for each of the 47 lists (`data/list-hashes.json`) in place of rewriting their image paths, which would have changed the hash that 1,191 committed files cite; licence and source recorded for the three lists that lacked them; the GPU server's IP address taken out of two documents; the six merged remote branches deleted. Open: one credential outside this repository (the other two need no renewal, see open item 3), and whether the lists and the history are rewritten after all.
- **Running:** nothing of this project.

## What this is

Weight-space programming (Takehi, Teoh, Zhang, Khattab, blog of 2 Nov 2026) tried on the in-house kraken text-recognition models of the Bern projects, and on one LoRA adapter of a vision-language model. The method:

1. read the weights;
2. diagnose;
3. edit;
4. measure against held-out data and against ordinary merging and retraining.

Planning happens on h1, which has no GPU and no kraken; runs happen on asteraix. The article for JDMDH is in `paper/`. The protocol (MkDocs) is in `protocol/`; it is published as part of the public site.

## Phases and tracks

| track | what | where | status |
|---|---|---|---|
| Phase 0-4 (A) | harness, readings, sessions on `xix-blb-v1` and `combined-v1`, collapse analysis; session 2 replicated with a Fable 5.1 programmer | `docs/PHASE0..4_REPORT.md`, `docs/KRAKEN_S2_FABLE.md`, `docs/RESULTS.md` R1-R3 | done; session 2 rerun by four more programmers: Fable 5.1 (#27, its model registered and **disabled**), Fable 5.2 (#44), Gemini 4 Argon and GPT-6.2 Astra (#53, `docs/XVENDOR_REPORT.md`) |
| Phase 5 clean-up | stricter collapse detector, the handwriting held-out set `blb-eval-hand` | `docs/PHASE5_CLEANUP_REPORT.md` | done |
| B | controls for the article: planted defects, unseen practice sets with Sonnet, Opus, Haiku and Fable programmers, sham, average, global interpolation, margins, seed null, zoo survey | `docs/CONTROLS_REPORT.md`, `docs/SEED_NULL.md`, `docs/ZOO_SURVEY.md`, `docs/RESULTS.md` R5-R8 | done, merged (Fable attempts f1 on 9 Nov, #22; planted defects rerun with Fable, §11, merged 13 Nov, #28) |
| Block statistics | errors per Unicode block (after CERberus), additive and paired; exact session replays | `docs/BLOCK_STATS.md`, `docs/CERBERUS_NOTES.md` | done, merged |
| C | the family of 43 served kraken models: weights, lineage, function, exchange grids; `latin_incunabula` candidates v1-v3; exchange on out-of-domain material and across lineages | `docs/MODEL_FAMILY.md`, `docs/family/`, `docs/RESULTS.md` R4, R9, R12, R13 | done, merged; v3 qualifies, registered and **disabled** |
| C4 retrain | `combined-v1` retrained on the corrected Hertwig data | `docs/C4_RETRAIN.md`, `docs/C4_UNCORRECTED.md`, `docs/RESULTS.md` R11, R14 | done, merged; control on the uncorrected pairs run 14 Nov (no gain: the correction is what helps) |
| Adapters | sessions on the LoRA adapter `qwen3.5-4b-german-kurrent-xvi-xix-page-v2` of Qwen3.5-4B | `docs/ADAPTER_REPORT.md` (R10), `docs/PHASE5_PLAN.md`, `docs/PHASE5_REPORT.md` | first track, the phase-5 session (Opus 5.5) and its replicates with Fable 5.1 (#25, `docs/PHASE5_FABLE_REPORT.md`, RESULTS R10b), Gemini 4 Argon and GPT-6.2 Astra (#55, `docs/XVENDOR_REPORT.md` §6) merged |
| Epic #3: visualise layers | frame map, layer probes, decision views, α overlay, output-layer geometry, pages for both lineages | `docs/viz/README.md`, `protocol/docs/figures/` | done; checked on unseen practice lines (12 Nov): probe findings hold, block roles partly, part-block hypotheses withdrawn; issue closed |
| Protocol site | MkDocs Material, journal of every step, results R1-R19, amendments A1-A5; public Quarto site in the dhbern layout, which includes the protocol pages and the atlas explorer | `protocol/`, `protocol/PUBLISHING.md`, `site/` | **public since 18 Nov** at <https://thodel.github.io/weightspace/>; deploys from `main` on every push (`.github/workflows/site.yml`) |
| Article | JDMDH manuscript, draft 4 (audit phase 4), with fact-checks of drafts 3 and 4 | `paper/manuscript.md`, `paper/factcheck_draft3.md`, `paper/factcheck_draft4.md`, `paper/STATUS.md` | draft 4, about 28,500 words; every merged result is in the text (29–30 Nov, #62, #63: session-2 reruns, cross-vendor controls, epic #3 on unseen lines as 6.7, TrOCR as 6.8 and 7.12), with the audit errata to the Reichenau numbers in 7.10 (#67) and v2's serving-path reading (#68). The third addendum to the draft-3 fact-check (3 Dec) finds all 22 of its findings resolved |
| Audit of 14 Nov | tests, four reviews and a plan in seven phases | `docs/AUDIT_2026-11-14.md` | phases 1 to 7 worked through on h1 (14 Nov to 4 Dec), each with a state table in the audit; what needs asteraix or a decision is listed there |
| Literature | search log, related-work report, reading notes, bib | `docs/SEARCH_LOG.md`, `docs/RELATED_WORK.md`, `docs/related_work/`, `refs/` | done; OpenAlex Q4-Q10 incomplete |
| Epic #12 | LLM playbook | `docs/epics/` | proposed, not started |
| Epic #13: activation atlas | L0 viewer and L2 occlusion (`wsp.atlas`); L3 mean ablation (`wsp.atlas_ablate`); L1 selectivity (`wsp.atlas_select`) | `docs/ATLAS_REPORT.md`, `docs/atlas/` | L0 and L2 done and merged (13 Nov, #32); Gate 1 fails for both models (hit share 0.61 and 0.73 < 0.80), so viewers claim activation, not location; conv receptive field 140 px confirmed. L3 done (14 Nov, rule fixed first): no single unit moves CER ≥ 1 point except `hertwig-v2` `C_0 ch 3`; top-10 `C_0` groups silence both models; character circuits hold for 7 of 11 characters in `hertwig-v2` and only `t` in `xix-blb-v1`, almost all in conv blocks; no space circuit in either model; dead-filter prediction holds; fine-tune weight change does not predict importance (ρ ≈ 0). L1 done (14 Nov, rule fixed first): sparse probes code characters from `C_6` (xix) / `C_3` (hertwig) on, BiLSTM forward units carry the previous and reverse the next character; no single unit beats the random network's bar (claim S fails), so **Gate 2 fails for both models** and the atlas stays descriptive (L3 circuits shown as descriptions); seed runs reproduce the units almost exactly but mostly by inheritance from the shared parent. L4 not started (needs Gate 2). Closing synthesis (15 Nov) answers the epic's five questions in `docs/ATLAS_REPORT.md`; Section 6.6 of the manuscript |
| TrOCR track | the same experiments on the in-house TrOCR family (transformer encoder-decoder, 334 M, same tokenizer, six base-size models from one base) | `docs/epics/EPIC_TROCR_TRACK.md`, `docs/MODELS_TROCR.md`, `docs/trocr/STAGE0.md`, `docs/TROCR_READINGS.md`, `wsp/trocr_subject.py`, `wsp/trocr_family.py` | **Gates 0 to 3 passed; stage 4 run, Gate 4 not met** (stages 0-1 on 11 Nov, stage 2 on 15 Nov, stage 3 on 19 Nov, stage 4 on 20-24 Nov; R15 to R18); stage 5 (retrain comparators) done on 26 Nov (R19): continued training beats interpolation on both subjects |

## Findings in one paragraph each

- **Readings:**
  - Some traces of fine-tuning survive a seed null: the blank's bias rising relative to the other biases, and the rare output rows growing.
  - Lineage can be read from the weights for fine-tunes that did not move far (43 models).
  - The front end is generic and the recurrent stack is individual.
  - Letters are identified in the BiLSTMs, on training and on unseen lines alike. About two thirds of deleted characters (66–72 %) are decodable at no layer. Which block's fine-tune share does what holds only partly on unseen lines, and the Bern block shares were confounded by the parent's training lines (docs/viz/README.md, 12 Nov).
  - Activation atlas (epic #13, `docs/ATLAS_REPORT.md`, every level under a rule fixed before its first run): the viewers may show activation, not location (Gate 1 fails). No single unit matters much or is selective on its own; ten first-layer channels together carry the whole reading; probes read characters from the later blocks, and the BiLSTM directions carry the previous and next character. Gate 2 fails for both models, so the atlas stays descriptive and the character circuits of L3 count as descriptions. Neither model has a circuit for the deleted spaces.
- **Edits on kraken models:**
  - No held-out gain on practice lines from the training side (15 edits).
  - On unseen practice lines there is one small gain for `combined-v1` (−0.19 to −0.39 points). It is a quarter-step interpolation toward a sibling, and its page-clustered intervals include 0.
  - A Fable 5.1 programmer found a larger practice gain and no held-out gain (−0.02).
  - Session 2 (training-side practice) has been run by five programmers: Opus 5.5 (the original), Fable 5.1, Fable 5.2, Gemini 4 Argon and GPT-6.2 Astra, one run each (`docs/KRAKEN_S2_FABLE.md`, `docs/KRAKEN_S2_FABLE52.md`, `docs/XVENDOR_REPORT.md`).
    - The four later programmers all moved the whole network toward the parent `hertwig-v2` and gained about the same on held-out: −0.57 to −0.65 points. The gain lies on the Hertwig pages (−1.3 to −2.4); Opus, which transplanted the parent's output layer, gained nothing (+0.15).
    - **Only one of the five page-clustered intervals lies below 0**: Fable 5.1's, −0.57 [−1.15, −0.05], by 0.05. Gemini's reaches 0 ([−1.38, +0.00]); Fable 5.2's [−1.64, +0.24] and GPT's [−1.46, +0.24] include it. The larger steps toward the parent (Fable 5.2, GPT) cost the Schlussredaktion pages measurably (+0.69 and +0.67, intervals above 0).
    - So the finding is a direction, not a single result: every programmer finds the step toward the parent, worth about 0.6 points on held-out, but a single session does not reliably clear 0. Pairwise, the programmers do not differ (every difference under 0.1 point). With one run per model, run-to-run variation is unmeasured.
    - In every run the step toward the parent carries the gain and the blank-bias steps carry none. Its size and place match the C4 retrain (R11): a merge toward the parent, not a repair the retrain does not also buy.
    - Through the serving path (Fable 5.1 only): −2.16 [−3.32, −1.05], but on the other hand (Schlussredaktion). Every edited model shows that hand reversal, so it belongs to the measurement.
  - The C4 retrain on corrected data does at least as well as the best edit: −0.55 at learning rate 1e-5, −0.99 at 5e-5. A control with the uncorrected pairs gives no gain (−0.07, −0.03; R14), so the gain depends on the correction.
- **Positive control:** localised planted defects are repaired by the programmer, the blind programmer and the rule list alike, with Sonnet 5.5 and with Fable 5.1 programmers (13 of 22 cells for Fable, 15 for Sonnet). Diffuse damage (k9) was repaired only by the Sonnet programmer who measured (83 %); the Fable programmer did not try the interpolation toward the parent (24 %). So that claim holds for one of two models, one attempt each.
- **Exchange:**
  - `latin_incunabula` v3 qualifies under the rule with minimum effects. It moves the output layer half-way without the abbreviation rows: NewsEye −1.66 [−2.02, −1.30], MUFI share +0.014. Through the serving path it is not worse (median page −0.09).
  - First-convolution exchange stabilises the Kurrent model on held-out out-of-domain documents (−0.35 to −1.07), but below the preregistered minimum.
  - Unrelated models cannot exchange units.
- **Adapter:**
  - The phase-5 session kept one edit, direction 0 of `layers.31.self_attn.o_proj`. Practice CER fell 45.2 → 34.7 %; on 733 held-out pages the change is +0.24 [−3.5, +3.9].
  - A Fable 5.1 programmer, blind to that session, kept the same edit: a byte-identical adapter and byte-identical held-out readings (#25, merged).
  - Gemini 4 Argon and GPT-6.2 Astra both kept the same top reading direction, removed from layer 31's writers, and froze on byte-identical adapters (#55). Practice −7.8 points; held-out +1.13 [−3.0, +5.2], a null.
  - Random directions of the same size pass the keep rule on practice: one of three for the Fable shams, two of three for the E1 shams. This motivates the proposed amendment A5 (sham noise floor).
- **TrOCR (stages 0-5):**
  - Seven models share one tokenizer, and input embedding and output projection are one tied tensor.
  - Readings are deterministic. C0 on `blb-eval-hand`: 19.74 % (`from-kurrent-v2`), 19.83 % (parent `XVI-XVII`), 26.41 % (`trocr-kurrent`).
  - Lineage is recoverable for the small fine-tunes, and the ViT pooler is an exact lineage marker.
  - The decoder moves 3-5 times more than the encoder.
  - The same data from two origins moves the weights almost orthogonally.
  - Stage 2 (seed null, six reruns of the recorded recipe on card 0, R16): held-out CER 20.04 % mean over five seeds (sd 0.14; recorded 19.74 %), so edits under about 0.5 points are retraining noise. Magnitude traces (encoder move 0.039, hump, tied-embedding share 0.85, encoder/decoder 0.14) reproduce across seeds; move directions do not (same-recipe cosine 0.36 encoder, 0.19 decoder); a sibling run is farther (0.108) than the parent (0.088).
  - Stage 3 (planted-defect control, R17, 18-19 Nov): 14 planted models of `from-kurrent-v2`, 12 scored defects all count on held-out (1.54 to 13.42 points). Core eight: Sonnet 5.5 with donor repairs 7, without donor 1 (p06; p01 crashed), blind (no passes) 7, Fable 5.2 7 and one partly (p10 26 %); rule list 4, scale search 0. No harmful keep. Gate 3 met. With the donor most repairs are a lookup of the parent tensor; p10 (noise on every matrix) is repaired by no arm.
  - Stage 4 (programmer sessions on healthy models, R18, 20-24 Nov): on A and B a single global interpolation toward the donor (arm I: A −4.09, B −3.36 CER points on the discovery half) beats every exchange cell and every programmer result. Programmer gains on A are all pulls toward the donor (best −3.73, P1); with the donor absent or blind nothing is kept; on B one donor-free edit (cross-attention output ×1.15, found by three sessions) gives −0.70. Gate 4 not met on either subject. In stage 4 the confirmation half was read once, for B only (PR #59, amendment 6): the `cross.o` edit −2.06 [−2.86, −1.31], arm I −7.36 [−9.19, −5.47], edit still below arm I. A's half was read in stage 5.
  - Stage 5 (comparators, R19, 26 Nov): continued training on the practice lines beats arm I on both subjects (C4-small A −5.45, B −5.53 against −4.09, −3.36; C4-big −9.38, −11.28); the six-sibling average on A is below arm I (−2.40); B ceiling comparators −9.4, −9.2; shams null. Discovery half, plus subject A's confirmation half read once (28 Nov): arm I −3.57 [−4.40, −2.72] and `c4big-A-lr1e-5-s3` −10.00 [−11.36, −8.51], both replicating; and B's half (second use, 29 Nov): `c4big-B-lr1e-5-s2` −15.87 [−18.75, −12.89], vs arm I −8.51 [−9.93, −6.97], beats.
- **Data findings:**
  - the Hertwig export defect (44 of 50 pages; repaired on HF, commit `dda578ea`);
  - a held-out set that was half a printed book (replaced by `blb-eval-hand`);
  - in the Reichenau incunable dataset, 39 of 59 validation pages are identical to train pages;
  - the Reichenau held-out list counted 1,760 of its 4,374 lines twice (42 of 58 pages under two document ids; audit A1). On the list without duplicates, `latin_incunabula` v2 is no longer measurably worse on its own material (+0.035 [−0.006, +0.076]); R4, R9 and R12 carry errata;
  - three pages of `kurrent-val-holdout-64` carry the reference text of a practice page (audit A3); new lists `kurrent-val-holdout-61` and `kurrent-val-63`;
  - shared source documents behind different container ids in the out-of-domain sets (audited out before any read).

## Open items

**Decisions for the user**

1. **TrOCR track:** stages 3 and 4 are done and merged (R17, Gate 3 met; R18, Gate 4 not met on either subject). Open for Tobias: the name of the class "below arm I" in section 7 of `docs/TROCR_STAGE4_PREREG.md` (reported as such, not as "merge"), and the stage-6 write-up (item 10); both confirmation halves are read (A once in stage 5; B in stage 4 and again for a C4-big model in stage 5). Also open: the parents' corpora question of `docs/trocr/STAGE0.md` §8, item 4 (Laßberg or BLB material in the Kurrent or XVI-XVII training data?).

2. **Offer `latin_incunabula` v3 for use?** It is registered and disabled. It is the better candidate for editions that keep abbreviations, while v1 has the larger Fraktur gain. On the audit's corrected Reichenau list the second candidate, v2, meets R9's rule after all (MUFI +0.009 [−0.002, +0.020]; recomputed 30 Nov from the stored readings): through the serving path (4 Dec, 58 pages) it is not worse and not measurably better (median page delta 0.00 [−0.04, +0.03], character-weighted −0.03 [−0.07, +0.01]). R9's rule would now enable v2; it is registered and disabled until you decide. v1 and v3 gain more on Fraktur and through the serving path. v3's abbreviation criterion was recomputed on the unique lines on 22 Dec (its readings were in the score cache): it still qualifies (MUFI +0.013 [+0.001, +0.025]).
   **And `kraken-bern-combined-wsp-v1`?** The Fable replicate of kraken session 2, registered and disabled. Held-out −0.57 (harness, lines) and −2.16 [−3.32, −1.05] through the serving path. The interpolation part carries the gain on both measures. The hand reversal appears for every edited model, so it belongs to the measurement (`docs/KRAKEN_S2_FABLE.md` §6). Since then three more programmers found the same direction, but only this run's page interval excludes 0 (see the session-2 finding above); the case for offering it rests on the direction, which a short retrain on corrected data (R11) gives as well.
3. **Credentials:** three credentials of services outside this project were shown in a session's output in November. Two of them were tested on 4 Dec and need no renewal: they are unused values left over from a first installation and give access to nothing. The third is handled outside this repository (noted in the planning server's handoff file). None of the three is in this repository: a pattern scan of all 410 commits on 4 Dec found no credential.
4. **Amendments:** A3 (donor rule and practice side; the 12 Nov visualisation rerun is one more case for it) and A5 (sham noise floor for page-level sessions) are proposed, not adopted. A4 (page-clustered intervals) is adopted.
5. **Training jobs** need your OK, because they use the GPU on the trainer's card:
   - ~~a C4 continuation on the uncorrected pairs~~ done 14 Nov (`docs/C4_UNCORRECTED.md`, R14): −0.07 and −0.03 points against −0.55 and −0.99; the correction, not the extra training, gives R11's gain;
   - a fine-tune with the first conv layer frozen (Track C).
6. **Article:**
   - authors, availability, funding, AI statement, licences, public release (6 `[TODO]`);
   - length: settled on 9 Dec with the short version (`paper/manuscript_short.md`, about 10,700 words; the journal's pages state no limit). The long draft has about 28,500 words and stays as the extended version;
   - what `paper/factcheck_draft4.md` leaves open (sections E and H: the novelty claim of 5.4, two bibliography entries, `amirgaliyev_comparative_2026` read in full); the draft-3 findings are all resolved (third addendum, 3 Dec);
   - the short version (`paper/manuscript_short.md`): a reading by the authors; its 15 `[TODO]`, four of which need the model readings on asteraix; whether the side result on dead kernel rows and the adapter section stay (`paper/STATUS.md`, decision 5);
   - the open items listed in `paper/STATUS.md`.
7. **Publishing:** the repository and the site are public since 18 Nov; licences (#47, #49), dataset provenance (#50), model identifiers (#51) and the credits on the HF model cards are done. Open (`protocol/PUBLISHING.md`): telling the dataset owner of the defect; authorship and acknowledgements; whether the holders of the private and in-house collections behind `data/` and the atlas images allow them to be public; whether the server paths in the lists and run records are rewritten (audit phase 7: not done, with the reason); a Zenodo DOI for a frozen version.
8. **Branch hygiene and loose ends.**
   - Remote branches: besides `main` none (`fix/sklearn-penalty`, superseded, deleted on 12 Dec; `claude/sklearn-110` and `claude/ci-pins`, merged on 10 and 12 Dec, were never pushed; `claude/article-title` merged as #69 and deleted on 9 Dec; one merged branch deleted on 9 Dec, six on 4 Dec, 17 on 30 Nov).
   - The versions of the Tests workflow are fixed and no longer follow new releases: update the two files in `.github/constraints/` from time to time, both together (their headers say how). The checkout on asteraix needs `fb4bcff` before scikit-learn is raised to 1.10 there, or the atlas probes fail.
   - Audit work that needs asteraix: the `-unique` re-aggregation for v3, whose stored readings were not found (v1 and v2 done 30 Nov, #67), and the cause of the 42 doubled pages (phase 1), `kurrent_twins.py` for the clean and corrupted adapter, the sandbox check (2.9) and the weight replay (2.11).
   - The pack's `describe.md` prints the no-break space like a plain space; several programmers took it for a planted defect (`docs/CONTROLS_REPORT.md` §11.2). Fix before the next pack is built.
   - On asteraix, keep the worktrees `weightspace-blocks` and `weightspace-family`, which hold git-ignored data, until that data is archived.
   - Remove the other worktrees once their sessions are archived. That includes `weightspace-protocol` and the `.claude/worktrees/*` of finished sessions.

**Settled since 8 November**

- The `combined-v1` line count: 5,441 is right. The other figure, 5,243, adds two quantities that are not like-for-like (`paper/factcheck_draft3.md` §12).
- `phase5` and the controls branch are merged (#21, #22). v3 is through the serving path (#20). The Fable replicates are merged (#25, #27, #28; the second p3 attempt, #38). Epic #3 is closed (#30). Atlas levels L0–L3 are done (#32, #39, #40); the report has a closing synthesis and the manuscript a Section 6.6 (15 Nov). The C4 control on the uncorrected pairs is run (R14).

**Not started**

9. Epic #12 (LLM playbook); level L4 of epic #13, which needs a model that passes Gate 2 (none does).
10. TrOCR stage 6 (write-up) is done and merged as of 30 Nov 2026 (CET): `docs/TROCR_REPORT.md`, checked once by a second session (`docs/trocr/stage6_report_factcheck.md`), the corrections in R18 and R19, and Section 7.12 of the article. Stages 0-5 are done and merged (R15 to R19). Not yet reviewed by Tobias as a whole. Open: the parents' corpora question to the model authors (draft not sent); the name of the class "below arm I"; the recoveries above 100 % in stage 3 (p07, p05; read as small excursions inside the noise floor, untested source, report section 3); the second architecture family. Both confirmation halves are read (A on 28 Nov; B on 29 Nov, a second use of its half; R19). Of the stage-5 models on asteraix, only the two C4-big finals read on the confirmation halves (2.5 G) are kept in `~/atr-cache/trocr/stage5/`; the other 20 folders were deleted on 1 Dec 2026, 14:46 CET, with Tobias's approval.
11. Literature: OpenAlex Q4-Q10.
12. A next adapter session designed under A5 (larger practice set, sham noise floor, teacher-forced stop margin).
13. Closed 24.11: kraken session 2 run-to-run variation and step size. Repeats (docs/S2_REPEATS.md): four Fable 5.2 runs all found the parent step, held-out −0.47 to −0.67 (range 0.20 > 0.085 across the four parent-step programmers), so model differences are not interpretable; 0 of 4 pass A4. Fixed-size sweep (docs/S2_PARENT_SWEEP.md): the parent step alone at α 0.10–0.30 gives −0.49 to −0.70 (lowest at 0.20, range 0.21), practice is flat and keeps every α, and the page interval lies below 0 only at α 0.10 and 0.15. Step size accounts for the spread; practice cannot choose it.
14. Done 26.11: E3 of the cross-vendor plan (`docs/XVENDOR_REPORT.md` §7). On the 14 kraken planted defects GPT-6.2 Astra matches Sonnet and Fable (arm (a): 8 repaired, 3 partly), Gemini 4 Argon trails (5 and 2), losing four cells to empty or crashing programs (three hit the default output cap on reasoning). With the parent donor all four programmers repair the same defects; with an unrelated donor GPT repaired or partly repaired 5 of 6 cells, Sonnet 2, Fable 3, Gemini 1 (one attempt each). All four adapter p3 cells reach the same adapter as Sonnet and Fable. Open: a `g2` Gemini attempt with a larger output cap, only if wanted.

## Rules that apply here

- **Compute:** CPU unless stated. Card 1 is the trainer's.
- **Research share:** read-only, with exceptions agreed with the user:
  - the evaluation set `tei/datasets/reichenau-incunabula-wsp/`;
  - the registrations of `kraken-latin_incunabula-wsp-v1` and `-v3`, both disabled;
  - the registration of `kraken-bern-combined-wsp-v1` (Fable replicate of session 2), disabled, 11.11.2026;
  - the evaluation set `tei/datasets/bern-disputation-wsp/` (the 14 `bern-eval` pages), 11.11.2026;
  - the control registrations `kraken-bern-combined-wsp-v1-blank`, `-v1-interp` and `kraken-bern-combined-wsp-opus-s2`, disabled, 12.11.2026.
- **Sessions:** nothing else is registered, uploaded or served by a session.
- **Software and weights:** kraken pinned at 7.0.2. Weights are not committed.
- **Privacy:** no children's first names or other personal data in public repositories.
- **Times:** CET and labelled; logs are UTC.
