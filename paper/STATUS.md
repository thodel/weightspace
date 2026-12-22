# Article for JDMDH: status and open items

State: 30 November 2026.

- **Draft:** draft 4 of `manuscript.md` (30 Nov, after audit phase 4), about 28,500 words in the file, 15 `[TODO]`; build with `./build.sh` (needs pandoc 2.11 or later; this server has 2.9). Draft 1 is `manuscript_v1_draft.md`. What changed is in the last update of this file; the record of the check is `factcheck_draft4.md`.
- **Fact-check:** a second-instance fact-check of draft 3 (`factcheck_draft3.md`, 10 November) found five main problems, all fixed in `24d2102`:
  - page intervals in Table 10;
  - the RQ2 sentence on retraining;
  - `latin_incunabula` v3, missing from 7.10, the abstract, RQ2 and the conclusion;
  - the step wording in 7.8;
  - the Fable numbers, now on `main`.
- **Folded in on 11 Nov:** R13 (7.10) and the phase-5 adapter session with the Opus programmer (9.3); see the update at the end of this file.
- **Folded in on 15 Nov:** the activation atlas (epic #13, `docs/ATLAS_REPORT.md`) as Section 6.6. The abstract, RQ1, 9.1 and the conclusion do not mention it yet.
- **Folded in on 29 Nov:**
  - kraken session 2 rerun by four other programmers (Fable 5.1, Fable 5.2, Gemini 4 Argon, GPT-6.2 Astra), the Fable 5.2 repeats and the fixed-size step sweep: a new paragraph at the end of 7.4; RQ2, 9.1 item 5, 9.2, the abstract and the conclusion now report a shared direction, not a single gain;
  - the planted defects rerun with Fable 5.1, Gemini and GPT: a paragraph at the end of 7.6; the sentences on the programmer who measures (abstract, RQ2, 9.2, limits, conclusion) and on the unrelated donor are qualified;
  - the adapter replicates with Gemini and GPT (E1): 9.3;
  - the limits no longer say that no non-Anthropic model was used.
  - Already in the text before this pass, though listed as missing: the adapter Fable replicate (9.3) and the C4 control on the uncorrected pairs (7.11).
  - No new tables were added (tables are numbered by hand in the text); the new results are in prose.
- **Folded in on 30 Nov:**
  - the epic #3 readings on unseen lines (`docs/viz/README.md`, #30) as a new Section 6.7: probes hold, about two thirds of deletions are never formed, two block roles and the α = 1.5 exchanges do not hold, the Bern overlay was confounded by the donor; 7.2, 8.2, RQ1, RQ3, 9.1 item 2, the abstract and the conclusion follow. The four withdrawn part-block hypotheses were not stated in 6.x or 8.x; 7.2's "asymmetry" sentence is now qualified.
  - the TrOCR track: readings and seed null (R15, R16) as Section 6.8; planted defects, edits on healthy models and retraining (R17–R19) as Section 7.12; contributions, 2.2, RQ1, RQ2, 9.1 item 7, 9.2, 10, the abstract and the conclusion follow. New reference `li_trocr_2023` (check the entry).
  - The title now names both families (9 Dec): "two families of recognisers, kraken and TrOCR".
- **Not yet in the text:** nothing from the merged results. B's confirmation read for the C4-big model (29 Nov, R19, a second use of that half) is in 7.12 since 30 Nov. Open: the class "below arm I" of R18, left to Tobias.
- **TrOCR stage 6 (30 Nov, CET):** the report `docs/TROCR_REPORT.md` was checked against the result files by a second session; its corrections are in R18, R19 and Section 7.12 (the "beaten at every setting" sentence now says retraining matched or beat arm I and that programmers and retrains were not compared directly; the sibling average is the uniform average of A and six siblings, best of eight variants; the confirmation half was read for one C4-big final per subject). Items 5a to 5e of the check (7.11 rule wording, hedging of the uncorrected-pairs control, "37 public models", Appendix A wording) were applied on the same day; the Appendix A wording is a reading of what was meant and should be confirmed by the authors.

Title: *What can be read from, and edited in, the weights of text recognition models? Readings and edits on two families of recognisers, kraken and TrOCR, and what they showed about our data*.

Draft 3 adds the experiments the internal review (`review/internal_review_2026-11-07.md`) and the fact-check (`review/factcheck_2026-11-07.md`) asked for: seed null (6.3), the 43-model comparison (6.4), planted defects with diffuse and unrelated-donor cases (7.6), practice sets that are not training data with six programmers (7.7), sham and averaging controls (7.8), global interpolation (7.9), block exchange and the `latin_incunabula` candidate (7.10), margins at deleted frames (8.2). Source reports: `docs/SEED_NULL.md`, `docs/ZOO_SURVEY.md`, `docs/MODEL_FAMILY.md`, `docs/CONTROLS_REPORT.md`, `docs/RESULTS.md` R4-R8.

## How the nine-part narrative maps to the draft

| # | Narrative part | Section | Status |
|---|---|---|---|
| 1 | Text recognition is established | 1 | drafted; check claims about each platform with the authors |
| 2 | Variety of models, many with kraken, even in the standard setup | 2 | drafted; 27 of 37 public models use the standard stack (zoo survey, complete 13 Nov) |
| 3 | LLM can deal with weights ("white-boxing") | 3 | drafted; wording of "white box" to be agreed |
| 4 | Research questions: from comparison to adaptation | 4 | drafted |
| 5 | Existing research on explainability of text recognition | 5 | drafted; OpenAlex queries Q4-Q10 incomplete (quota), logged in `docs/SEARCH_LOG.md` |
| 6 | Comparison of models, with intermediate results | 6 | drafted; 43 models, seed null; zoo survey complete (37 of 37, #36), folded into 6.3, 6.4, RQ1 and the findings list on 13 Nov |
| 7 | Adaptability of weights, with intermediate results | 7 | drafted; all controls run, C4 in 7.11, v3 in 7.10 |
| 8 | Both parts combined | 8 | drafted; margins measured |
| 9 | What we learned about the inner workings of LLMs | 9 | scoped down; 9.3 reports the first adapter track, the phase-5 session and its Fable, Gemini and GPT replicates |

## Two interpretations to confirm

1. **Part 3, "white-boxing LLMs"**: read as using a language model to open up neural networks instead of evaluating them from outside. If opening up the LLMs themselves was meant, parts 3 and 9 change.
2. **Part 9**: the experiments study text recognition networks; the only language model is the programmer. Section 9.3 says so. Part 9 supports claims about LLM internals only if the adapter track is run.

## Summary of the results the article reports

- Readings: traces of fine-tuning; two survive a seed null (blank bias relative to other biases, rare rows); lineage recoverable in the zoo for fine-tunes that did not move far; front end generic, recurrent stack individual.
- Edits: 15 proposed edits in two sessions on training lines, no held-out gain; repeated on unseen practice lines one small gain (-0.19 to -0.39 points), an interpolation toward a sibling, not matched by 20 shams, page-clustered intervals include 0.
- C4 retrain on corrected data (branch `claude/c4-retrain`, merged): -0.55 (1e-5) and -0.99 points (5e-5) held-out, Hertwig lines only; at least as good as the best edit (Section 7.11).
- Positive control: repairs of localised defects by programmer, blind programmer and rule list alike; diffuse damage only by the programmer who measures; unrelated donor: no rebuilding.
- Two candidates from systematic block exchange (`latin_incunabula` v1, v2): both read held-out Fraktur better (-0.2 to -2.0 points) but cost abbreviation signs or the own collection; neither qualifies under the pre-registered rule (RESULTS R9). v3 below.
- Fable 5.1 on the validation sessions (7.7): `xix-blb-v1` 0 of 9 edits kept; `combined-v1` half-way toward the sibling, practice 13.86 → 11.60, held-out −0.02.
- `latin_incunabula` v3 (RESULTS R12, now in 7.10): output layer moved half-way without the abbreviation rows. NewsEye −1.66 [−2.02, −1.30], MUFI share +0.014. It qualifies under a rule with minimum effects, which was set after R9's numbers. Serving path not worse. Registered and disabled.
- Exchange on out-of-domain material (R13): first-convolution exchange −0.35 to −1.07 points held-out, below the preregistered minimum. No exchange across lineages.
- Phase-5 adapter session (`docs/PHASE5_REPORT.md`, in 9.3): one attention direction, practice −10.45 points, 733 held-out pages +0.24 [−3.5, +3.9]. A Fable 5.1 replicate (`docs/PHASE5_FABLE_REPORT.md`, in 9.3) kept the same edit with byte-identical readings, and one of three random shams passes the keep rule.
- Data findings: a dataset export that paired 44 of 50 pages with wrong images (repaired); a held-out set that was half a printed book (replaced); 39 of 59 validation pages of the Reichenau incunable dataset are byte-identical to train pages.

## Decisions needed from you

1. Authors and corresponding author; wording on AI assistance (Section Declarations).
2. Data and code availability: repository and datasets are private; what is published, under which licence, where (Zenodo / HAL / GitHub).
3. C4, the adapter track and the phase-5 adapter sessions are done. The control on uncorrected pairs was run on 14 Nov (no gain; `docs/C4_UNCORRECTED.md` §B.4 has the sentence for 7.11); 9.3 now has the Fable, Gemini and GPT replicates.
4. Spell out BLB, holding institutions, archival signatures (Section 2.2).
5. Length: the main text (about 22,900 words) is more than three times the 7,000 words an editor would expect; cut or split (data findings paper, harness report). **Decided on 9 Dec: one short article.** `manuscript_short.md` is that version: about 10,700 words from abstract to conclusion, of which about 450 are in three tables; ten sections, two figures, 15 `[TODO]`. It was condensed from draft 4 without new results, and `manuscript.md` stays as the extended version, to be deposited and cited (a new `[TODO]`). The journal's submission and editorial-policy pages, read on 9 Dec, state no length limit. Checked on 9 Dec: every number occurs in draft 4 (script), citation keys and file paths exist, and a second model instance compared it with draft 4 (eight findings, all corrected). Its length stays as it is (Tobias, 9 Dec). Open: a reading by the authors; the four `[TODO]` that need the model readings; whether the side result on dead kernel rows and the adapter section stay.
6. The playbook epic (`docs/epics/EPIC_LLM_PLAYBOOK.md`) is a candidate follow-up paper, not part of this one.

## How to submit (from the journal's pages, read on 7 November 2026)

- JDMDH accepts a PDF prepared in Word or LaTeX. Its template is used only after acceptance.
- Deposit the manuscript as a preprint (not as a journal article) in HAL, arXiv or Zenodo,
  create an Episciences account, then submit the archive identifier at jdmdh.episciences.org.
- Single-blind review: reviewer names are not shown to authors. A chief editor decides within
  5 days, appoints at least two reviewers within 7 days, and reviewers have 30 days.
- Original work only; an extended version of a workshop paper is allowed. English.
- Datasets must be described with access conditions. Orcid is strongly requested.
- No charges. Articles are CC-BY 4.0.
- There is a "Communications - Reports" route for software, datasets and large projects (short
  articles); not the right fit for this manuscript, but the harness itself could be a report.

## Build

`PANDOC=/path/to/pandoc>=2.11 ./build.sh` writes `build/manuscript.docx` and `build/manuscript.tex`.
No TeX and no SVG converter are installed on this server, so figures stay as SVG links in the Word
build; convert them (`rsvg-convert`) on a machine that has the tools, or let `build.sh` do it there.

## Open TODO markers (11)
For the authors (10): authors; holding institutions and archival signatures; data and code availability (three places: repository, the four unpublished model files, the two datasets); the AI statement (two: personal check of the numbers, wording and journal policy); competing interests; funding; acknowledgements. Numbers to recompute on asteraix (1): the clean and the corrupted adapter on 61 pages (9.3; needs card 0). Recomputed 22 Dec: blank bias on shared rows for the five seed runs (6.3) and the survey pairs (6.4); the probes and the atlas with the corrected alignment (6.7); the third incunabula candidate's abbreviation counts on 2,614 lines (7.10). Resolved in draft 3: the 9.55 % duplicate (two different line sets, 9.554 % and 9.551 %, coincidence), zoo survey, blank bias relative form, positive control, validation-based practice.

## Update 11 Nov 2026 (CET)

- Second-instance fact-check done (`paper/factcheck_draft3.md`); the three high and most medium findings are fixed in the manuscript (7.7 page intervals, RQ2 retraining sentence, latin v3 in 7.10/abstract/RQ2/conclusion, 7.8 step wording, table cross-references, k11 row, donor-rule wording, Appendix B rows, 43-vs-30 wording).
- Folded in: R13 (out-of-domain exchange, 7.10) and the phase-5 adapter session (9.3, abstract, conclusion).
- Fact-check items fixed on 14 Nov: the remaining medium findings (`c156b63`) and the low ones (`bca580c`: 27 edits, not 28; "two earlier statements"; six programmer runs; run times; standard deviations; 9.3 layers). Still open: the fact-check did not cover sections 1-6, 7.1-7.5, 8.1, 8.3, 10 and the appendices apart from B.
- Length is now about 19,100 words (target about 7,000).

## Update 14 Nov 2026 (CET): C4 control on the uncorrected pairs folded in

Abstract, 7.11 (new paragraph "Control on the uncorrected pairs"), RQ2, item 5 of Section 9, the practitioner paragraph, "Open controls" and the conclusion now report the control (docs/RESULTS.md R14, docs/C4_UNCORRECTED.md): no gain on uncorrected pairs (−0.07 and −0.03 against −0.55 and −0.99), so the C4 gain is attributed to the correction, with the limits stated (fully broken pairing, one subject, three seeds, two learning rates). The sentences are not yet fact-checked against the sources. Length about 19,950 words; 5 `[TODO` markers.

## Update 30 Nov 2026 (CET): erratum for the Reichenau held-out numbers, manuscript not yet changed

`reichenau-heldout` listed 42 of its 58 pages twice (docs/AUDIT_2026-11-14.md A1; docs/RESULTS.md, errata to R4, R9 and R12). The manuscript text is **not** changed yet, because only the totals are recomputed; the abbreviation counts and intervals need the candidates' readings. Section 7.10 has to change as follows once they are in:

- "scored once on 4,374 held-out lines on 58 pages" → 2,614 held-out lines on 58 pages.
- First candidate on its own collection: "4.99 against 5.01 percent, Δ −0.03, interval [−0.07, +0.02]" → 4.72 against 4.74 percent, Δ −0.02, interval [−0.07, +0.04] (final, from the stored per-line counts).
- Second candidate: "reads the incunabula slightly worse (+0.04 points)" → +0.04 points with an interval that includes zero ([−0.01, +0.08]); it is no longer worse by the rule (final).
- Pending: the MUFI counts and intervals (532 → 731, +0.11; 532 → 551, +0.01 "interval excluding zero"), the lowercase share (−0.08), and with them whether the second candidate is still disqualified. The serving-path numbers and the two Fraktur sets are not affected.
- Wherever the abstract, RQ2 or the conclusion say that neither of the first two candidates qualified: v1's case is not in doubt; v2's is open until the MUFI interval is recomputed.

Also from the audit: the adapter planted-defect score set shares three pages with the practice draw by reference text (docs/ADAPTER_REPORT.md A3, correction of 30 Nov); the reported 0.517 becomes 0.531 on the 61 other pages, clean and corrupted values still to be recomputed. "0 of 27 edits" is already in the manuscript; docs/CONTROLS_REPORT.md now agrees, and its "10 within 0.01 point" is 9.

## Update 30 Nov 2026 (CET), second: audit phase 3 (analysis code), manuscript not changed

The analysis code behind four statements of the manuscript was corrected (docs/AUDIT_2026-11-14.md C2 to C7; protocol amendment E2). The manuscript text is **not** changed. Sentences to revise in draft 4:

- **6.4, "Relative to the other biases the blank bias rises in 14 of 14 documented parent-child pairs (7 of 7 public ones)":** the count is over all rows of each model. On the rows both codecs share it is confirmed for 7 pairs (docs/ZOO_SURVEY.md T6) and open for 7, among them 5 of the public pairs, until the survey is run again on asteraix. Any in-house range quoted as +0.16 to +0.57 becomes +0.20 to +0.59 on shared rows for the five pairs known (`xix-blb-v1` +0.570, not +0.163).
- **6.4, "all four criteria" for the public pairs:** 1 of 5, not 1 of 7; the two Arabic-script pairs cannot be judged with the Latin proxy. "13 of 14" for the growth of special rows becomes 11 of 12 without them.
- **Seed null (6.x and conclusion point 1):** do not cite "3 and 2 of 10 seed pairs (chance)"; the criteria (a) and (b) are 7 and 8 of 10 in the other orientation. The sizes carry the result (norm ratio 0.99–1.00 against 1.23; bias change −0.02 to +0.03 against −0.73 to −0.77). "+0.53 to +0.55" for the relative blank bias of the five runs is the all-rows figure; the shared-row figure is open (for `hertwig-v2` it is +0.538 against +0.520).
- **9.x, adapter: "a logit-lens reading names directions that lower the end-of-turn token":** the sign is arbitrary. Say that the end-of-turn token loads strongly on these directions; the edits (removing or scaling a direction) are unaffected.
- Not affected: every CER, interval, keep decision and held-out read. The output-geometry figure (if used) has two redrawn classes (docs/viz/README.md, correction of 30 Nov); the TrOCR C0 token column is not cited in the manuscript.

## Update 30 Nov 2026 (CET), third: draft 4 (audit phase 4)

Draft 4 carries out phase 4 of `docs/AUDIT_2026-11-14.md`. The two updates above ("manuscript not yet changed", "manuscript not changed") are now applied to the text.

- **Contradictions removed (E3):** controls "open" in 3.2; page resampling "has not been done" in 7.1; "absence of a kept edit" in 7.6; "retraining was not run" in A.1; the freezability result of 9.1 is now reported in 7.10 and limited to the one model it rests on.
- **Superseded numbers (E4, A1, C2, C4, C7, C3):** the zoo counts; Reichenau totals on 2,614 lines in 7.10 (4.72 against 4.74 percent; the second candidate no longer reads its own collection worse, and its small loss of abbreviation signs is open); blank bias on shared rows in 6.3 and 6.4 (0.40 to 0.59 for three in-house pairs; confirmed for 7 of 14 survey pairs); the seed-pair counts replaced by the sizes; 11 of 12 pairs without the Arabic-script ones; the adapter's directions without a sign; 0.531 on 61 pages.
- **Disclosures (E7, B3, D5):** preregistrations of the first two sessions in the same commit as their results, and two records of Session 2's expectations; the held-out files were not hidden from the sandbox in the kraken and adapter sessions (scan of 305 programs); the rule list was written by the session that planted the defects; training-side practice lines in the positive control; the sibling donor trained on 216 of 513 validation lines; 9 of 10 documents of the Fraktur ground-truth set also supply practice lines; the 134-page adapter subset; the reruns of Session 2 ran in rounds, one first attempt was set aside, and the readings named the interpolation; held-out reuse counts in Section 10; Appendix B has 15 more rows.
- **Results folded in (E6):** v3 through the serving path (7.10); everything else of E6 was already in the text by 30 Nov. The Reichenau finding (39 of 59 validation pages identical to training pages) is still only in `docs/RESULTS.md` R4; it belongs in Appendix A if the data findings stay in this article.
- **Fact-check (step 6):** the sections never checked were read against the reports by five separate instances; about 150 findings, all applied or listed as open in `factcheck_draft4.md`. Larger ones: Table 3 mixed two definitions in its Kurrent row; "22 singletons" is 19; the sweep of 7.2 ran after Session 1; GPT's repair of the diffuse noise was not an interpolation; Gemini and GPT kept blends in which the sibling outweighs the parent; two of 13 TrOCR models have another decoder configuration; the decoder moves five to seven times more than the encoder.
- **Abstract and conclusion rewritten:** the abstract is about 490 words (was about 760), the conclusion three paragraphs. RQ2, 9.1, 9.2 and 10 are corrected in place, not rewritten.
- **Front matter, figures, references:** "Draft 4 of 30 November 2026"; Figures 1 to 6 are cited in the text; four entries of `references.bib` corrected by hand (a re-export from the reference manager would undo this: Chagué; the publisher of `terras_inviting_2021`; `howpublished` in three `@misc` entries).

**Not done, and why:**

- **Length (audit step 7, decision 4):** the text is not cut. With the disclosures it grew to about 28,500 words. Cut to about 7,000, or split off the data findings and the harness report: to decide.
- **Title:** changed on 9 Dec to name both families (kraken and TrOCR).
- **One recomputation on asteraix left** (the adapter on 61 pages, card 0; four done on 22 Dec, see the update of that day). The run order is in `docs/AUDIT_2026-11-14.md`, phases 1 and 3.
- **The author-side TODOs** (10).
- **Before submission:** recheck the novelty claim of 5.4 against the databases the search could not reach; read `amirgaliyev_comparative_2026` in full; check two bibliography entries against their sources (`factcheck_draft4.md`, section E).
- The edits of this pass have not been read by a second instance.

## Update 30 Nov 2026 (CET), fourth: Reichenau abbreviation counts in 7.10

The abbreviation counts and intervals of the first two candidates were re-aggregated on the 2,614 lines from their stored readings on asteraix (`python -m wsp.candidates latin_incunabula-unique`, `docs/family/candidates-latin_incunabula-unique.md`). The `[TODO]` in 7.10 is gone.

- First candidate: MUFI 342 → 451, +0.10 [+0.08, +0.12]; lowercase −0.07. It still loses abbreviations.
- Second candidate: MUFI 342 → 352, +0.01 [−0.002, +0.020]; no abbreviation interval lies entirely above zero. With its own-collection change (+0.04 [−0.01, +0.08]) it **meets the rule fixed beforehand**, at the margin. 7.10, the abstract, RQ2, the conclusion and Appendix B say so. The rule's serving-path reading has not been run (needs Tobias).
- Third candidate: its stored readings were found in the score cache under its weight digest and re-aggregated on 22 Dec (`docs/family/candidates-latin_incunabula-v3-unique.md`): it still qualifies; 7.10 and the short version now say so.

## Update 30 Nov 2026 (CET), fifth: audit phase 5 (documents and data descriptions)

The manuscript was not edited in this phase. Three things it should take up at the next pass:

- **A held-out object with training-side text.** Object K 2912,28 of `blb-eval-hand` (52 of 2,272 lines; in the discovery half of the TrOCR split) is a verse fragment whose text is also in two training objects (`data/heldout/README.md`). It moves no stage 5 read by more than 0.14 points (`docs/trocr/stage5_without_K2912-28.md`); the kraken numbers are not recomputed. A sentence for the "Held-out reuse" or the data bullet of Section 10.
- **Amendment A3** now carries a correction: validation-side practice holds for the validation sessions and the adapter sessions, not for the planted-defect controls and the reruns of session 2. Sections 3.2, 7.4 and 7.6 already say which practice set each used; Appendix B has no row for the correction yet.
- **`data/README.md` and `data/OVERLAP.md`** can be cited in the data-availability statement as the description of every list and of what the lists share.

## Update 4 Dec 2026 (CET): second incunabula candidate through the serving path

7.10 and Appendix B now carry the serving-path reading of the second candidate (v2) that the rule asks for: 58 pages, not worse and not measurably better (median page difference 0.00 [−0.04, +0.03]; character-weighted −0.03 [−0.07, +0.01]). It is registered and disabled; whether to enable it is for Tobias to decide. Numbers: `docs/RESULTS.md` R9.

## Update 22 Dec 2026 (CET): four recomputations on asteraix (CPU)

- 6.3: seed null rerun from the weights; on shared rows the blank bias rises by +0.545 to +0.570 in the five runs; "all four" holds in 0 of 10 seed pairs in both orientations (`docs/SEED_NULL.md`).
- 6.4: the open survey pairs read from the weight files (found by sha256 in local caches, `scripts/zoo_blank_weights.py`); 14 of 14 documented pairs rise on shared rows, +0.12 to +1.35 (`docs/ZOO_SURVEY.md`).
- 6.7 / 6.6: probes, overlays and atlas rerun with the codec-form alignment; no value moves by more than 0.01, no verdict changes (`docs/viz/README.md`, `docs/ATLAS_REPORT.md`).
- 7.10: v3's readings were in the score cache; on 2,614 lines it still qualifies (MUFI +0.013 [+0.001, +0.025]; `docs/family/candidates-latin_incunabula-v3-unique.md`).
- Four `[TODO]` markers removed from each version (11 remain in the full one: ten author-side, the adapter). Not read by a second instance.
