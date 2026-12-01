# Held-out sets

Lists that are scored and never practised on in the same session. Side and role of every list, and how often sessions read it, are in [`../README.md`](../README.md); what each list shares with the practice lists is in [`../OVERLAP.md`](../OVERLAP.md). This file says how each list was built.

Built by `python -m wsp.data build --heldout --n 0` unless a section says otherwise: every line of the source, no sampling. Each list is `<set>.jsonl` with `{key, text, image, doc, image_sha256}`; crops under `~/atr-cache/wsp/heldout/<set>/` (git-ignored). `<set>.meta.json` records source, candidates, skipped lines and documents. Lines here are scored once per session after `freeze()` (PROTOCOL.md §3) and by `wsp.baselines` for C0/C1.

*Correction, 30.11.2026 (audit D1).* Until this date this paragraph ended "nothing here is ever a practice line", and the table listed five of the twelve lists. That sentence is false for one list: all 300 lines of the practice list `blb-val-300` are lines of `blb-eval-hand` (and of `blb-eval`), by construction (amendment A3: the only BLB lines the model was not trained on are the eval objects). No run is contaminated by it: the seven sessions that practise on `blb-val-300` are scored on `blb-eval-hand-b`, which leaves those seven objects out. No other practice list shares a line, crop or page with a list here.

| set | lines | candidates | documents | list sha256 |
|---|---:|---:|---:|---|
| blb-eval | 5628 | 5644 | 33 | `0729b93b1b5d594d40eeea80ae498330118c3efdbd4f4bbf73ed317059c5dab1` |
| **blb-eval-hand** | 2272 | 5628 | 29 | `a784ae084058c22bb3afb18165c0bcbc6f41ce3b13f5f22ea9fb277acb9f5091` |
| blb-eval-hand-b | 1718 | 2272 | 22 | `078b208a4e104d4ce165e7d21fdcd963062f308faa6389911a78c09f87116a4f` |
| **bern-eval** | 545 | 545 | 2 | `f7b024e0fab59ae928cb7b0f28fe5a90d01823073ff3111d7d96f1b136d83227` |
| bern-eval-hertwig | 287 | 545 | 1 | `1e318b8230143e0a29d3b1db5a16c6bf5ba42d1e2646076ca24fdefae72d12e1` |
| reichenau-heldout (superseded) | 4374 | 4374 | 2 | `bc58cb742b97b6a510d41ff5aad0992cc446730a20e84b467e25e16e26950255` |
| **reichenau-heldout-unique** | 2614 | 4374 | 2 | `d52ec8d2608614974419ce7eb6ac89758a369d811704b4de05eb940d6e6bece4` |
| gt-fraktur-heldout | 1311 | 1311 | 10 | `89474aa11a109c840f8aa566fa507ae81d9e582996ae7540aa9200ba2612c9cf` |
| newseye-heldout | 2706 | 2706 | 1 | `98bff6b3888936c26c291d8dde84bae139b51491b25ad6097f503db6dc8dfe1a` |
| federal-minutes-heldout | 545 | 630 | 5 | `ddb031e8a1e55c61f0fc39c449ff082392dbd08a3d9cd3596ddba927221f51de` |
| basel-grundbuch-heldout | 1888 | 2004 | 12 | `ff85c86081f10b08109d8373c679ea15d7d93735e7a7b0fb5804fb023b9b9844` |
| schluss-heldout | 308 | 310 | 1 | `98b788d9207d4443ffb898cddd1ebb9b7ec6e05bf7d010b2d72e1835461d281f` |

Two further score sets are kept under `data/practice/` for historical reasons: `kurrent-val-holdout-64` and `kurrent-val-holdout-61`, the page lists of the planted-adapter control. The adapter's test pages (`kurrent-test`, 733 pages, and its 134-page subset) are a draw of the trainer's frozen test side; their page ids are in the run records and no list is committed.

## Audits

- `../overlap-matrix.json` and `../OVERLAP.md` (30.11.2026): every practice list against every list here, by line key, crop hash, page, document and reference text, from the committed lists. It replaces nothing below; it adds the pairs that had no audit.
- `overlap.json`, `overlap-bern-eval.json`, `overlap-blb-eval-hand.json` (`python -m wsp.audit heldout`, 6 and 7 Nov): whether every document is a held-out identity of its corpus, against the five practice lists that existed then. `overlap-blb-eval-hand-trocr-practice.json`: against the TrOCR practice lists. These need the BLB `export.json` and the trainer's held-out configuration, which are on the share: they have not been regenerated with the audit code as corrected on 14 Nov (page ids compared as numbers, missing identity files reported instead of read as "clean"), because the share is not mounted where this note was written. The hashes and counts they record are those of the current lists.
- `<set>.audit.json` for `reichenau-heldout`, `reichenau-heldout-unique`, `gt-fraktur-heldout`, `newseye-heldout`; `../ood/audit.json` for `federal-minutes-heldout`, `basel-grundbuch-heldout`, `schluss-heldout`.

## What the lists do not guarantee

- **Reuse.** `bern-eval` and `blb-eval-hand` have been read after many sessions and for many final models, and both were also the trainer's validation sets for checkpoint selection; no result is corrected for that (counts in `../README.md`, discussion in the manuscript's Limitations).
- **`blb-eval-hand`, object K 2912,28** (found 30.11.2026 by the text column of the matrix). Its three pages are a Middle High German verse fragment; the training projects hold the same verses twice, as objects K 2912,29 and K 2912,3. Of the 52 lines of K 2912,28 in `blb-eval-hand` (and in `blb-eval-hand-b`), 13 have a reference text that also stands letter for letter in a training object, and 41 are within 20 % edits of a line of K 2912,29. No crop hash is shared, so the images differ; whether these are other leaves, other copies or other scans of the same leaves has not been looked at (it needs the images). The object is 2.3 % of the lines of `blb-eval-hand` and 3.0 % of `blb-eval-hand-b`. Every model trained on the BLB train projects has seen that text: `german-xix-blb-v1`, and the large retraining of TrOCR stage 5, whose list `trocr-blb-train-all-f` contains both objects. In the object split of the TrOCR track (`blb-eval-hand.split.json`) the object is in the discovery half (52 of 1,147 lines), not in the confirmation half. For TrOCR stage 5 the discovery-half reads were re-aggregated without it (`../../docs/trocr/stage5_without_K2912-28.md`): no read moves by more than 0.14 points and no ordering changes. The kraken numbers on `blb-eval-hand` and `blb-eval-hand-b` have not been recomputed without the object.
- **`gt-fraktur-heldout`** shares 9 of its 10 documents with `gt-fraktur-300` (split by page; no page, line or crop shared).
- **Documents of Bern 1528** are volumes; every Bern list shares its volume with the others and the split is by page.

## blb-eval

The four handwriting `_eval` projects of `/mnt/wbkolleg_dh_1/tei/datasets/lassberg-blb-gt` (lassberg_eval 446 lines / 7 objects, korrespondenten_eval 452 / 8, unbestimmt_eval 193 / 4, manuskripte_eval 4553 / 14); `drucke_eval` left out because `drucke` was not trained on. PAGE XML rectangles with bottom-edge baselines, cut with `extract_polygons` as the practice set. 16 lines whose baseline is shorter than 5 px are skipped (kraken refuses the cut); their keys are in the meta file. Document = BLB shelfmark; every one is an `export.json` eval object (object-level split, seed 20261023), none occurs in any practice list (`overlap.json`, 06.11.2026). The same projects are the trainer's held-out side for `kraken-german-xix-blb-v1` (docs/MODELS.md, 8.7 % CER) and the gateway's `blb-eval-*` runs.

## bern-eval

Family 1's held-out set: the 6 pages of `A_V_1443_Hertwig_test` (doc 13922499, pages 8/17/26/39/48/55, 287 lines) from the **22.10 export** (`28a16d55`, the only one whose images match their XML; docs/HERTWIG_REVISIONS.md) and the 8 pages of `A_V_1447_Schlussredaktion_test` (doc 13922579, pages 12/30/49/69/89/105/125/142, 258 lines; the 24.10 and 25.10 exports are byte-identical), from `dh-unibe/image-text_bern-disputation-1528`. Lines cut from the Transkribus polygons with `extract_polygons`; none skipped. The split is at page level inside one volume per project, so the audit (`overlap-bern-eval.json`, `wsp.audit heldout`) checks (document, page): every row comes from a `_test` project, no page occurs in any practice list, and none of the 14 pages is among the 168 pages of the two training projects (`A_V_1443_Hertwig_train` 50, `A_V_1447_Schlussredaktion_train` 118), i.e. the data `combined-v1` was trained on.

## blb-eval-hand — family 2's held-out set from 07.11.2026 on

The handwriting part of `blb-eval`, chosen by data properties only (`scripts/build_blb_eval_hand.py`): a subset with the same keys, crops and image hashes, so every reading of `blb-eval` re-aggregates on it exactly. No rule looks at a model's output. Excluded objects: K 2913,17 (a printed book whose reference is the library's OCR, 2,825 lines), K 3123,57 (typescript, 372), K 2911,129 (printed form, 21), K 2912,66 (music notation, 12); excluded page: K 2915-3 p. 10 (outside of a folded letter, 12). Excluded lines: crop taller than wide (103), box over 2.5 times the page's median line height (2), reference of 1–3 characters (9); crops under 8 px high were all in the printed book. Kept: 2,272 lines of 29 objects (lassberg 438, korrespondenten 394, unbestimmt 171, manuskripte 1,269). Audit `overlap-blb-eval-hand.json`: clean against every practice list. **Every family-2 number from 07.11.2026 on is measured on this set**; `blb-eval` stays as it is, for continuity with the reports before that date.

## blb-eval-hand-b — the held-out set of sessions that practise on validation lines (07.11.2026)

`blb-eval-hand` without the seven objects from which `blb-val-300` was drawn (K 2911,103, K 2911,26, K 2911,39, K 2911,46, K 2911,58, K 2912,32, K 2915,3; `scripts/build_validation_sets.py`, seed 20261107): 1,718 lines of 22 objects, same keys, crops and hashes. It is also the own-material set of the out-of-domain exchange for `german-xix-blb-v1` (docs/family/PREREG-ood-exchange.md).

## bern-eval-hertwig

The 287 lines of `bern-eval` whose key begins `A_V_1443_Hertwig_test/` (same keys, crops, hashes): the six Hertwig test pages. Named by the rule of the out-of-domain exchange for `hertwig-v2`; no candidate reached the rule, so it was not read under it.

## gt-fraktur-heldout, newseye-heldout — the print sets of the latin_incunabula candidates (07.11.2026)

`gt-fraktur-heldout`: 35 pages of `dh-unibe/image-text_gt-fraktur` set aside before any reading, 1,311 lines of 10 documents. `newseye-heldout`: 8 pages of the NewsEye ONB newspapers, 2,706 lines. Each has an audit against its two practice lists (`<set>.audit.json`): no page, line key or crop shared.

## federal-minutes-heldout, basel-grundbuch-heldout, schluss-heldout — the out-of-domain exchange (08.11.2026)

Built by `scripts/build_ood_pools.py` and `scripts/build_schluss_pool.py`: a quarter of each source's documents is drawn with `random.Random(20261108)` before any model reads a line (for the Schlussredaktion volume: the 11 pages that were in no earlier list); the rest is the practice pool (`../ood/<source>.split.json`). From `federal-minutes-heldout` the 85 lines were removed whose source document (`docId_<n>` in the file name) also occurs in the pool, because the Transkribus document id of this corpus is a container and not the source document; 545 lines of 30 source documents remain. From `basel-grundbuch-heldout` the 114 lines of the 9 land-register volumes that also occur in the pool were removed in the same way (1,888 lines, 111 pages, 93 volumes). `schluss-heldout` is 11 pages (308 lines) of `A_V_1447_Schlussredaktion_train` that were in no earlier list; it was never read, because no candidate reached the rule that names it. Audit: `../ood/audit.json`.

## reichenau-heldout-unique — the own-material set of the latin_incunabula candidates, every line once (30.11.2026)

`reichenau-heldout` (60 pages of the train shard of `dh-unibe/image-text_reichenau-inkunabeln`, lines on 58 of them; docs/RESULTS.md R4) lists 4,374 rows for 2,614 lines: 42 of the 58 pages are in the source under two document ids (1895716 and 1896704) with the same line keys, texts and crops, so every score on it counted those pages twice (docs/AUDIT_2026-11-14.md A1). `reichenau-heldout-unique` keeps the first row of each key in source order (`scripts/build_reichenau_heldout_unique.py`): the same keys, crops and image hashes, so every stored reading of the old list re-aggregates on it exactly, and it is what `python -m wsp.data build --heldout --n 0 --dedupe` gives from the same source. Audit (`reichenau-heldout-unique.audit.json`): no page, line key or crop shared with `reichenau-val-300` and `reichenau-val-conf-300`, no line listed twice. The old list is unchanged and marked superseded in its meta file, because the sessions of 7 and 8 November were scored on it and their records name its hash. Why the source holds the 42 pages under two documents is not established yet (it needs the shard, which is not on this server).
