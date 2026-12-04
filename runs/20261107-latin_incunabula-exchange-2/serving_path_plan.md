# Serving-path reading of v2: fixed before the reading (2026-12-04T14:02:37Z)

At the user's request (4 Dec 2026). v2 meets R9's rule on the Reichenau list without duplicates (docs/RESULTS.md R9,
erratum of 30 Nov 2026); the rule's next step is this reading.

- As R4 and R12: 58 pages of `datasets:reichenau-incunabula-wsp/reichenau_eval`, unedited model and v2 in the same
  gateway run, scored by page name with `score_ground_truth`, compared with `wsp.serving_path` (paired over pages,
  2,000 resamples, seed 20261106). The pages are read once by v2, apart from a 3-page smoke run.
- Worse: the 95 % interval of the median page delta or of the character-weighted delta lies entirely above 0.
- v2 is registered disabled, enabled for the reading only and disabled again afterwards, whatever the result. The rule
  would enable it if it is not worse; that stays a separate decision of the user.
