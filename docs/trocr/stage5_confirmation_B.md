# TrOCR stage 5: confirmation half, subject B (29.11.2026)

One new read, 29.11.2026 09:27–09:31 CET, card 0: `c4big-B-lr1e-5-s2` (the model `wsp.stage5.select_other` picks for B on discovery, Δ −11.33 [−13.17, −9.52]) on the 1,125 lines of the 12 confirmation objects of `blb-eval-hand`. Requested by Tobias in this session on 29.11.2026 ("create the b confirmation half"), preregistration section 7 and Amendments 1–2 of `docs/TROCR_STAGE5_PREREG.md`. Script `scripts/trocr_stage5_confirm_B.py`, per-line edits in `stage5_confirmation_B.jsonl`.

**Second use of B's half.** The unedited B (29.83 %) and arm I at α 0.3 (22.47 %) were not read again: their per-line edits are those of `docs/trocr/stage4_B_confirmation.jsonl` (stage-4 amendment 6), which also holds the `cross.o` ×1.15 edit and its five shams. B's half has now been seen by four frozen models of two sessions: the edit, arm I, c4big-B-lr1e-5-s2, and the unedited subject. No sham of c4big was read (prereg section 8: discovery half only). No other model, no re-read, nothing registered, no HF or trainer writes.

Statistics as in section 5: Δ in CER points against the unedited B on the same lines, page-clustered paired bootstrap 95 % interval (2,000 resamples).

| model | CER | Δ vs unedited B | vs arm I | class |
|---|---|---|---|---|
| unedited B (`trocr-kurrent`), reused | 29.83 % | – | – | – |
| arm I (α 0.3), reused | 22.47 % | −7.36 [−9.19, −5.47] | – | – |
| c4big-B-lr1e-5-s2 | 13.96 % | −15.87 [−18.75, −12.89] | −8.51 [−9.93, −6.97] | **beats** |

- Arm I replicates on B (taken from the stage-4 read, not repeated here).
- c4big-B-s2 keeps its discovery class: discovery −11.33 against arm I's −3.36 (beats); confirmation interval against arm I entirely below 0.
- Caveat as for A: c4big trains on BLB lines (disjoint objects, audited in Amendment 3); the gain is within the BLB hand.
