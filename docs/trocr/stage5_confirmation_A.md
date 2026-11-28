# TrOCR stage 5: confirmation half, subject A (28.11.2026)

One read each, 28.11.2026 16:38–16:42 CET, card 0, on the 1,125 lines of the 12 confirmation objects of `blb-eval-hand` (54,629 reference characters). Approved by Tobias ("Read A only", relayed by the planning session, 28.11.2026); preregistration section 7 and Amendments 1–2 of `docs/TROCR_STAGE5_PREREG.md`. Script `scripts/trocr_stage5_confirm_A.py`, per-line edits in `stage5_confirmation_A.jsonl`. No B read, no other A model, no sham, no re-read, nothing registered, no HF or trainer writes.

Statistics as in section 5: Δ in CER points against the unedited A on the same lines, page-clustered paired bootstrap 95 % interval (2,000 resamples).

| model | CER | Δ vs unedited A | vs arm I | class |
|---|---|---|---|---|
| unedited A (`from-kurrent-v2`) | 20.40 % | – | – | – |
| arm I (α 0.6 toward `XVI-XVII`) | 16.83 % | −3.57 [−4.40, −2.72] | – | – |
| c4big-A-lr1e-5-s3 (selected by `select_other`) | 10.40 % | −10.00 [−11.36, −8.51] | −6.43 [−7.76, −5.03] | **beats** |

- **Arm I replicates on A.** Upper end of the interval −2.72, far below −0.5; the discovery half gave −4.09 [−5.13, −3.10]. No correction to R18 is called for by the rule of section 7.
- **c4big-A-s3 replicates its discovery class (beats).** Discovery: Δ −9.48, vs arm I −5.38 (beats); confirmation: Δ −10.00, vs arm I −6.43, interval entirely below 0.
- Shams: section 8 calls for them on the discovery half only; none were read here.
- Caveat as before: c4big trains on BLB lines (objects disjoint from the held-out set, audited in Amendment 3), so the gain is within the BLB hand and says nothing about other material.
- The confirmation half of B was not touched here; B's reads remain those of the stage-4 confirm branch.
