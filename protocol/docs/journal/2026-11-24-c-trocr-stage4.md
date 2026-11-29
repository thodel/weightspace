# 2026-11-24 · TrOCR stage 4: programmers on healthy models

**Type:** programmer sessions and comparators · **Subjects:** A `from-kurrent-v2` (donor: its parent
`trocr-kurrent-XVI-XVII`), B `trocr-kurrent` (donor: the English IAM base) · **Programmers:** Sonnet 5.5,
Fable 5.2 · **Held-out touched:** `blb-eval-hand` split by object; discovery half (1,147 lines) once per
model; confirmation half (1,125 lines) once, for B only, on 25–26 Nov · **Source:**
`docs/TROCR_STAGE4_PREREG.md` (amendments 1–6), tables `docs/trocr/stage4_*.md` · **Result:**
[R18](../results.md#r18)

## Plan

Stage 3 showed that a donor makes repairs easy on damaged models. Stage 4 asks the real question on
healthy ones: does a programmer's edit beat what one global interpolation toward the donor (arm I)
gives? Preregistered before any session, grid cell or held-out read; the open decisions confirmed by
Tobias on 20 Nov.

## Found

On the discovery half, Δ in CER points against the unedited subject:

| | A | B |
|---|---|---|
| arm I (best α on practice) | −4.09 [−5.13, −3.10] | −3.36 [−4.51, −2.23] |
| best exchange cell (224 passes) | −2.17 | −1.30 |
| best programmer | −3.73 (Sonnet, pull toward the donor) | −0.70 (cross-attention output ×1.15) |
| donor absent, or blind | nothing kept | the same ×1.15 edit (Fable); nothing (blind) |

- On A every kept edit is a pull toward the donor.
- On B the ×1.15 edit was found by three sessions, one of them without the donor; it is real (shams
  null) and about a fifth of arm I.
- **Confirmation half, B only (25–26 Nov):** the edit −2.06 [−2.86, −1.31], arm I −7.36 [−9.19, −5.47];
  the edit stays below arm I. A's confirmation half is unread.

## Changes

- **Gate 4 is not met on either subject:** no frozen model beats arm I.
- Open for Tobias: the name of the class "below arm I" (not defined in the preregistration) and whether
  A's confirmation half is read.
