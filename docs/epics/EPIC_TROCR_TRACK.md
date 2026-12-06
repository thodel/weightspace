# Epic: the same experiments on TrOCR (a transformer line recogniser), after kraken (CNN/LSTM) and Qwen (QLoRA)

Proposed 11 November 2026. Status: prepared, not started. Owner: Tobias Hodel. Related: docs/MODELS_TROCR.md (the inventory this epic rests on), docs/PROTOCOL.md,
docs/RESULTS.md (R1-R13), docs/MODEL_FAMILY.md, docs/ZOO_SURVEY.md, docs/SEED_NULL.md, docs/CONTROLS_REPORT.md, docs/ADAPTER_REPORT.md, docs/PHASE5_REPORT.md,
`wsp/subject.py` (the `Subject` interface), `wsp/kraken_subject.py`, `wsp/lora_subject.py`.

## Question

Do the findings about weight reading and weight editing transfer to a third architecture: a vision transformer encoder with an autoregressive text decoder, trained in-house
(`dh-unibe/trocr-*`)? The kraken results were: lineage is readable, the front end is generic and the recurrent stack individual, two traces of fine-tuning survive a seed null,
edits that look good on practice lines do not transfer, the one gain is an interpolation, a retraining does as well, an exchange of blocks can stabilise a model at a price. The
adapter results were: no donor, the metric (looping) is chaotic, one practice gain that does not transfer. TrOCR sits between them: **full fine-tunes of one shared base with an
identical tokenizer** (so donors exist, as in kraken, and tensors align by name), but a decoder that is a text model with its own language prior (so the "implicit language model"
question of the article becomes testable), and an autoregressive readout (so loops and length matter, as in Qwen).

## Verdict of the preparation (11 November 2026)

**Feasible, and richer in lineage than the other two tracks; the cost is in the engine and not in the idea.**

For:

- **The family exists and is ours.** Six base-size in-house models descend from `microsoft/trocr-base-handwritten` (docs/MODELS_TROCR.md): a documented chain of four, two models that share data but not the parent,
  four of them public and two (`...-v2`, `...-full-v1`) private but readable by us. Fine-tune distance spans 1 to 20 epochs and 54 k to 450 k samples. No training is needed for stages 0 to 3.
- **Alignment is trivial.** Same shapes and tokenizer, so a parent, sibling or earlier model is a donor for every tensor, with the donor rule of the proposed amendment applicable as it stands.
- **Same lines as the other tracks.** `data/heldout/blb-eval-hand` (2,272 lines) is read by the kraken `xix-blb-v1` (9.55 %, and by `xix-v1`, its parent) and can be read by TrOCR lines; the Qwen page models were scored on other pages (733 test pages), so the page models stay a separate comparison. The
  BLB train side is unseen by the TrOCR models, which satisfies the practice-side rule for this subject.
- **The harness has the seams.** `Subject` needs `describe`, `tensors`, `set_tensor`, `forward`, `save`; a `TrocrSubject` is one class and an ops table of names; the Session, keep rule, controls and
  aggregation scripts are architecture-independent.
- **The gateway serves four TrOCR models** (line level, 1,500 MB each), so an exported edited model can be read through the serving path as for R4 and R12 (with the user's OK, registry writes).

Against, and what the epic must design around:

1. **Cost per pass.** 334 M parameters, beam search 4, up to 256 tokens per line: a pass over 300 lines is minutes on a card and slow on CPU. The kraken rules (CPU unless stated; card 0 only with 12 GB free) are
   kept as written; the model needs only 2 to 4 GB, so the 12 GB rule is the binding one and has to be met, not loosened. Gate 0 measures the pass time on CPU and on card 0 and sets the budget.
2. **The readout is not CTC.** CER by generation depends on beam, repeat constraint, length cap, and can loop. A **teacher-forced token loss on the reference** (one forward pass, deterministic, no loops, per-token margins)
   is added as a second readout; CER by generation stays the primary and is what the keep rule uses. Generation settings are pinned in the preregistration (the trainer's eval uses beam 4 and `no_repeat_ngram_size` 3).
3. **The input is distorted by design.** A line is resized to 384 x 384, so the horizontal axis is compressed by a factor that depends on the aspect ratio. Any "where in the line" claim (activation atlas)
   must go through that resizing; the kraken atlas assumes 120 px height and an unscaled width.
4. **No seed null exists.** The kraken claims were corrected by five seeds. For TrOCR the null is built from (a) the two same-data models with different parents, and (b) 5 seeded repetitions of the 3-epoch recipe
   from the same parent (about 0.44 kWh, 1 to 1.5 GPU hours each at the card, through the trainer). Option (b) is a **trainer run and needs the user's OK**; stage 2 is split so that (a) can run without it.
5. **Tied or untied tensors and token rows.** Embedding and output projection are separate; the 50,265 token rows do not correspond to characters, so the "rare rows move most" check of the kraken output layer has no
   direct equivalent: it is redefined per token frequency in the training text (tokenised with the shared tokenizer) and tested against the null before being claimed.
6. **The decoder carries a prior from RoBERTa pre-training and from 292 k lines of German.** An edit that "helps" may only be moving the language prior toward the practice text. The control is the same edit tested
   on lines from a different corpus and on shuffled-word lines (the readout must not improve when the text is scrambled).

## Mapping: what runs where

| kraken / Qwen experiment | TrOCR counterpart | change |
|---|---|---|
| Lineage and zoo survey (R5, docs/ZOO_SURVEY.md) | per-tensor distance and per-component change over the family of docs/MODELS_TROCR.md, **encoder vs decoder, per layer, embedding vs output, norms and biases** | no alignment step; includes third-party fine-tunes of the same base (Riksarkivet, LaMOP, medieval-data, kazars24, ...) |
| Dead filters, identical parameters | identical parameters between a child and its parent (frozen parts), dead heads or FFN units by activation | check whether the trainer froze anything (`training_args.bin`) |
| Seed null (R6) | stage 2: same-data different-parent pair, then 5 seeds | needs the trainer for 5 seeds |
| Planted defects k1-k11 and diffuse (R7) | analogues: zero a token row, scale a layer norm, scale cross-attention output, noise on a layer, zero a head, halve the encoder FFN, bias shift in the output | the positive control comes before any real session |
| Two sessions on training lines, then on non-training practice sets (R2, R3, R7) | sessions on `from-kurrent-v2` with practice = BLB train side, held-out = `blb-eval-hand`; second subject `trocr-kurrent` (19th c.) | three programmers as before; budget 10 passes; keep rule, donor rule, page-clustered intervals from the start |
| Sham, global interpolation, margins (R8) | the same; margins are the teacher-forced per-token margins (the CTC blank is not there) | |
| C2 average, C3 alpha sweep | average of `from-kurrent-v2`, `v2`, `full-v1`; alpha sweep parent to child, per component (encoder only, decoder only, cross-attention only) | the parts can be separated cleanly |
| Block exchange (R4, R9, R12, R13) | exchange of the encoder or of single layers with the parent, sibling or `microsoft/trocr-base-handwritten`; practice, confirmation and held-out sets disjoint **by document**, minimum effects and the page-clustered interval set in advance | applies the lessons of R12/R13 from the start |
| C4 retrain | 1 epoch more on the same data through the trainer, 3 seeds | needs the trainer and the user's OK |
| Adapter track (A0-A4, phase 5) | `slawa188/trocr-kurrent-galicia-lora` is the only TrOCR adapter seen; optional | only if it adapts a model we can read |
| Activation atlas (epic #13) | the same questions for the encoder (patch tokens and attention maps) and for the decoder (cross-attention to image regions) | after the atlas of the kraken model passes its first gate |

## Stages, gates and stops

- **Stage 0, preparation (CPU, asteraix; about one session).** Fetch the models of docs/MODELS_TROCR.md into `~/atr-cache/trocr/` with `scripts/trocr_fetch.py` (read-only on the hub, revision and sha256 recorded in
  `docs/trocr/DIGESTS.md`, no hub write). Build `wsp/trocr_subject.py` (`TrocrSubject`: tensors by canonical name, float32, save in the hub format so that the serving engine loads it; a pluggable
  `forward` for generation and for the teacher-forced loss), the tests on a tiny random `VisionEncoderDecoderModel` (no download), a C0 for each subject on `blb-eval-hand` and on a 300-line practice set,
  the pass-time measurement, and the **tokenizer identity check** across the family. *Gate 0:* C0 on the held-out set reproduces the recorded behaviour
  (CER in the plausible range of the card and byte-identical on repetition) and the time per pass allows a session of 10 passes in under a day; otherwise the practice set is reduced or the track stops.
- **Stage 1, readings (no pass beyond C0).** Distances, component profile, lineage table over the family, the same two surveys as R5. *Gate 1:* the lineage must be recoverable from weights for the small fine-tunes
  (as in kraken); if not, the readings are reported as a negative result and the sessions go on without a lineage argument.
- **Stage 2, nulls.** (a) same-data, different-parent pair; (b) five seeds of the recipe (trainer, with the user's OK); (c) the five documented traces of R6 recomputed. *Gate 2:* only traces that survive the null are used as
  hypotheses in sessions.
- **Stage 3, positive control.** The planted-defect set (analogues above) with the programmer, the blind programmer, a hand-written rule list and a bias/scale search, with a donor and without. *Gate 3:* at least one planted
  defect is repaired by the keep rule; otherwise the sessions of stage 4 are not run, because a null there would mean nothing.
- **Stage 4, sessions.** Practice not trained on, held-out by `blb-eval-hand` (and `bern-eval` read out-of-domain as a control), donor rule and page-clustered intervals from the first pass, three programmers (at least two
  model families), one replay, shams of the same norm, global interpolation, margins; exchange grid over encoder, decoder and layers with document-disjoint confirmation sets.
- **Stage 5, comparator.** C4 (trainer) and the average of siblings, the same way as R11. Needs the OK.
- **Stage 6, write-up.** `docs/TROCR_REPORT.md`; a section for the article if the results change a claim (for example whether the generic front end and individual recurrent stack of the kraken results also appear as a generic encoder and individual decoder), or a second short paper if they do not fit.

Stop gates: after Gate 0 (cost), after Gate 1 (readings), after Gate 3 (positive control). A negative result at any gate is reported as the result.

## Rules carried over (not to be relaxed)

- Asteraix: CPU unless stated; card 1 is the trainer's; card 0 only with at least 12 GB free (a TrOCR pass needs about 2 to 4 GB, but the rule stays); research share read-only; no registry, HF or trainer writes without the user's OK for that run; `TMPDIR=~/atr-cache/tmp`; kraken stays pinned at 7.0.2 in its own venv (TrOCR gets its own venv with `transformers` pinned and recorded; no change to the kraken venv).
- Hub: read-only. The private repositories are ours but are read with the user's credentials only; nothing from them is committed (weights never; digests yes).
- Held-out sets are read once per frozen model; a practice set is never the held-out set; the overlap audit (object level, `wsp.audit`) is run for every subject against the 20 datasets of its card **before** the preregistration.
- Preregistration states the generation settings, the practice and held-out set hashes, the donor list with `seen_by`, the minimum effect, the interval type and the controls; the harness refuses a keep otherwise.
- No children's first names or personal data in anything committed (the repository is private, but the same rule holds for text that may move to the article).
- Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`; session branches are not pushed to main or merged without the user's say-so.

## Deliverables

1. `docs/MODELS_TROCR.md` (done, from the hub), `docs/trocr/DIGESTS.md`, `scripts/trocr_fetch.py`.
2. `wsp/trocr_subject.py` and tests; `data/practice/trocr-blb-train-300.*` and the audit result.
3. `docs/TROCR_READINGS.md` (stage 1), `docs/TROCR_NULLS.md` (stage 2), `docs/TROCR_CONTROLS.md` (stage 3), `docs/TROCR_REPORT.md` (stages 4 to 6) and run folders under `runs/`.
4. A row for each stage in docs/RESULTS.md and docs/PROJECT_STATE.md.

## Risks and costs

- Disk: about 14 GB for the stage-1 models plus run folders. Not on h1 (5.5 GB free); on asteraix under `~/atr-cache/trocr/`.
- Time: stage 0 about one session; stages 1 and 3 each one to two sessions; stage 2(b) and stage 5 about 15 GPU hours in total on the trainer's card (the 3-epoch recipe took 0.44 kWh); stage 4 depends on Gate 0.
- The practice-to-held-out gap seen in every earlier track (practice gains of up to ten points that vanish on held-out) is the expected outcome; the track is worth doing because the **architecture is different**, so that "it also fails here" or "it works here" is informative either way.
- The `no_repeat_ngram_size` 3 and the beam of the trainer's eval are part of how the recorded CERs were produced: our C0 may differ from the card by a fraction of a point; this is reported, not tuned away.
- Comparability across architectures needs one metric: NFD CER by `wsp.metrics` on the same lines; the three tracks' held-out sets overlap only in `blb-eval-hand`.

## Open decisions for Tobias

1. Primary subject: `from-kurrent-v2` (recommended), or `trocr-kurrent`, or both in parallel.
2. May the stage-2 seeds and the stage-5 retrain go through the trainer (about 15 GPU hours, card as the trainer allocates), and when?
3. May stage 0 download the two private models to asteraix (read, with the user's hub credentials)?
4. Is a second architecture-family comparison wanted at the end (large models, the Swedish and CATMuS fine-tunes), or only the Bern chain?

### Answers (Tobias, 2026-11-11)

1. Both in parallel: `from-kurrent-v2` and `trocr-kurrent` are subjects (C0 on BLB: 19.74 % and 26.41 %; `XVI-XVII` stays the parent comparison).
2. Yes: the stage-2 seeds and the stage-5 retrain go through the trainer. Timing and card allocation still to be agreed per run.
3. Yes (stage 0, earlier).
4. Yes: a second architecture family with large models (the Swedish and CATMuS fine-tunes) is wanted at the end, after the Bern chain.

## Status (15.11.2026)

**Gates 0, 1 and 2 passed** (stage 0: `docs/trocr/STAGE0.md`; stage 1: `docs/TROCR_READINGS.md`, R15; stage 2: `docs/TROCR_NULLS.md`, R16; all merged). The seed null ran direct on card 0 with the trainer's own script, not through the trainer's job mechanism (nothing registered or published). Retraining noise on `blb-eval-hand` is about 0.5 CER points over five seeds, magnitude traces are reproducible properties of the recipe, and move directions are not (same-recipe cosine 0.36 in the encoder).

**Next: stage 3 (planted defects), not started** (not yet asked for). The defect set of the mapping table has to be redesigned for this architecture before any run:
- **The tied embedding.** Input embedding and output projection are one tensor, so "zero a token row" and "bias shift in the output" change both the input and the readout of a token at once; a planted defect there is not comparable with a kraken output-layer defect. The tied embedding is also the part that moves most and varies most between seeds (0.49–0.53 pooled, two groups of direction), so its defects need a floor from the seed null.
- **No output bias.** The decoder's output projection has no bias (`dec.out.bias` does not exist), so the kraken-style "blank bias" and "bias shift in the output" analogues have no tensor; use a scale on the output layer norm or per-row scales of the tied embedding instead, stated in the preregistration.
- **Third-party decoders** (`swe`, `stage1`) differ in config (no embedding norm, sinusoidal positions, untied output with 50 M more parameters) and cannot serve as donors for Bern decoder blocks.
- Pin the generation settings (beam 4, length penalty 1.0, no-repeat-ngram 3) in every preregistration, and read the minimum effect against about 0.5 CER points of retraining noise.

## Status (19.11.2026)

**Gates 0 to 3 passed.** Stage 3 (`docs/TROCR_STAGE3_PREREG.md`, R17) preregistered 14 planted models of `from-kurrent-v2` redesigned for the tied embedding (no output-bias analogues; a bias defect lives in the embedding layer norm). Held-out classes: the programmer with the donor repairs 7 of the core eight, without the donor 1, the blind programmer (no passes) 7, the Fable 5.2 programmer 7 and one partly; the rule list repairs 4 and the scale search none; no harmful keep. Gate 3 is met. **What it means for stage 4:** (1) with the donor a repair is mostly a lookup, so a claimed gain on a healthy model has to beat the global interpolation toward the donor, not zero (the kraken session 2 gain reduced to that); (2) the donor-free setting is the stronger evidence and its no-donor rule must be enforced by the sandbox, not by the brief; (3) the diffuse defect p10 is repaired by no arm, so diffuse structure is where a programmer could add something; (4) the harness crash of p01 (`revert` after `keep`) is to be made a clear refusal before stage 4. **Next:** stage 4 as drafted in `docs/TROCR_STAGE4_PLAN.md`, not started, waiting for the decisions listed there.

## Status (24.11.2026)

**Gates 0 to 3 passed, Gate 4 not met on either subject.** Stage 4 (`docs/TROCR_STAGE4_PREREG.md`, amendments 1-6; R18) ran the exchange grid on practice, arm I (global interpolation toward the donor), five programmer sessions per subject (donor, Fable with donor, donor absent by Landlock in two models, blind), a replay, shams and margins; the frozen models were read once on the discovery half of the held-out set, the confirmation half only afterwards and only for B (amendment 6, PR #59: `cross.o` edit −2.06, arm I −7.36, edit still below arm I; A's half unread). Arm I beats every cell and every programmer result (A −4.09, B −3.36 points). On A every kept edit is a pull toward the donor; on B one donor-free edit (cross-attention output ×1.15) gives −0.70. **What it means:** on a healthy model with a related donor a programmer does not add anything to a one-parameter interpolation in these runs; the one candidate for a real edit is small. The class "below arm I" is not defined in section 7 of the preregistration. **Next (decisions for Tobias):** stage 5, the retrain or sibling-average comparator (about 15 GPU hours, trainer's OK); then the write-up (`docs/TROCR_REPORT.md`); the second architecture family waits for the Bern chain.

## Status (26.11.2026, stage 5)

**Stage 5 done (R19, `docs/TROCR_STAGE5_PREREG.md`, amendments 1-3).** Continued training on the practice lines (C4-small) beats arm I on both subjects (A −5.45, B −5.53 against −4.09, −3.36), training on the BLB train side (C4-big) by a wide margin (−9.38, −11.28); the six-sibling average on A reaches about 60 % of arm I (−2.40); B's ceiling comparators beat arm I (−9.4, −9.2); 30 shams null. Subject A's confirmation half, read once on 28.11.2026, confirms arm I (−3.57 [−4.40, −2.72]) and C4-big (−10.00 [−11.36, −8.51]); B's half (second use, 29.11.2026) gives C4-big −15.87 [−18.75, −12.89], vs arm I −8.51. **What it means (corrected 30.11.2026):** no programmer edit beat arm I, and retraining matched or beat arm I at every setting run (at 5e-5 on A it only matches); programmer results and retrains were each compared with arm I, not with each other. **Next (decisions for Tobias):** stage 6, the write-up; the parents' corpora question.

## Status (30.11.2026, stage 6)

**Stage 6 done and merged.** `docs/TROCR_REPORT.md` (question, subjects, results by stage, what they support, limits, ledger of deviations and approvals, reproduction), `docs/TROCR_STAGE6_PLAN.md`, and the second-instance check `docs/trocr/stage6_report_factcheck.md` (10 mismatches and 6 over-claims found, all corrected in the report, in R18 and R19, and in Section 7.12 of the manuscript). Nothing was run in stage 6. **Open:** the question to the authors of the Kurrent parents about their training corpora (draft not sent; STAGE0 §8 item 4); the name of the class "below arm I" (defined for stage 5 in its preregistration; undefined for stage 4); the recoveries above 100 % in stage 3 (p07, p05): read as small excursions inside the noise floor with an untested likely source, `docs/TROCR_REPORT.md` section 3; ~~the 21 stage-5 finals on asteraix~~ cleaned up on 1.12.2026 14:46 CET with Tobias's approval: 20 folders deleted (12 C4-small, 4 other C4-big finals, 4 harness-check folders), the two C4-big finals used on the confirmation halves (`c4big-A-lr1e-5-s3`, `c4big-B-lr1e-5-s2`, 2.5 G) kept in `~/atr-cache/trocr/stage5/`; the six seed-null checkpoints (`~/atr-cache/trocr/seed-null/`, 7.6 G) and the C4-big crops (7.9 G) were kept, so a sibling average can be rebuilt but a deleted C4 model has to be retrained; the second architecture family, after the Bern chain.
