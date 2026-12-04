# Results

Each result names its run, the practice and held-out set hashes and the model
digests. Practice-set numbers are labelled as such; only held-out numbers are
results in the paper sense.

## R1 — Lossless rewrite `Cr255 → Cr1` { #r1 }

A kraken+ output head convolves over a one-row feature map with a 255-row
kernel, so 254 of the rows only ever multiply zero padding. Keeping row 127
and rebuilding the model from the rewritten architecture string:

| | Cr255 | Cr1 |
|---|---:|---:|
| parameters | 15,207,871 | 4,153,791 |
| text identical on 300 practice lines | — | 300 / 300 |
| max \|Δ softmax\| | — | 1.1 × 10⁻⁶ |

<figure markdown="span">
  ![Kernel-row L2 of the Cr255 conv: row 127 receives gradient, the other 254 stay at their initialisation norm.](figures/padding-cr255.svg#only-light)
  ![Kernel-row L2 of the Cr255 conv: row 127 receives gradient, the other 254 stay at their initialisation norm.](figures/padding-cr255-dark.svg#only-dark)
  <figcaption>Kernel-row L2 of the Cr255 conv: row 127 receives gradient, the other 254 stay at their initialisation norm.</figcaption>
</figure>

The padding rows sit at their initialisation norm (12.045 ± 0.027 against
12.38 for the live row), as expected for weights that never receive a
gradient. Source model: a collapsed from-scratch run (CER 0.99 on both sides,
by construction). Value: the same function at a quarter of the size.

## R2 — Output-layer levers do not move `german-xix-blb-v1` { #r2 }

Session `20261106-german-xix-blb-v1-b10-1`, budget 10, practice
`blb-train-300` (sha256 `4a803b49…`), held-out `blb-eval` (5,628 lines,
sha256 `0729b93b…`, audit clean). Subject tensor digest `f35e075a…`, frozen
`78d6b7d5…`.

| | practice CER | held-out CER | collapsed (held-out) |
|---|---:|---:|---:|
| before (C0) | 0.06458 | 0.12335 | 428 |
| after | 0.06435 | 0.12325 | 403 |
| Δ, 95 % interval | −0.023 pt [−0.34, +0.30] | **−0.010 pt [−0.048, +0.026]** | |
| parent (C1) | 0.3039 | 0.3196 | 455 |

**Not a gain.** Run under the keep rule before [A1](amendments.md#a1).

## R3 — Label-noise damage is not removable by transplant { #r3 }

Session `20261106-bern-combined-v1-b10-1`, budget 10, practice `bern-train-300`
(sha256 `474414e3…`, training side), held-out `bern-eval` (545 lines, sha256
`f7b024e0…`). One edit kept: the output layer from the parent.

| | practice CER | held-out all | Hertwig | Schlussredaktion |
|---|---:|---:|---:|---:|
| before (C0) | 0.1456 | 0.1933 | 0.2669 | 0.1348 |
| after | 0.1414 | 0.1948 | 0.2639 | 0.1399 |
| Δ, 95 % interval (points) | −0.42 [−0.85, −0.04] | **+0.15 [−0.10, +0.42]** | −0.30 [−0.72, +0.13] | +0.51 [+0.21, +0.82] |

**Not a gain:** the practice gain came from the donor's own training lines.
[Journal](journal/2026-11-06-e-phase3.md).

**Session 2 by five programmers (11–24 Nov).** Run again, blind to the earlier runs, by Fable 5.1,
Fable 5.2, Gemini 4 Argon and GPT-6.2 Astra. All four moved the whole network toward the parent
`hertwig-v2` and gained about the same on held-out (page-clustered intervals, points):

| programmer | held-out Δ | Hertwig | Schlussredaktion |
|---|---|---:|---:|
| Opus 5.5 (above) | +0.15 [−0.29, +0.60] | −0.30 | +0.51 |
| Fable 5.1 | −0.57 [−1.15, −0.05] | −1.32 | +0.02 |
| Fable 5.2 | −0.65 [−1.64, +0.24] | −2.35 | +0.69 |
| Gemini 4 Argon | −0.65 [−1.38, +0.00] | −1.76 | +0.23 |
| GPT-6.2 Astra | −0.57 [−1.46, +0.24] | −2.13 | +0.67 |

Only one interval of five lies below 0. Three more Fable 5.2 runs land in the same place (−0.47 to
−0.67, 0 of 4 pass A4), and the parent step alone at fixed sizes α 0.10–0.30 gives −0.49 to −0.70, lowest
at 0.20, while practice is flat. **A shared direction, not a single gain:** step size explains the
spread, practice cannot choose it, and the size of the gain matches the C4 retrain (R11).
Journal: [Fable 5.1](journal/2026-11-11-b-kraken-s2-fable.md),
[Fable 5.2](journal/2026-11-15-a-kraken-s2-fable52.md),
[Gemini and GPT](journal/2026-11-20-a-xvendor-e1-e2.md),
[repeats](journal/2026-11-24-a-kraken-s2-repeats.md),
[fixed-size sweep](journal/2026-11-24-b-kraken-s2-parent-sweep.md).

*Note to R2 (7 Nov):* re-aggregated on `blb-eval-hand`, the handwriting
held-out set chosen by data properties: 9.553 % → 9.553 %, Δ −0.001 points
[−0.055, +0.053].

## R4 — A block exchange for `latin_incunabula` { #r4 }

Two group norms from its base, output layer half-way. Held-out, 4,374 lines of
its own collection: 5.01 % → 4.99 % (−0.03 [−0.07, +0.02]); serving path, 58
pages, median page 4.16 % → 4.05 % (−0.19 [−0.27, −0.10]). Abbreviation signs
get worse: MUFI characters 532 → 731 errors (+0.11 points, interval excluding
0). [Journal](journal/2026-11-07-b-model-family.md).

*Erratum, 30.11.2026:* the held-out list held 42 of its 58 pages twice (4,374
rows, 2,614 lines). On every line once: 4.74 % → 4.72 % (−0.02 [−0.07,
+0.04]). See [E1](amendments.md#e1).

## R5 — Weight survey of the kraken zoo { #r5 }

30 public models read, no forward pass. Weights agree with the documented
lineage in 11 of 13 pairs; a shared name predicts relatedness in 1 of 17
pairs, a near-identical codec in 23 of 23. Blank-bias rise relative to the
other biases in 11 of 11 parent → child pairs. [Journal](journal/2026-11-07-c-zoo-survey.md).

*Correction, 30 Nov 2026.* The paragraph above is the first run of 7 November,
which had 30 of the 37 public models; the survey was completed on 13 November
([journal](journal/2026-11-13-a-zoo-complete.md)). With all 37: weights agree
with the documented lineage in 14 of 16 pairs (was 11 of 13); a near-identical
codec predicts relatedness in 26 of 26 pairs (was 23 of 23), a shared name in
1 of 17 as before; the blank-bias rise relative to the other biases holds in
14 of 14 pairs (was 11 of 11), with the limit of the erratum below.

*Erratum, 30 Nov 2026.* "Relative to the other biases" was computed over all
rows of each model; where the child's alphabet grew, the two means are over
different characters. On the rows both models share the rise is checked for 7
of the 14 pairs of the completed survey so far (7 of 7 rise; one in-house pair
moves from +0.16 to +0.57), the other 7 need the weight files. Two of the
seven public pairs are Arabic-script models for which the rare-character proxy
is inverted. See [E2](amendments.md#e2).

## R6 — Seed-variance null { #r6 }

Five seeds of one recipe. Seed noise is about a third of the output rows'
movement in a fine-tune and about 90 % of the pooled stacks'. Survives: the
relative blank-bias rise (+0.53 to +0.55 vs −0.02 to +0.01 between seeds),
rare rows growing and losing bias. Held-out spread between seeds sd 0.18
points; differences under about one point between two runs are not
distinguishable from seed. [Journal](journal/2026-11-07-d-seed-null.md).

*Erratum, 30 Nov 2026.* The journal's count "rare rows grow and lose bias in 3
and 2 of 10 seed pairs (chance)" read an unordered pair in one arbitrary
order; in the other order it is 7 and 8 of 10. The counts do not separate
seeds from fine-tuning. The sizes do (median norm ratio of the rare rows
0.99–1.00 between seeds against 1.23 from the parent; median bias change
−0.02 to +0.03 against −0.73 to −0.77), so "survives" stands on the sizes.
See [E2](amendments.md#e2).

## R7 — Planted defects and unseen practice { #r7 }

All six planted corruptions that cost ≥ 1 point were repaired to within 0.22
points by the programmer, the blind programmer and a rule list alike; diffuse
damage only by the programmer with passes (83 %). Unseen practice: Kurrent
model 0 of 6 attempts kept; `combined-v1` −0.19 to −0.39 points held-out, none
with a page-clustered interval excluding 0. [Journal](journal/2026-11-07-e-controls.md).

**Rerun with other programmers.** Fable 5.1 (11 Nov) repaired the localised defects again, 13 of 22
cells against Sonnet's 15, but not the diffuse damage (24 % against 83 %)
([journal](journal/2026-11-11-c-planted-fable.md)). GPT-6.2 Astra matches Sonnet and Fable, Gemini 4
Argon trails and loses four of 30 cells to empty or crashing programs; with the parent as donor all four
programmers repair the same defects (E3, 26 Nov, [journal](journal/2026-11-26-a-xvendor-e3.md)).

## R8 — Sham, global interpolation, margins { #r8 }

20 norm-matched shams: held-out mean −0.013 (sd 0.062); 0 of 20 reach the real
edit's −0.39, which equals plain quarter-step interpolation. Whole-network
interpolation costs +3.81 points [+2.57, +4.98] more than the sum of single
blocks. Blank-bias edits recover one deletion in 40 / 9 / 5 at −0.1 / −0.5 /
−1.0 and pay with nearly as many insertions. [Journal](journal/2026-11-07-e-controls.md).

## R9 — Neither `latin_incunabula` candidate qualifies { #r9 }

Preregistered rule. Both read held-out Fraktur better (v1 −2.04 / −0.44, v2
−1.08 / −0.19 points) and both lose abbreviations; v2 also +0.04 on its own
collection. Neither enabled. [Journal](journal/2026-11-07-g-candidate-decision.md).

*Erratum, 30.11.2026:* on the 2,614 unique lines v2's change on its own
collection is +0.04 [−0.01, +0.08], no longer excluding 0, and its MUFI
change is +0.009 [−0.002, +0.020]: by the rule v2 qualifies, at the margin. Through
the serving path (4 Dec 2026, 58 pages) v2 is not worse and not measurably
better: median page delta 0.00 [−0.04, +0.03], character-weighted −0.03
[−0.07, +0.01]. It is registered and disabled; enabling it is undecided. See [E1](amendments.md#e1).

## R10 — Adapter session A4 { #r10 }

`qwen3.5-4b-german-kurrent-xvi-xix-page-v2`, budget 10, one edit kept
(layer-27 `q_proj` × 0.8). 134 held-out pages: CER 0.685 → 0.569, Δ −0.115
[−0.271, −0.001] by pages; sham +0.032; clipped CER unchanged (0.354 → 0.351).
**A gain in stopping, not in reading,** on a quantity shown to be chaotic.
[Journal](journal/2026-11-07-h-adapter-track.md).

## R11 — C4: retraining `combined-v1` on the corrected data { #r11 }

5 epochs, lr 1e-5, three seeds: held-out 19.33 % → 18.77–18.79 %, Δ −0.54 to
−0.56 points (page-clustered about [−1.1, −0.1]); at lr 5e-5, −0.98 to −1.02.
At least as good as the best weight edit (−0.39). Gain on the Hertwig lines.
Not shown: that the correction rather than more training causes it.
[Journal](journal/2026-11-08-b-c4-retrain.md).

<a id="phase5"></a>

## R10b — Phase 5 adapter session: no held-out gain { #r10b }

`20261107-kurrent-page-v2-b10-1`: practice CER 0.4515 → 0.3470; 733 held-out
pages 0.4012 → 0.4036, Δ +0.24 points [−3.5, +3.9]. The edit swaps which pages
loop. [Journal](journal/2026-11-08-c-adapter-heldout.md).

**Replicated with a Fable 5.1 programmer** (`20261110-kurrent-page-v2-f1-b10-1`): working
blind to the Opus session, it kept the same single edit, and the frozen adapter is
byte-identical. The held-out readings repeat byte for byte: +0.24 points [−3.5, +3.8] by
pages, [−5.0, +6.7] by documents. One of three seeded random directions passes the keep rule
on practice. [Journal](journal/2026-11-11-a-phase5-fable.md).

**And with Gemini 4 Argon and GPT-6.2 Astra** (E1, 20 Nov): both kept the same top reading direction,
removed from layer 31's writers, and froze on byte-identical adapters. Practice −7.8 points; held-out
+1.13 [−3.0, +5.2], a null. Two of three random directions of the same size would also have been kept.
[Journal](journal/2026-11-20-a-xvendor-e1-e2.md).

## R12 — `latin_incunabula` v3 qualifies { #r12 }

Abbreviation rows spared. Held-out: NewsEye −1.66 [−2.02, −1.30] (pages),
GT-Fraktur −0.21, own collection −0.02; MUFI share +0.014 (v1 +0.110). Serving
path: median page −0.09 [−0.16, −0.03]. Registered and disabled.
[Journal](journal/2026-11-08-d-incunabula-v3.md).

*Erratum, 30.11.2026:* on the 2,614 unique lines of its own collection v3 is
−0.01 [−0.06, +0.03]. The abbreviation shares are being recomputed on the
unique lines. See [E1](amendments.md#e1).

## R13 — Exchange on out-of-domain material and across lineages { #r13 }

First-convolution exchange stabilises the Kurrent model on held-out
out-of-domain documents (−0.35 to −1.07 points, no own-material cost), below the
preregistered minimum; Bern null; unrelated models cannot exchange units
(correlation 0.2–0.4, every transplant breaks the model).
[Journal](journal/2026-11-08-e-exchange-ood.md).

## R14 — C4 control: the gain of R11 depends on the correction { #r14 }

The R11 recipe on the uncorrected Hertwig pairs (40 of 44 images belong to another page): held-out
−0.07 at lr 1e-5 and −0.03 at 5e-5, against −0.55 and −0.99 with the corrected pairs. Every
uncorrected seed is above every corrected one. The correction, not the extra training, gives R11's
gain. [Journal](journal/2026-11-14-a-c4-uncorrected.md).

## R15 — TrOCR stage 1: lineage from the weights { #r15 }

Thirteen TrOCR models (seven of the Bern family, six third-party). Lineage is recoverable for the
small fine-tunes, and the unused ViT pooler is an exact lineage marker. The decoder moves 3–5 times
more than the encoder; consecutive fine-tunes move orthogonally. Gate 1 passes.
[Journal](journal/2026-11-11-e-trocr-stage1.md).

*Correction, 30 Nov 2026.* "3–5 times" does not follow from the table it summarises: the decoder
moves 4.7 to 7.6 times more than the encoder, and 2.5 to 3.0 times when the embedding table is
left out.

## R16 — TrOCR stage 2: the seed null { #r16 }

Six reruns of the recorded recipe of `from-kurrent-v2`: held-out 20.04 % mean over five seeds (sd 0.14;
recorded 19.74 %). Magnitude traces reproduce almost exactly; move directions do not (same-recipe
cosine 0.36 encoder, 0.19 decoder). Held-out differences under about 0.5 points are retraining noise.
[Journal](journal/2026-11-15-b-trocr-stage2.md).

## R17 — TrOCR stage 3: planted defects { #r17 }

Fourteen planted models of `from-kurrent-v2`; all 12 scored defects count on held-out (1.54 to 13.42
points). Core eight: Sonnet 5.5 with the parent as donor repairs 7, without donor 1, blind with no pass 7,
Fable 5.2 7 and one partly; rule list 4, scale search 0; no harmful keep. Gate 3 met. With the donor
most repairs are a lookup of the parent tensor. [Journal](journal/2026-11-19-a-trocr-stage3.md).

## R18 — TrOCR stage 4: edits on healthy models do not beat interpolation { #r18 }

Two subjects, each with one donor; held-out split by object, discovery half read per model. One global
interpolation toward the donor (arm I) gives A −4.09 [−5.13, −3.10] and B −3.36 [−4.51, −2.23] and
beats every exchange cell and every programmer (best A −3.73, a pull toward the donor; B −0.70, a
donor-free gain scaling of cross-attention output found by three sessions). Confirmation half, B only:
edit −2.06 [−2.86, −1.31], arm I −7.36 [−9.19, −5.47]. **Gate 4 not met.**
[Journal](journal/2026-11-24-c-trocr-stage4.md).

## R19 — TrOCR stage 5: retraining beats interpolation { #r19 }

Continued training on the 1,194 practice lines: A −5.45 [−6.22, −4.66], B −5.53
[−6.77, −4.35]; one epoch on the whole BLB train side: A −9.38, B −11.28; all beat arm I and every
programmer. An average with six same-recipe siblings reaches about 60 % of arm I (A −2.40). On these
models weight-space programming is beaten by retraining on the practice material at every setting run.
These numbers are from the discovery half.

**Confirmation half**, 12 objects, 1,125 lines, one read per model:

| subject | arm I | C4-big (picked by the rule) | C4-big vs arm I |
|---|---|---|---|
| A (28 Nov) | −3.57 [−4.40, −2.72] | −10.00 [−11.36, −8.51] | −6.43 [−7.76, −5.03] |
| B (29 Nov) | −7.36 [−9.19, −5.47] (stage 4) | −15.87 [−18.75, −12.89] | −8.51 [−9.93, −6.97] |

Arm I and the class "beats" replicate on both subjects. B's half is used a second time: it had already
seen the stage-4 edit and arm I. No further read of either half is planned.
[Journal](journal/2026-11-26-b-trocr-stage5.md).

## Controls

- **C2 average, C5 sham, global interpolation:** R7, R8.
- **C4 retrain** on corrected data: R11; on the uncorrected pairs: R14.

- **C3 per-block α-sweep, `german-xix-v1 → german-xix-blb-v1`** (practice
  only): see the [journal entry](journal/2026-11-06-d-alpha-sweep.md).
