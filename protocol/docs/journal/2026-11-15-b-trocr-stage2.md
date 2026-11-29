# 2026-11-15 · TrOCR stage 2: the seed null

**Type:** null retrains (no programmer) · **Models:** six reruns of the recorded recipe of
`from-kurrent-v2` (parent `trocr-kurrent-XVI-XVII`, 3 epochs): seeds 1–5 and a repeat of seed 42 ·
**Held-out touched:** once per rerun (`blb-eval-hand`) · **Source:** `docs/TROCR_NULLS.md`,
pre-registration `docs/TROCR_NULLS_PREREG.md` · **Result:** [R16](../results.md#r16)

## Plan

[Stage 1](2026-11-11-e-trocr-stage1.md) read lineage and movement traces from the weights. Before any
of those readings is used to judge an edit, it has to survive retraining: which traces does the same
recipe reproduce, and how large is the held-out noise of a retrain? Preregistered before the first run
(one dated amendment for a mis-based stop limit).

## Found

- **Quality reproduces:** held-out CER 20.04 % mean over seeds 1–5 (sd 0.14, range 19.93–20.26;
  recorded model 19.74 %, seed-42 repeat 20.27 %).
- **Magnitudes reproduce almost exactly:** encoder move 0.039, encoder/decoder ratio 0.14, share of the
  tied embedding in the squared move 0.85.
- **Directions do not:** two runs of the same data, recipe and parent share a move cosine of 0.36
  (encoder) and 0.19 (decoder). Their weights lie 0.108 apart, farther than the parent (0.088).

## Changes

- **Gate 2 passes for magnitude traces,** which can serve as hypotheses about a recipe. Direction
  readings cannot separate lineages finer than "same recipe or not".
- **Minimum effect for later stages:** held-out differences below about 0.5 points are retraining
  noise.
