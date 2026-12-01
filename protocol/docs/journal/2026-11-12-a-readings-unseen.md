# 2026-11-12 · The readings of 7 November on lines the models were not trained on

**Type:** reading repeated on unseen practice lines, no session budget, no held-out line ·
**Models:** `german-xix-blb-v1`, `bern-combined-v1` · **Source:** `docs/viz/README.md` (section of
12 Nov), `docs/READINGS.md` (section of 12 Nov)

This entry corrects two earlier ones: [Where `german-xix-blb-v1` finds and loses
characters](2026-11-07-f-layer-probes.md), whose one-line summary is "Each LSTM has a job: find,
distinguish, space", and the [C3 per-block α-sweep](2026-11-06-d-alpha-sweep.md), whose summary ends
"only the last LSTM extrapolates". Both were read on lines the models had been trained on.

## Plan

Repeat the layer probes and the per-block sweep on practice lines the subjects were not trained on:
`blb-val-300` (300 lines of seven evaluation-side objects) and `bern-val` (513 lines of the 17
validation pages of `bern-combined-v1`, of which 212 are training lines of its parent).

## Found

| reading on training lines | on unseen lines | verdict |
|---|---|---|
| letters become identifiable over the three LSTMs (0.36, 0.59, 0.82, 0.94) | 0.39, 0.59, 0.82, 0.93; same shape for the Bern model | holds |
| most deletions are decodable at no layer (72 %) | 66 % for both models | holds, a little weaker |
| first LSTM's share finds the letters (+366 letters deleted without it) | +820 letters deleted | holds, stronger |
| third LSTM's share sets the word gaps (+362 spaces deleted) | +264 spaces, but also +147 letters deleted | holds, less exclusively |
| second LSTM's share tells letters apart (+342 substitutions) | +294 letters deleted, −18 substitutions | **does not hold** |
| at α = 1.5 every block trades one kind of error for another; the last LSTM is a near-null | the last LSTM costs +0.39 points; only the last convolution is not worse (−0.07) | **does not hold** |
| Bern model: only the last LSTM matters, and the output layer set back to the parent helps (−0.42) | on the 301 lines the parent never saw, setting a later block back to the parent costs (last LSTM +2.45 [+1.72, +3.24]); the output layer back to the parent costs +0.48 [+0.15, +0.81] | **corrected**: confounded by the parent's training lines |

- Substitution counts are not a measure of telling letters apart: on unseen material a block whose
  share is removed turns misreadings into dropped letters, so substitutions can fall while CER rises.
- The block roles are not a property of the architecture: in the Bern pair the last LSTM's share is
  about letters, not spacing.

## Changes

- "Each LSTM has a job: find, distinguish, space" is withdrawn in that form. What stands: the first
  two LSTMs' moves make the letters of the new hands appear, the third does most of the word
  separation, for this one fine-tune.
- "Only the last LSTM extrapolates" is withdrawn: beyond the child (α = 1.5) no block gains on
  unseen lines.
- The four part-block hypotheses written on 7 November rested on the α = 1.5 exchanges. They are
  withdrawn and were not run.
- Readings are taken on lines the subject, and any donor, was not trained on
  ([A3](../amendments.md#a3), proposed).
