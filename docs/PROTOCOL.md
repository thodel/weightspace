# Experimental protocol

Written so that every number in a future paper can be traced to a run folder,
a practice-set hash, a held-out-set hash and a log. Deviations are allowed but
must be written into the run's `summary.json` under `deviations`.

## 1. Units

- **Subject:** one model artefact with a digest (sha256 as saved).
- **Session:** one programmer, one subject, one practice set, one budget, one
  held-out evaluation at the end. Folder `runs/<YYYYMMDD>-<subject>-b<budget>-<n>/`.
- **Pass:** one forward pass over the whole practice set at the session's
  fixed size. A pass is counted once the forward has returned readings, whatever
  happens afterwards (a pass that then fails is logged as `pass_failed`); a pass
  that was refused or crashed before it returned readings is not counted (as of
  07.11.2026).

## 2. Pre-registration (before the first pass of a session)

The session's `preregistration.md` states:

1. subject id and digest; parent/sibling digests if donors are used;
2. practice set: source dataset, split side (**train side only** for sessions up to 07.11.2026; see the proposed amendment below), selection
   rule, size, sha256 of the line list;
3. held-out set: identity (document ids or project names), size, sha256; the
   overlap audit result against the practice set and against every corpus the
   subject was trained on (0 shared documents, or the session is labelled
   *not held-out*);
4. budget (0 / 10 / 25 / 50);
5. the hypotheses the reading produced, each with a **predicted direction and
   magnitude** of CER change and the edit class that would test it;
6. the controls to be run (§4).

> **PROPOSED AMENDMENT (07.11.2026, not yet adopted; docs/CONTROLS_REPORT.md §3) — donor rule and practice-set side.**
> 7. **Donor rule.** A *donor* is any other model whose weights an edit copies, transplants, averages or interpolates toward
>    (parent, sibling, earlier checkpoint). A donor must not have been trained on the lines the keep rule is computed on. The
>    preregistration lists, for each donor, the training and validation pages of its own job and the practice lines it has seen
>    (`seen_by` in the practice list). An edit that uses a donor is judged by the keep rule on the practice lines **unseen by that
>    donor** (`Session.unseen_by(donor)` and `Session.measure(..., rule_mask=...)`); the full-set metrics are still reported. Where the
>    unseen part is too small to judge, the edit is not tried. Motivation: `runs/20261106-bern-combined-v1-b10-1` kept an output-layer
>    transplant from `hertwig-v2` because the practice lines were that donor's own training lines (docs/PHASE3_REPORT.md §3).
> 8. **Practice side.** The practice set should be lines the subject was not trained on (the trainer's validation pages, or eval-side
>    objects disjoint from the held-out set), not its training lines: on training lines a model has already fitted what an edit can
>    still gain, and a donor from the same lineage has fitted them too. A practice set from the training side must be labelled so
>    in the preregistration. `wsp.audit` checks the set against the held-out set at object/page level.

## 3. During the session

- Every hypothesis, edit, pass and decision is logged by the harness; the
  programmer's free text goes into `notes.md` with timestamps.
- **Keep rule (as of 06.11.2026, after phase 1):** an edit is kept only if
  the practice CER falls against the *last kept state* **and** the paired
  per-line bootstrap 95 % interval of that difference (2,000 resamples, seed
  20261106, §5) lies entirely below −`min_effect`; `min_effect` is
  preregistered per session and defaults to 0, i.e. the interval must exclude
  0. The harness enforces it: `Session.keep()` refuses an edit whose interval
  contains 0 (or that has no pass since the edit), undoes it and logs a
  `decision` with `kept: false` and the reason; `revert()` is unchanged. The
  collapsed-line count must still not rise (checked by the programmer and
  reported). Session `runs/20261106-german-xix-blb-v1-b10-1` ran under the
  earlier rule (CER falls and collapsed does not rise, ties revert) and kept
  two edits with intervals containing 0; under this rule it would have kept
  none (docs/PHASE1_REPORT.md §4).
- No held-out data is reachable from the sandbox. The held-out score is
  computed once after `freeze()`; a second held-out evaluation of the same
  session is recorded as such and is not a result.
- **What the harness enforces (as of 14.11.2026, docs/AUDIT_2026-11-14.md group B).**
  Until this date the points below were stated here but not enforced; none was
  triggered in a committed run (`python -m wsp.logcheck runs` re-derives all 372
  logged rule decisions; `docs/controls/logcheck.json`). Merged on 29.11.2026
  with the harness changes of the TrOCR track (stages 3 and 4): the check now
  covers 264 logs and re-derives 756 of 756 rule decisions, the 88 sessions
  under the page-clustered rule by their `ci95_cluster`.
  - *Keep rule.* An interval that is not a number, or one computed on no line,
    is refused. A `rule_mask` that leaves no line (the donor has seen every
    practice line) is refused before the pass is spent. A session with
    `cluster_rule` (TrOCR track) is judged on the page-clustered interval by
    the same function; a pass that logged none is refused. `keep()` or
    `revert()` with no edit waiting for a decision changes nothing and is
    logged as a `refusal` (TrOCR stage 4), also where it raised before.
  - *Baseline.* The first pass is the baseline and must be read on the start
    digest: it is refused while an edit is pending or after the weights were
    changed outside `edit()`.
  - *Edits and passes are all-or-nothing.* An edit that raises part-way is
    undone and logged (`edit_failed`); after a pass that fails, no earlier
    interval can decide a keep.
  - *Freeze.* A frozen run stays frozen across processes (the `freeze` event in
    `log.jsonl`). `python -m wsp.run reopen <run> --reason ...` reopens it; the
    reopen is logged and listed under `deviations` at the next freeze.
  - *Held-out reads.* Every read is appended to `log.jsonl` (`kind: heldout`)
    and to `heldout_reads` in the summary, with time, set hash and size. A
    freeze after a reopen moves earlier held-out results to
    `heldout_before_reopen`; a later read of a set already read is a repeat.
  - *Sandbox.* Where the machine allows a mount namespace, the held-out lists
    of the checkout, the cached held-out readings, the adapter test draw and the
    folders of held-out crops are empty directories inside the sandbox
    (`wsp.run.hidden_paths`; a crop folder the session's own practice list reads
    from stays visible, as for `blb-val-300`, whose crops lie with `blb-eval`);
    `session.json` records under `sandbox` what was enforced, and the absence
    of it is a deviation. A session made with `restrict_files` (TrOCR stage 4,
    `wsp/landlock.py`) is in addition limited to a file allow-list, which
    hides the held-out data on a machine without mount namespaces too; the two
    layers work together (`tests/test_guards.py`). **Not enforced:** the pass budget and the run's own
    record files against a program that bypasses the session API (program and
    session are one process), other checkouts' `data/heldout`, and other runs'
    held-out readings. `python -m wsp.sandbox_check runs` scans every program
    for these; the scan of the 123 programs committed so far finds no held-out
    path, no forward outside `measure()` and no write to a record file
    (`docs/controls/sandbox_scan.json`).

## 4. Controls, per subject

| control | what | why |
|---|---|---|
| C0 no-op | load, save, score | proves the round-trip; the baseline number |
| C1 parent | the parent model on the same sets | is the fine-tune worth its delta |
| C2 average | uniform average of siblings (codec/module aligned) | the merging baseline the post names |
| C3 α-sweep | `parent + α(child − parent)`, α ∈ {0.5, 0.75, 1.25, 1.5} | the cheapest weight-space family |
| C4 retrain | 5 epochs, lrate 1e-5, same data, through the trainer | the cheapest gradient alternative |
| C5 sham | a random edit of the same tensors, same Frobenius norm as the kept edits, 5 seeds | does the *content* of the edit matter |
| C6 blind | the same programmer and prompt at budget 0 | how much the passes bought |

C2–C4 are run once per family, not per session. C5 and C6 are run for every
session whose edit is reported as a gain.

## 5. Metrics and statistics

- Corpus CER and WER (NFD, whitespace flattened, as `ketos test` and the
  trainer count), collapsed lines, length ratio, top-10 confusions; for CTC
  subjects the blank share; for VLM subjects `truncated_cer`, `finish_reason`
  counts and tokens.
- **Collapsed line (as of 07.11.2026):** hypothesis under half or over twice
  the reference length, or a repetition loop by `wsp.metrics.degenerate_repeat`
  (the most frequent character trigram occurs at least six times *and* at
  least twice as often as in the reference, plus two). Until 07.11.2026 any
  trigram occurring six times counted, which flags correct long lines
  (` . `, ` , `, `en `); every collapsed count reported before that date, and
  the collapsed checks of the sessions `20261106-german-xix-blb-v1-b10-1` and
  `20261106-bern-combined-v1-b10-1`, used that legacy test
  (`is_collapsed(..., legacy=True)` reproduces it). Those decisions stand as
  recorded. Counts on the committed baselines, legacy → current:

  | set | model | lines | legacy | current |
  |---|---|---:|---:|---:|
  | blb-eval | german-xix-blb-v1 | 5,628 | 428 | 286 |
  | blb-eval | german-xix-v1 | 5,628 | 455 | 436 |
  | blb-train-300 | german-xix-blb-v1 | 300 | 10 | 9 |
  | blb-train-300 | german-xix-v1 | 300 | 23 | 23 |
  | bern-eval, bern-train-300, bern-hertwig-train-300 | all family-1 models | | unchanged | unchanged |

  `python -m wsp.collapse` classifies the lines the legacy test flagged
  (docs/PHASE4_REPORT.md).
- *(07.11.2026)* Intervals are also reported with the two-stage cluster bootstrap by page (`bootstrap_delta(..., clusters=)`, key `ci95_cluster`); the keep rule keeps the line-level interval so that earlier decisions stay reproducible. A claim needs the page-level interval.
- Every reported difference carries a paired per-line bootstrap 95 %
  interval (2,000 resamples, seed 20261106). A gain whose interval includes 0
  is reported as such.
- All sessions are reported, including reverted and failed ones; the ratio of
  kept to attempted edits is a result.

## 6. Reproducibility artefacts per session

`preregistration.md`, `log.jsonl`, `notes.md`, `diff.json` (sparse diff
against the starting digest; named `diff.safetensors` here until 14.11.2026, the
artefact was always JSON), `summary.json` (digests, hashes, budget used,
practice and held-out metrics, controls, deviations), the exact package
versions (`pip freeze` of the sandbox venv), the sandbox command line, and
the programmer's model id and settings (model, reasoning effort, tools).
Weights themselves are not committed; diffs are.

## 7. Scaling to adapters

Identical, with: pass = one vLLM batch of fixed page count; sampling pinned
(temperature 0, or the trainer's eval settings, stated); held-out = the
trainer's own eval set for that adapter (`docs/EVAL_SETS.md` in
training-atr-models), scored by the same `wsp.metrics` code; C4 = one short
QLoRA continuation through `train_spec`.

Amendments from the adapter track (08.11.2026, docs/ADAPTER_REPORT.md):

- **Engine.** The pass engine is the trainer's own `evaluate_qlora` (transformers, greedy, cap 3,072): it is deterministic. vLLM is not repeatable
  run to run (same adapter and batch: CER 0.35 vs 0.41; only 2 of 16 pages identical even at one sequence at a time) and differs from the scorer on which
  pages loop (gate G1). A vLLM pass may serve only for gross-defect controls and states its noise.
- **Noise floor.** Whether a page loops is chaotic: merging the adapter into the weights or rescaling every `B` by 1.002 changes which pages loop
  (practice CER −8 points). A session on a loop metric reports a sham of the same tensor (random matrix of the edit's norm) read on the same pages (C5), and the
  number of attempted edits next to the kept ones.
- **Donors.** Adapters trained on one base share no basis (ΔW cosine ≈ 0.1, no common `A`): no donor operation exists; the donor rule is moot for adapters.
- **Held-out subsets.** A document-stratified subset of a frozen draw (here 134 of 733 pages) is allowed when the full draw costs hours, if stated; it does not
  read like the full draw and is compared only paired, with the trainer's full-draw number quoted beside it.

**Proposed amendment (11.11.2026, not adopted): a sham noise floor for page-level sessions.**
Two phase-5 adapter sessions with different programmers kept the same edit. Its practice gain was −10.45 points, and on held-out pages it gained nothing (`docs/PHASE5_REPORT.md`, `docs/PHASE5_FABLE_REPORT.md`). One of three seeded random directions out of the same module passed the keep rule on the 64 practice pages (−5.7 [−11.8, −1.2]). For sessions whose pass reads whole pages, the proposal has three parts:
- keep an edit only if it beats the spread of several seeded C5 shams of the same module and norm;
- use a practice set with enough looping pages (about 200–300 pages for 15–20 loops);
- measure stopping as the end-of-turn margin at the reference's true end, in one teacher-forced pass, rather than by decoding to the end.

Protocol site: amendment A5.
