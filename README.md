# weightspace

Weight-space programming for the in-house kraken HTR models: read the weights,
diagnose, patch, measure — and compare the result with ordinary merging and
retraining. Private repo. Plan in [PLAN.md](PLAN.md), model inventory in
[docs/MODELS.md](docs/MODELS.md).

Method source: R. Takehi, J. Teoh, A. Zhang, O. Khattab, "Sparks of Weight-Space Programming" (blog, 2 Nov 2026),
https://rikiyat.github.io/blog/weight-space-programming/ , logs and harness at
https://github.com/RikiyaT/lm_understand-logs .

Status 28.11.2026: see [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md). The kraken and adapter tracks are done and merged. Kraken session 2 has been run by five programmer models ([docs/XVENDOR_REPORT.md](docs/XVENDOR_REPORT.md)). The four that gained all stepped toward the parent model and gained about 0.6 points on held-out, but only one of the five page intervals (Fable 5.1's, [docs/KRAKEN_S2_FABLE.md](docs/KRAKEN_S2_FABLE.md)) excludes 0. Four more Fable 5.2 runs and a fixed-size sweep show that step size explains the spread and practice cannot choose it ([docs/S2_REPEATS.md](docs/S2_REPEATS.md), [docs/S2_PARENT_SWEEP.md](docs/S2_PARENT_SWEEP.md)). The gain matches a short retrain on corrected data and does not beat it; the same retrain on the uncorrected pairs gains nothing. One block-exchange candidate (`latin_incunabula` v3) qualifies (registered, disabled). No pull request is open. The project site is public: <https://thodel.github.io/weightspace/>. A TrOCR track has run stages 0 to 5 ([docs/RESULTS.md](docs/RESULTS.md) R15–R19): on healthy models no programmer edit beats one interpolation toward the donor (Gate 4 not met), and continued training on the practice lines beats that interpolation on both subjects. The activation atlas has levels L0–L3 ([docs/ATLAS_REPORT.md](docs/ATLAS_REPORT.md)); Gate 2 fails for both models, so it stays descriptive.

Public protocol (MkDocs, for GitHub Pages later): [protocol/](protocol/README.md).

Current state: [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) (tracks, findings, open items) · article: [paper/](paper/README.md), [paper/STATUS.md](paper/STATUS.md).

Docs: [PLAN.md](PLAN.md) · [docs/DESIGN.md](docs/DESIGN.md) · [docs/PROTOCOL.md](docs/PROTOCOL.md) · [docs/ASTERAIX_RUNBOOK.md](docs/ASTERAIX_RUNBOOK.md) · [docs/MODELS.md](docs/MODELS.md) · [docs/PAPER.md](docs/PAPER.md) · [docs/RELATED_WORK.md](docs/RELATED_WORK.md) (how prior work assessed text handling) · [docs/SEARCH_LOG.md](docs/SEARCH_LOG.md) (how the literature was searched) · [docs/DEPLOY_ASTERAIX.md](docs/DEPLOY_ASTERAIX.md) (bootstrap commands) · [docs/BRIEF_PHASE0.md](docs/BRIEF_PHASE0.md) (what to do on asteraix first) · [docs/RESULTS.md](docs/RESULTS.md) (R1-R19) · [docs/CONTROLS_REPORT.md](docs/CONTROLS_REPORT.md) · [docs/SEED_NULL.md](docs/SEED_NULL.md) · [docs/ZOO_SURVEY.md](docs/ZOO_SURVEY.md) · [docs/MODEL_FAMILY.md](docs/MODEL_FAMILY.md) · [docs/C4_RETRAIN.md](docs/C4_RETRAIN.md) · [docs/C4_UNCORRECTED.md](docs/C4_UNCORRECTED.md) · [docs/ADAPTER_REPORT.md](docs/ADAPTER_REPORT.md) · [docs/PHASE5_REPORT.md](docs/PHASE5_REPORT.md) · [docs/epics/](docs/epics/EPIC_LLM_PLAYBOOK.md) · [docs/MODELS_TROCR.md](docs/MODELS_TROCR.md) · [docs/epics/EPIC_TROCR_TRACK.md](docs/epics/EPIC_TROCR_TRACK.md)

Layout:

```
wsp/        metrics, ops, diff, align, session (budget + log), subject interface;
            kraken_subject (CoreML, asteraix), lora_subject (peft adapters, phase 5)
tests/      engine-free tests; tests/asteraix/ needs kraken 7.0.2 and a model
deploy/     asteraix_bootstrap.sh — idempotent setup on asteraix
runs/       one folder per WSP session: hypotheses, edits, budget, scores
scripts/    builders of the data lists, aggregators and report scripts, run drivers
docs/       MODELS.md (inventory), READINGS.md (per-model readings), RESULTS.md,
            the reports and their tables, AUDIT_2026-11-14.md
paper/      the article: manuscript.md, references, fact-checks, STATUS.md
protocol/   the public research protocol (MkDocs): method, amendments, journal, results
site/       the public project site (Quarto)
refs/       bibliography of the related work (BibTeX)
models/     DIGESTS.md and PLANTED_DIGESTS.md are tracked; the weights are not (git-ignored)
data/       practice / held-out line lists and their meta files, tracked: README.md is the
            index of all lists, OVERLAP.md what they share; the crops are not in the repository
```

## Licence

- **Code** (`wsp/`, `scripts/`, `tests/`, `deploy/`, `site/scripts/`): MIT, see [LICENSE](LICENSE).
- **Text, figures and run records** (`docs/`, `protocol/`, `paper/`, `site/`, `runs/`): CC BY 4.0,
  see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0).
- **Not covered**: the line transcriptions in `data/`, the twelve line images in `docs/atlas/img/`
  (crops of archival scans: Bern, A_V_1447, and the Kurrent K2911/K2912 manuscripts) and the
  models named in the docs keep the licences of their owners. Each set's `meta.json` has a
  `provenance` block naming the dataset, its URL or DOI, whether it is public, and its licence;
  the models are listed in `docs/MODELS.md`.
  The site's Switzer font is loaded from Fontshare under its own licence.
