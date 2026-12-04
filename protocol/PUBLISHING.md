# Publishing checklist (GitHub Pages)

The public site is the Quarto site in `site/` (dhbern layout, see
`site/README.md`); it includes these protocol pages, converted at render time. The workflow
`.github/workflows/site.yml` deploys it on pushes to `main`, but only while the repository is
public. The MkDocs build here remains the strict check of the protocol pages.

## Before the first publication

- [x] **Where it lives.** `thodel/weightspace` was made public on 18 Nov 2026; the site is served
      from it by GitHub Pages.
- [x] **Redaction pass** over the site pages: `site/scripts/protocol_to_quarto.py` fails the render
      if a page names an internal host (`asteraix`, `dhserver`, `idhefix`) or path (`/mnt/`, `~/`,
      `/home/`).
- [ ] **Redaction of the repository** (it went public on 18 Nov without one, by decision). State on
      4 Dec (audit phase 7; `docs/AUDIT_2026-11-14.md`): no credential pattern in any of the 410 commits.
      1,563 of 4,744 tracked files contain a `/home/tobias` path (79,668 occurrences: 73,639 are the
      `image` field of the 47 data lists, 5,694 are in run records), 177 the research-share path
      `/mnt/wbkolleg…`, 10 the server name. The paths were **not** rewritten: a list's sha256 depends on
      its image paths, and 1,191 committed files cite the lists by that hash, 265 preregistrations among
      them; run records are records. Instead `data/list-hashes.json` gives every list a second hash that
      does not depend on the machine. The GPU server's IP address was taken out of two documents; it
      remains in the history. Open: whether to rewrite the lists after all
      (`python scripts/data_index.py --export DIR` writes them with relative paths), and whether the
      history is to be rewritten.
- [x] **Data and model references**: each `data/*/*.meta.json` has a `provenance` block (the three
      TrOCR lists added after 18 Nov got theirs on 4 Dec) (HF id or
      DOI, public or not, licence); `docs/MODELS.md` § *Public identifiers* does the same for the models.
- [ ] **Dataset defect** (journal, phase 0): confirm the dataset owner was told,
      before it is published.
- [x] **Licence**: text, figures and run records CC BY 4.0 (`LICENSE-CC-BY-4.0`), code MIT
      (`LICENSE`); `data/` and third-party models keep their owners' licences (README, *Licence*).
- [ ] **Authorship / acknowledgements**: names, affiliation, funding, and how
      AI assistance (the programmer models) is credited.
- [x] `site-url` and `repo-url` are set in `site/_quarto.yml` (`thodel.github.io/weightspace`).
- [x] GitHub → Settings → Pages → Source: **GitHub Actions** (18 Nov).
- [x] Run the workflow (Actions → *Site* → Run workflow) and check the page (18 Nov; it now runs on every push to `main`).

## Optional

- A DOI for a frozen version (Zenodo GitHub integration on a release tag).
