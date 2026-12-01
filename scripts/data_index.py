"""Index of every line and page list under data/: its side, its role, its size, how often sessions used it.

    python scripts/data_index.py            # writes data/README.md
    python scripts/data_index.py --check    # exit 1 if a list has no entry in ROLES, or a meta disagrees with its list

Sizes, documents and hashes are read from the lists; the uses are counted from ``runs/**/summary.json``
(``practice_id`` and ``heldout.set``). Side and role are written here by hand (ROLES) and are the part to
keep current when a list is added (audit D1, D6; phase 5 step 3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN = "practice, training side"
VAL = "practice, validation side"
POOL = "practice, out-of-domain pool"
CONF = "confirmation (fresh practice lines)"
DIAG = "diagnostic, not a practice set"
HELD = "held-out"
SCORE = "score set of a control"
OTHER = "practice, lines of a corpus the subject is not recorded to have been trained on"
RETRAIN = "training list of a retraining comparator"

#: list -> (side, role). "Training side" and "validation side" are relative to the subject named in the role.
ROLES: dict[str, tuple[str, str]] = {
    # family 1, Bern 1528
    "bern-train-300": (TRAIN, "`bern-combined-v1` (target 1): the sessions on training lines, among them session 2 and its reruns"),
    "bern-hertwig-train-300": (TRAIN, "`bern-hertwig-v1`/`-v2`: baselines and block statistics of phase 0, one session"),
    "bern-hertwig-train-300-export1025": (DIAG, "the lines of `bern-hertwig-train-300` from the export of 25.10, which pairs 44 of 50 pages with the wrong image; kept to document the mismatch"),
    "bern-val": (VAL, "`bern-combined-v1`: the 17 validation pages of its training job; validation-based practice from 7 Nov (amendment A3), scored on `bern-eval`"),
    "schluss-300": (POOL, "`bern-hertwig-v2` on the Schlussredaktion hand, which it was not trained on (out-of-domain exchange, R13)"),
    "schluss-conf-300": (CONF, "fresh lines of the same pool as `schluss-300`"),
    # family 2, BLB
    "blb-train-300": (TRAIN, "`german-xix-blb-v1` (family 2): the first session and the planted-defect controls on that model (7 to 26 Nov), all on training lines; the same file as `trocr-blb-train-300`"),
    "blb-val-300": (VAL, "`german-xix-blb-v1`: 300 lines of seven objects of `blb-eval-hand`; validation-based practice from 7 Nov (A3). Sessions that practise on it are scored on `blb-eval-hand-b`"),
    # german-medieval
    "medieval-train-300": (TRAIN, "`german-medieval-v1`: baselines and block statistics of phase 0"),
    "medieval-val-300": (VAL, "`german-medieval-v1`: baselines of phase 0 and the block-exchange screen of the model family"),
    "medieval-val-300-archive": (DIAG, "the row indices of `medieval-val-300` from the archived copy of the validation arrow; built to check that the two arrows agree"),
    # block exchange in the model family (R4, R9, R12)
    "reichenau-val-300": (VAL, "`latin_incunabula` and its exchange candidates: own material (R4, R9, R12)"),
    "reichenau-val-conf-300": (CONF, "fresh lines for the candidates' confirmation"),
    "gt-fraktur-300": (POOL, "the exchange candidates on Fraktur print, which `latin_incunabula` was not trained on (R4, R9, R12)"),
    "gt-fraktur-conf-300": (CONF, "fresh lines of the same source as `gt-fraktur-300`"),
    "newseye-onb-val-300": (POOL, "the exchange candidates on newspaper Fraktur (R4, R9, R12)"),
    "newseye-onb-val-conf-300": (CONF, "fresh lines of the same source as `newseye-onb-val-300`"),
    "parzival-300": (POOL, "block-exchange screen of the model family (`textualis_inzigkofen` from `tridis_v2`)"),
    # out-of-domain exchange (R13)
    "federal-minutes-300": (POOL, "`german-xix-blb-v1` on Federal Council minutes (out-of-domain exchange, R13)"),
    "federal-minutes-conf-300": (CONF, "fresh lines of the same pool as `federal-minutes-300`"),
    "basel-grundbuch-300": (POOL, "`german-xix-blb-v1` on the Basel land register (out-of-domain exchange, R13)"),
    "basel-grundbuch-conf-300": (CONF, "fresh lines of the same pool as `basel-grundbuch-300`"),
    "aaeb-300": (POOL, "screen of the out-of-domain exchange (R13); not carried further"),
    "bullinger-300": (POOL, "screen of the out-of-domain exchange (R13); not carried further"),
    "rats-richtebuecher-300": (POOL, "screen of the out-of-domain exchange (R13); not carried further"),
    # adapter track (pages, not lines)
    "kurrent-val-64": (VAL, "adapter `kurrent-page-v2`: 64 pages; practice of the phase 5 adapter sessions. Holds one placeholder page; superseded by `kurrent-val-63` for new sessions"),
    "kurrent-val-63": (VAL, "`kurrent-val-64` without the placeholder page (30 Nov); no session yet"),
    "kurrent-val-32": (VAL, "every second page of `kurrent-val-64`: practice pass of the planted-adapter control"),
    "kurrent-val-holdout-64": (SCORE, "64 validation pages, score set of the planted-adapter control; three pages carry the text of a `kurrent-val-64` page; superseded by `kurrent-val-holdout-61`"),
    "kurrent-val-holdout-61": (SCORE, "`kurrent-val-holdout-64` without the three twin pages (30 Nov)"),
    # TrOCR track
    "trocr-blb-train-300": (OTHER, "TrOCR track: the file `blb-train-300` under the track's name (same sha256). Train projects of the BLB corpus; the TrOCR subjects were not trained on it as far as their training lists can be audited"),
    "trocr-blb-train-300-seen": (OTHER, "the same 300 lines with a `seen_by` field per line (empty for every line); practice of the TrOCR planted-defect sessions (stage 3)"),
    "trocr-blb-train-1200": (OTHER, "TrOCR track: a larger draw from the BLB train projects (1,194 lines)"),
    "trocr-blb-train-1200-seen": (OTHER, "the same lines with `seen_by`; practice of the TrOCR sessions of stage 4 and the small retraining of stage 5"),
    "trocr-blb-train-all-f": (RETRAIN, "every line of the four BLB train projects (38,463): the training list of the large retraining of TrOCR stage 5. Meta file: `trocr-blb-train-all.meta.json` (the list before 11 crops of height 3 were dropped, `…-all-f.dropped.json`)"),
    # held-out
    "blb-eval": (HELD, "family 2 until 7 Nov; half of it turned out to be a printed book. Kept for continuity with the reports before that date"),
    "blb-eval-hand": (HELD, "family 2 from 7 Nov and the TrOCR track: the handwriting part of `blb-eval`, chosen by data properties only"),
    "blb-eval-hand-b": (HELD, "`blb-eval-hand` without the seven objects of `blb-val-300`: for sessions with validation-based practice, and the own-material rule of the out-of-domain exchange"),
    "bern-eval": (HELD, "family 1: the 14 test pages of both volumes"),
    "bern-eval-hertwig": (HELD, "the Hertwig half of `bern-eval` (key prefix), named by the rule of the out-of-domain exchange for `hertwig-v2`; not read under that rule, no candidate reached it"),
    "schluss-heldout": (HELD, "out-of-domain exchange for `hertwig-v2`: 11 pages of the Schlussredaktion volume that were in no earlier list; never read, no candidate reached it"),
    "reichenau-heldout": (HELD, "own material of the `latin_incunabula` candidates as scored on 7 and 8 Nov; lists 42 pages twice. Superseded by `reichenau-heldout-unique`, kept because the run records name its hash"),
    "reichenau-heldout-unique": (HELD, "the same lines, every line once (30 Nov): the set for R4, R9, R12 after the erratum"),
    "gt-fraktur-heldout": (HELD, "the `latin_incunabula` candidates on Fraktur print (R4, R9, R12)"),
    "newseye-heldout": (HELD, "the `latin_incunabula` candidates on newspaper Fraktur (R4, R9, R12)"),
    "federal-minutes-heldout": (HELD, "out-of-domain exchange, primary set (R13)"),
    "basel-grundbuch-heldout": (HELD, "out-of-domain exchange, secondary set (R13)"),
}
META_OF = {"trocr-blb-train-all-f": "trocr-blb-train-all"}
#: metas whose ``sha256`` is by design that of the list they derive from (their own is ``sha256_of_this_file``)
DERIVED = ("trocr-blb-train-300-seen", "trocr-blb-train-1200-seen")
ORDER = [TRAIN, VAL, OTHER, POOL, CONF, RETRAIN, DIAG, SCORE, HELD]


def scan(root: Path) -> tuple[list[dict], list[str]]:
    items, problems = [], []
    for d in ("practice", "heldout"):
        for f in sorted((root / "data" / d).glob("*.jsonl")):
            rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            mp = f.with_name(META_OF.get(f.stem, f.stem) + ".meta.json")
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
            docs = {r["doc"] for r in rows if r.get("doc")}
            if f.stem not in ROLES:
                problems.append(f"{f.stem}: no entry in ROLES")
            if meta is None:
                problems.append(f"{f.stem}: no meta file")
            elif f.stem not in META_OF:
                own = meta.get("sha256_of_this_file") if f.stem in DERIVED else meta.get("sha256")
                if own != sha:
                    problems.append(f"{f.stem}: meta sha256 {str(own)[:12]} is not the list's {sha[:12]}")
                if meta.get("n") != len(rows):
                    problems.append(f"{f.stem}: meta n {meta.get('n')} for {len(rows)} rows")
                if "documents" in meta and isinstance(meta["documents"], list) and set(meta["documents"]) != docs:
                    problems.append(f"{f.stem}: meta lists {len(meta['documents'])} documents, the list has {len(docs)}")
            side, role = ROLES.get(f.stem, ("?", "?"))
            items.append({"set": f.stem, "dir": d, "side": side, "role": role, "rows": len(rows), "keys": len({r['key'] for r in rows}),
                          "documents": len(docs), "sha256": sha, "unit": "pages" if f.stem.startswith("kurrent-") else "lines",
                          "licence": ((meta or {}).get("provenance") or {}).get("licence"),
                          "visibility": ((meta or {}).get("provenance") or {}).get("visibility")})
    return items, problems


def uses(root: Path, items: list[dict]) -> tuple[Counter, Counter, Counter]:
    by_sha: dict[str, list[str]] = {}
    for i in items:
        by_sha.setdefault(i["sha256"], []).append(i["set"])     # two names for one file share its count
    names = {i["set"] for i in items}
    practice, held, other = Counter(), Counter(), Counter()
    for sp in (root / "runs").rglob("summary.json"):
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("practice_id"):
            for name in by_sha.get(s["practice_id"], ["(a list not under data/)"]):
                practice[name] += 1
        h = s.get("heldout")
        if isinstance(h, dict) and h.get("set"):
            (held if h["set"] in names else other)[h["set"]] += 1
    return practice, held, other


def render(items: list[dict], practice: Counter, held: Counter, other: Counter) -> str:
    n_p = sum(1 for i in items if i["side"] not in (HELD, SCORE))
    L = ["# Data lists", "",
         "Generated by `python scripts/data_index.py`; do not edit (side and role are the `ROLES` table of that script). "
         "Every list is `<set>.jsonl` with one row per line (per page for the `kurrent-*` lists): `key`, `text`, `image`, "
         "`doc`, and `image_sha256` where the crop was hashed. `<set>.meta.json` records source, selection, licence and the "
         "list's sha256. The crops are not in the repository.", "",
         f"{len(items)} lists: {n_p} on the practice side, {len(items) - n_p} that are scored only. "
         "What each pair of them shares is in [`OVERLAP.md`](OVERLAP.md); the prose on how the sets were built is in "
         "[`practice/README.md`](practice/README.md) and [`heldout/README.md`](heldout/README.md); the splits of the "
         "out-of-domain sources are in `ood/`.", "",
         "A list's side is relative to the subject named in its role: a training-side list holds lines the subject was "
         "trained on, a validation-side list lines its training run held back, a pool lines of a source the subject was not "
         "trained on. **A practice list is never a held-out list of the same session**; one list, `blb-val-300`, is drawn "
         "from a held-out set and has its own held-out set for that reason.", "",
         "`runs` counts the committed session records (`runs/**/summary.json`) that practised on the list or were scored "
         "on it; a run names its practice list by hash, so two names for one file show the same count. Lists used only by "
         "scripts outside the session harness (screens, baselines, candidate decisions) show 0.", ""]
    for side in ORDER:
        rows = [i for i in items if i["side"] == side]
        if not rows:
            continue
        L += [f"## {side[0].upper()}{side[1:]}", "", "| list | rows | documents | runs | role | sha256 |", "|---|---:|---:|---:|---|---|"]
        for i in rows:
            n = (held if side in (HELD, SCORE) else practice)[i["set"]]
            size = f"{i['rows']} {i['unit']}" if i["unit"] == "pages" else str(i["rows"])
            if i["keys"] != i["rows"]:
                size += f" ({i['keys']} distinct)"
            L.append(f"| `{i['set']}` | {size} | {i['documents'] or '—'} | {n} | {i['role']} | `{i['sha256'][:12]}…` |")
        L.append("")
    if other or practice.get("(a list not under data/)"):
        L += ["## Sets named by run records that are not lists here", ""]
        for name, n in sorted(other.items()):
            L.append(f"- `{name}`: scored by {n} run(s). The adapter's test pages are a draw of the trainer's frozen test side; "
                     "the page ids are in the run records, no list is committed.")
        if practice.get("(a list not under data/)"):
            L.append(f"- {practice['(a list not under data/)']} run(s) name a practice hash that is no list under `data/` (harness smoke runs).")
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    items, problems = scan(ROOT)
    for name in sorted(set(ROLES) - {i["set"] for i in items}):
        problems.append(f"{name}: in ROLES but no such list")
    if not a.check:
        (ROOT / "data" / "README.md").write_text(render(items, *uses(ROOT, items)), encoding="utf-8")
    print(f"{len(items)} lists; problems: {problems or 'none'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
