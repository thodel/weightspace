"""One overlap matrix for every practice list against every held-out list (audit D2, phase 5 step 4).

    python scripts/overlap_matrix.py            # writes data/overlap-matrix.json and data/OVERLAP.md
    python scripts/overlap_matrix.py --check    # exit 1 if a pair shares something that EXPECTED does not name

It needs the committed lists only. For each pair it counts what the two lists share:

- ``lines``: line keys;
- ``crops``: ``image_sha256`` (the same pixels under any key);
- ``pages``: the Transkribus page (document, page number, page id) where the key carries one, so that a
  line list and a page list of the same export meet; otherwise the cluster of ``wsp.metrics.page_of``
  (project/page; the source document for federal-minutes); nothing for arrow rows, which have no page;
- ``documents``: the ``doc`` field in the spelling of ``wsp.audit.norm_id``;
- ``texts``: reference texts of at least ``MIN_TEXT`` characters that are equal after NFC and
  whitespace folding (the twin pages of ``kurrent-val-holdout-64`` were found this way).

What it cannot do: say whether a document is a held-out identity of its corpus (the BLB ``eval_objects``,
the test documents of ``german-medieval-v1``), or whether a practice page was in a subject's training
pages. Those checks are ``python -m wsp.audit overlap|heldout|validation`` and need the share and the
trainer's job folders. A list without document ids (arrow rows) is compared by key, crop and text only.

Sharing a document is not a finding where the corpus is split by page inside one volume (Bern 1528,
Reichenau, gt-fraktur by document in part): ``EXPECTED`` names every pair that shares anything, with the
level up to which sharing is by construction and the reason. A pair outside it must share nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wsp.audit import duplicates, norm_id  # noqa: E402
from wsp.metrics import page_of  # noqa: E402

MIN_TEXT = 20
MAX_EXAMPLES = 30
LEVELS = ("none", "texts", "documents", "pages", "lines")

#: Lists under data/practice that are score sets, never practice (their meta says so in ``role``).
HELD_IN_PRACTICE_DIR = ("kurrent-val-holdout-64", "kurrent-val-holdout-61")

#: (practice, held-out) -> (highest level shared by construction, reason). Checked by ``--check``.
EXPECTED: dict[tuple[str, str], tuple[str, str]] = {}


def _expect(practice: list[str], held: list[str], level: str, why: str) -> None:
    for p in practice:
        for h in held:
            EXPECTED[(p, h)] = (level, why)


_BERN_PAGE_SPLIT = ("Bern 1528 is one Transkribus document per volume, split by page: the held-out pages are the "
                    "`_test` projects, practice comes from the `_train` projects of the same two volumes")
_expect(["bern-hertwig-train-300", "bern-hertwig-train-300-export1025", "bern-train-300", "bern-val"],
        ["bern-eval", "bern-eval-hertwig"], "documents", _BERN_PAGE_SPLIT)
_expect(["schluss-300", "schluss-conf-300"], ["bern-eval"], "documents", _BERN_PAGE_SPLIT)
_SCHLUSS = ("`schluss-heldout` is 11 pages of `A_V_1447_Schlussredaktion_train`, drawn on 8 Nov from the pages that were in "
            "no earlier list, as the held-out side of the out-of-domain exchange for `hertwig-v2` (trained on the other "
            "volume only); the rest of the volume is the practice pool (`scripts/build_schluss_pool.py`)")
_expect(["schluss-300", "schluss-conf-300", "bern-train-300", "bern-val"], ["schluss-heldout"], "documents", _SCHLUSS)
_expect(["blb-val-300"], ["blb-eval", "blb-eval-hand"], "lines",
        "`blb-val-300` is drawn from seven objects of `blb-eval-hand` (validation-based practice, amendment A3); "
        "every session that practises on it is scored on `blb-eval-hand-b`, which leaves those objects out")
_expect(["gt-fraktur-300", "gt-fraktur-conf-300"], ["gt-fraktur-heldout"], "documents",
        "the gt-fraktur corpus is split by page: 9 of the 10 held-out documents also have pages on the practice side "
        "(no page, line or crop shared; the two shared texts are an imprint line that every issue repeats)")
_KURRENT = "the Kurrent validation pages are drawn by page; most documents have pages on both sides"
_expect(["kurrent-val-64", "kurrent-val-32", "kurrent-val-63"], ["kurrent-val-holdout-61"], "documents", _KURRENT)
_expect(["kurrent-val-64", "kurrent-val-32", "kurrent-val-63"], ["kurrent-val-holdout-64"], "pages",
        _KURRENT + ". Three pages of `kurrent-val-holdout-64` carry the reference text of a `kurrent-val-64` page under "
        "another key, two of them with the same Transkribus page id (audit A3, `kurrent-val-holdout-64.twins.json`); "
        "`kurrent-val-holdout-61` drops the three, `kurrent-val-63` drops the placeholder page")
_expect(["aaeb-300"], ["kurrent-val-holdout-64", "kurrent-val-holdout-61"], "pages",
        "the public AAEB collection is one source of the Kurrent corpus: five score pages of the adapter track are the "
        "pages of nine `aaeb-300` lines. `aaeb-300` is a practice set of kraken models (out-of-domain exchange, R13); "
        "the Kurrent page lists are used by the adapter track only, and no session pairs the two")
_FORMULA = "formulaic lines only (a heading, a date line, a salutation); the JSON lists them"
_expect(["basel-grundbuch-300", "basel-grundbuch-conf-300"], ["basel-grundbuch-heldout"], "texts", _FORMULA)
_expect(["federal-minutes-conf-300"], ["federal-minutes-heldout"], "texts", _FORMULA)
_expect(["newseye-onb-val-300"], ["newseye-heldout"], "texts", _FORMULA)
_expect(["trocr-blb-train-all-f"], ["blb-eval", "blb-eval-hand", "blb-eval-hand-b"], "texts",
        "salutations of letters, and one object that is not formula: held-out `K 2912,28` (three pages of a Middle High "
        "German verse fragment, 52 lines of `blb-eval-hand`) has the same verses as the training objects `K 2912,29` and "
        "`K 2912,3`, 13 lines letter for letter. No crop is shared, so these are other images; whether other leaves or "
        "other copies needs the images (found 30.11.2026; data/heldout/README.md says what was recomputed without it)")


#: `<docId>_<pageNr>_<pageId>` as Transkribus names an exported page, inside a line key
#: (`B_168_14-22_2/1472544_0004_56372581/tr_1_tl_32`) or as a page key with a running number in front
#: (`010628_1472544_0004_56372581`).
_TK_PAGE = re.compile(r"(?:^|[/_])(\d{5,9})_(\d{4})_(\d{5,})(?:$|/)")


def page_id(key: str) -> str:
    m = _TK_PAGE.search(key)
    return "tk:" + "_".join(m.groups()) if m else page_of(key)


def fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def read_list(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = {r["key"] for r in rows}
    has_pages = any("/" in r["key"] or ":" not in r["key"] for r in rows)
    return {
        "set": path.stem, "path": str(path.relative_to(ROOT)), "rows": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "keys": keys,
        "crops": {r["image_sha256"] for r in rows if r.get("image_sha256")},
        "pages": {page_id(r["key"]) for r in rows} if has_pages else set(),
        "documents": {norm_id(str(r["doc"])) for r in rows if r.get("doc")},
        "texts": {t for t in (fold(r.get("text") or "") for r in rows) if len(t) >= MIN_TEXT},
        "text_keys": {fold(r.get("text") or ""): r["key"] for r in rows},
        "duplicates": duplicates(rows),
    }


def compare(p: dict, h: dict) -> dict:
    out = {"lines": len(p["keys"] & h["keys"]), "crops": len(p["crops"] & h["crops"]),
           "pages": len(p["pages"] & h["pages"]), "documents": len(p["documents"] & h["documents"]),
           "texts": len(p["texts"] & h["texts"])}
    if out["lines"] or out["crops"]:
        level = "lines"
    elif out["pages"]:
        level = "pages"
    elif out["documents"]:
        level = "documents"
    elif out["texts"]:
        level = "texts"
    else:
        level = "none"
    out["level"] = level
    if out["texts"] and level != "lines":       # the evidence, so that a reader can judge formula against twin
        shared = sorted(p["texts"] & h["texts"], key=lambda t: (-len(t), t))
        out["text_examples"] = [{"chars": len(t), "text": t[:80], "practice_key": p["text_keys"][t],
                                 "heldout_key": h["text_keys"][t]} for t in shared[:MAX_EXAMPLES]]
    out["by_id"] = bool(p["documents"]) and bool(h["documents"])
    return out


def lists(root: Path = ROOT) -> tuple[list[Path], list[Path]]:
    practice = [f for f in sorted((root / "data/practice").glob("*.jsonl")) if f.stem not in HELD_IN_PRACTICE_DIR]
    held = sorted((root / "data/heldout").glob("*.jsonl")) + [root / "data/practice" / f"{s}.jsonl" for s in HELD_IN_PRACTICE_DIR]
    return practice, held


def build(practice: list[Path], held: list[Path], expected: dict | None = None) -> dict:
    expected = EXPECTED if expected is None else expected
    P = [read_list(f) for f in practice]
    H = [read_list(f) for f in held]
    pairs, unexpected = [], []
    for p in P:
        for h in H:
            c = compare(p, h)
            exp = expected.get((p["set"], h["set"]))
            c.update({"practice": p["set"], "heldout": h["set"]})
            if exp:
                c["expected_level"], c["reason"] = exp
            if LEVELS.index(c["level"]) > LEVELS.index(exp[0] if exp else "none"):
                unexpected.append({"practice": p["set"], "heldout": h["set"], "level": c["level"],
                                   "allowed": exp[0] if exp else "none"})
            pairs.append(c)
    stale = sorted(f"{a} x {b}" for (a, b) in expected
                   if not any(x["practice"] == a and x["heldout"] == b and x["level"] != "none" for x in pairs))

    def head(x: dict) -> dict:
        return {"set": x["set"], "path": x["path"], "rows": x["rows"], "keys": len(x["keys"]), "sha256": x["sha256"],
                "documents": len(x["documents"]), "pages": len(x["pages"]), "duplicates": x["duplicates"]}

    counts = {lv: sum(1 for c in pairs if c["level"] == lv) for lv in LEVELS}
    return {"practice": [head(x) for x in P], "heldout": [head(x) for x in H], "min_text": MIN_TEXT,
            "pairs": pairs, "n_pairs": len(pairs), "by_level": counts,
            "not_comparable_by_id": sum(1 for c in pairs if not c["by_id"]),
            "unexpected": unexpected, "expected_but_empty": stale}


def render(m: dict) -> str:
    L = ["# Overlap of practice and held-out lists", "",
         "Generated by `python scripts/overlap_matrix.py` from the committed lists; do not edit. "
         "The numbers are in `data/overlap-matrix.json`.", "",
         f"{len(m['practice'])} practice lists against {len(m['heldout'])} held-out lists, {m['n_pairs']} pairs. "
         + ", ".join(f"{m['by_level'][lv]} share {lv if lv != 'none' else 'nothing'}" for lv in LEVELS) + ". "
         f"A pair is filed under the closest thing it shares (lines or crops, then pages, documents, reference texts "
         f"of {m['min_text']} characters or more). {m['not_comparable_by_id']} pairs involve a list without document ids "
         "(arrow rows) and are compared by key, crop and text only.", "",
         "What this file does not show: whether a held-out document is a held-out identity of its corpus, and whether "
         "a practice page was among a subject's training pages. Those are the audits of `python -m wsp.audit`, which "
         "need the share and the trainer's job folders.", ""]
    if m["unexpected"]:
        L += ["## Pairs that share more than is recorded as intended", ""]
        L += [f"- `{u['practice']}` × `{u['heldout']}`: {u['level']} (allowed: {u['allowed']})" for u in m["unexpected"]]
        L += [""]
    else:
        L += ["No pair shares more than the table below names as intended.", ""]
    L += ["## Pairs that share something", "",
          "| practice | held-out | lines | crops | pages | documents | texts | by construction up to | note |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    notes: list[str] = []
    for c in m["pairs"]:
        if c["level"] == "none":
            continue
        why = c.get("reason")
        if why and why not in notes:
            notes.append(why)
        ref = f"{notes.index(why) + 1}" if why else "**not recorded**"
        L.append(f"| `{c['practice']}` | `{c['heldout']}` | {c['lines']} | {c['crops']} | {c['pages']} | {c['documents']} "
                 f"| {c['texts']} | {c.get('expected_level', '—')} | {ref} |")
    L += ["", "Notes:", ""] + [f"{i}. {n[0].upper()}{n[1:]}." for i, n in enumerate(notes, 1)]
    L += ["", "## Lines listed twice within a list", ""]
    dup = [x for x in m["practice"] + m["heldout"] if x["duplicates"]]
    if dup:
        for x in dup:
            for d in x["duplicates"]:
                what = (f"{d['n']} keys listed more than once ({d['rows']} surplus rows)" if d["kind"] == "duplicate_keys"
                        else f"{d['n']} crops under more than one key")
                L.append(f"- `{x['set']}`: {what}")
    else:
        L.append("None.")
    L += ["", "## The lists", "", "| list | side | rows | documents | pages | sha256 |", "|---|---|---:|---:|---:|---|"]
    for side, xs in (("practice", m["practice"]), ("held-out", m["heldout"])):
        for x in xs:
            L.append(f"| `{x['set']}` | {side} | {x['rows']} | {x['documents'] or '—'} | {x['pages'] or '—'} | `{x['sha256'][:12]}…` |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 on a pair that shares more than EXPECTED allows")
    ap.add_argument("--out", default=str(ROOT / "data/overlap-matrix.json"))
    ap.add_argument("--md", default=str(ROOT / "data/OVERLAP.md"))
    a = ap.parse_args(argv)
    m = build(*lists())
    if not a.check:
        Path(a.out).write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        Path(a.md).write_text(render(m), encoding="utf-8")
    print(f"{m['n_pairs']} pairs: " + ", ".join(f"{k} {v}" for k, v in m["by_level"].items()))
    for u in m["unexpected"]:
        print(f"UNEXPECTED {u['practice']} x {u['heldout']}: {u['level']} (allowed {u['allowed']})")
    for s in m["expected_but_empty"]:
        print(f"expected but empty: {s}")
    return 1 if m["unexpected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
