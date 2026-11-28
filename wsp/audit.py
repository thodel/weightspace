"""Overlap audit: which documents a practice set draws from, against the held-out identities.

    python -m wsp.audit overlap --practice data/practice/<set>.jsonl [...] --out data/practice/overlap.json

Held-out identities (the sets that are never practice):

- BLB: the ``*_eval`` projects of ``lassberg-blb-gt`` — object (shelfmark) ids from
  ``export.json`` ``split.projects.<p>.eval_objects``;
- Hertwig: document 13922499, the eval pages of ``pipeline.py eval``
  (8, 17, 26, 39, 48, 55; docs/MODELS.md) = the HF project ``A_V_1443_Hertwig_test``;
- german-medieval-v1: the test (and validation) document ids of
  ``training-atr-models/config/heldout_eval_documents.json``.

A practice line from an arrow has no document id (``doc: null``); such a set is
reported as *not auditable by id* with the arrow's provenance instead.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BLB_EXPORT = Path("/mnt/wbkolleg_dh_1/tei/datasets/lassberg-blb-gt/export.json")
HELDOUT_CONFIG = Path.home() / "Repo/training-atr-models/config/heldout_eval_documents.json"
HERTWIG_DOC = "13922499"
HERTWIG_EVAL_PAGES = {8, 17, 26, 39, 48, 55}
#: Schlussredaktion (A_V_1447): the 8 pages of `A_V_1447_Schlussredaktion_test` (24.10 = 25.10 export)
SCHLUSS_DOC = "13922579"
SCHLUSS_EVAL_PAGES = {12, 30, 49, 69, 89, 105, 125, 142}


def norm_id(s: str) -> str:
    """One spelling for a BLB shelfmark: the PAGE Comments write ``K2911, 14``,
    ``export.json`` writes ``K2911-14``. Spaces, commas and hyphens are dropped."""
    return re.sub(r"[ ,\-]", "", s)


def norm_page(p) -> str:
    """One spelling for a page number: line keys write ``p0008``, PAGE metadata writes ``8``. Until
    14.11.2026 the two were compared as strings and could never be equal, so the page-level audit of a
    validation set reported clean whatever it was given (``overlap-bern-val.json``)."""
    m = re.fullmatch(r"p?0*(\d+)", str(p).strip())
    return m.group(1) if m else str(p)


def duplicates(rows: list[dict]) -> list[dict]:
    """Lines listed twice within one set: the same key, or the same crop (``image_sha256``) under two
    keys. A page that is in the source twice counts each of its lines twice in every score
    (``reichenau-heldout``: 1,760 of 4,374 rows)."""
    out = []
    keys: dict = {}
    for r in rows:
        keys[r["key"]] = keys.get(r["key"], 0) + 1
    dk = sorted(k for k, n in keys.items() if n > 1)
    if dk:
        out.append({"kind": "duplicate_keys", "n": len(dk), "rows": sum(keys[k] - 1 for k in dk), "examples": dk[:5]})
    by_image: dict = {}
    for r in rows:
        if r.get("image_sha256"):
            by_image.setdefault(r["image_sha256"], set()).add(r["key"])
    di = sorted(sorted(v) for v in by_image.values() if len(v) > 1)
    if di:
        out.append({"kind": "duplicate_images", "n": len(di), "examples": di[:5]})
    return out


def _missing(ids: dict) -> list[dict]:
    """The audit fails closed: without the identity files it cannot say clean (until 14.11.2026 a missing
    share gave empty identity sets, and empty sets overlap with nothing)."""
    return [{"kind": "identity_source_missing", "files": ids["missing"]}] if ids.get("missing") else []


def heldout_identities() -> dict:
    out: dict = {"blb_eval_objects": {}, "hertwig": {"doc": HERTWIG_DOC, "eval_pages": sorted(HERTWIG_EVAL_PAGES)},
                 "medieval": {}, "missing": [str(p) for p in (BLB_EXPORT, HELDOUT_CONFIG) if not p.exists()]}
    if BLB_EXPORT.exists():
        split = json.loads(BLB_EXPORT.read_text())["split"]
        out["blb_eval_objects"] = {p: v["eval_objects"] for p, v in split["projects"].items()}
        out["blb_split"] = {k: split[k] for k in ("by", "fraction", "seed", "forced_eval")}
    if HELDOUT_CONFIG.exists():
        for s in json.loads(HELDOUT_CONFIG.read_text())["sets"]:
            out["medieval"][s["name"]] = {"test_documents": s.get("test_documents", []),
                                          "val_documents": s.get("val_documents", []),
                                          "page_digests": s.get("page_digests")}
    return out


def _hertwig_page(key: str) -> int | None:
    m = re.search(r"/p(\d{4})/", key)
    return int(m.group(1)) if m else None


def audit_set(lst: Path, ids: dict) -> dict:
    rows = [json.loads(l) for l in lst.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_path = lst.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    docs = sorted({r["doc"] for r in rows if r.get("doc")})
    report = {"set": lst.stem, "lines": len(rows), "sha256": meta.get("sha256"), "source": meta.get("source"),
              "documents": docs, "findings": _missing(ids) + duplicates(rows), "auditable_by_id": bool(docs)}
    blb_eval_norm = {norm_id(o) for objs in ids["blb_eval_objects"].values() for o in objs}
    hits = [d for d in docs if norm_id(d) in blb_eval_norm]
    if hits:
        report["findings"].append({"kind": "blb_eval_object_in_practice", "documents": hits})
    for name, doc, eval_pages in (("hertwig", HERTWIG_DOC, HERTWIG_EVAL_PAGES), ("schlussredaktion", SCHLUSS_DOC, SCHLUSS_EVAL_PAGES)):
        if doc not in docs:
            continue
        # pages of *this* document only: page numbers repeat across volumes
        pages = sorted({p for p in (_hertwig_page(r["key"]) for r in rows if r.get("doc") == doc) if p is not None})
        bad = sorted(set(pages) & eval_pages)
        report[f"{name}_pages"] = pages
        if bad:
            report["findings"].append({"kind": f"{name}_eval_page_in_practice", "pages": bad})
    for name, s in ids["medieval"].items():
        tdocs = set(s["test_documents"]); vdocs = set(s["val_documents"])
        t_hits = [d for d in docs if d in tdocs]
        v_hits = [d for d in docs if d in vdocs]
        if t_hits:
            report["findings"].append({"kind": f"{name}_test_document_in_practice", "documents": t_hits})
        if v_hits:
            report["findings"].append({"kind": f"{name}_val_document_in_practice", "documents": v_hits})
    if not docs:
        report["provenance"] = meta.get("source_info")
        report["note"] = ("no document ids in the source; audit by provenance: "
                          "the arrow's identity is its sha256 and the job that compiled it")
    report["clean"] = not report["findings"]
    return report


def audit_heldout(lst: Path, practice: list[Path], ids: dict) -> dict:
    """A held-out list is sound when every document is a held-out identity and no
    document appears in any practice list (PROTOCOL.md §2.3)."""
    rows = [json.loads(l) for l in lst.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_path = lst.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    docs = sorted({r["doc"] for r in rows if r.get("doc")})
    blb_eval_norm = {norm_id(o) for objs in ids["blb_eval_objects"].values() for o in objs}
    report = {"set": lst.stem, "lines": len(rows), "sha256": meta.get("sha256"), "source": meta.get("source"),
              "documents": docs, "findings": _missing(ids) + duplicates(rows), "against": []}
    if not docs:
        report["findings"].append({"kind": "no_document_ids"})
    # Two kinds of held-out identity. BLB: the object (shelfmark) is the unit, split at object level.
    # Transkribus exports (Bern 1528): one document per volume, split at *page* level into a
    # `<project>_test` project; the unit is (document, page) and the row's project must be a test project.
    def page_of(r):
        parts = r["key"].split("/")
        return (r.get("doc"), parts[1] if len(parts) > 2 else None)
    blb_docs = [d for d in docs if norm_id(d) in blb_eval_norm]
    tk_rows = [r for r in rows if r.get("doc") and norm_id(r["doc"]) not in blb_eval_norm]
    not_test = sorted({r["key"].split("/")[0] for r in tk_rows if not r["key"].split("/")[0].endswith("_test")})
    if not_test:
        report["findings"].append({"kind": "rows_neither_blb_eval_object_nor_test_project", "projects": not_test})
    report["identity"] = {"blb_objects": blb_docs,
                          "test_pages": sorted({f"{d}/{p}" for d, p in (page_of(r) for r in tk_rows)})}
    held_pages = {page_of(r) for r in tk_rows}
    for p in practice:
        prows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        pdocs = {norm_id(r["doc"]) for r in prows if r.get("doc")}
        shared = [d for d in blb_docs if norm_id(d) in pdocs]
        ppages = {page_of(r) for r in prows if r.get("doc")}
        shared_pages = sorted(f"{d}/{pg}" for d, pg in held_pages & ppages)
        report["against"].append({"practice": p.stem, "documents": len(pdocs), "shared": shared,
                                  "shared_pages": shared_pages})
        if shared:
            report["findings"].append({"kind": "document_shared_with_practice", "practice": p.stem, "documents": shared})
        if shared_pages:
            report["findings"].append({"kind": "page_shared_with_practice", "practice": p.stem, "pages": shared_pages})
    report["clean"] = not report["findings"]
    return report


def job_pages(job_dir: Path, lists: str = "pages_train*.lst") -> dict:
    """Pages a trainer job trained on: (document, page) from the PAGE XML named in its ``data/pages_train*.lst``.
    Document = Transkribus docId, else the BLB shelfmark of the Comments; page = pageNr, else the file stem."""
    from wsp.data import page_doc_id, page_nr
    out = {"pages": set(), "documents": set()}
    for lst in sorted((Path(job_dir) / "data").glob(lists)):
        for line in lst.read_text().split():
            f = Path(job_dir) / "data" / "pages" / Path(line).name
            if f.exists():
                text = f.read_text(encoding="utf-8")
                doc = norm_id(page_doc_id(text, ""))
                page = page_nr(text) or f.stem.split("_", 1)[-1]
            else:       # the trainer prunes chunk files after compiling; the BLB names carry `<n>_<shelfmark>_<page>.xml`
                stem = f.stem.split("_", 1)[-1]
                doc, _, page = stem.rpartition("_")
                doc = norm_id(doc)
            out["pages"].add((doc, page))
            out["documents"].add(doc)
    return out


def audit_validation(practice: Path, heldout: Path | None, job_dir: Path, unit: str) -> dict:
    """A validation-based practice set is sound when none of its documents (``unit='object'``, BLB: the split is by
    object) or (document, page) pairs (``unit='page'``, Bern) is in the subject's training pages, and none is in the held-out list."""
    rows = [json.loads(l) for l in Path(practice).read_text(encoding="utf-8").splitlines() if l.strip()]
    tr = job_pages(job_dir)
    def ident(r):
        d = norm_id(r["doc"])
        if unit == "object":
            return d
        pg = r.get("page") if r.get("page") is not None else r["key"].split("/")[1]
        return (d, norm_page(pg))
    pids = {ident(r) for r in rows}
    train_ids = tr["documents"] if unit == "object" else {(d, norm_page(p)) for d, p in tr["pages"]}
    report = {"set": Path(practice).stem, "lines": len(rows), "unit": unit, "units": len(pids), "training_job": str(job_dir),
              "training_pages": len(tr["pages"]), "findings": duplicates(rows)}
    if not tr["pages"]:
        report["findings"].append({"kind": "no_training_pages_found", "job": str(job_dir)})
    shared = sorted(map(str, pids & train_ids))
    if shared:
        report["findings"].append({"kind": "practice_unit_in_training_pages", "units": shared})
    if heldout is not None:
        hrows = [json.loads(l) for l in Path(heldout).read_text(encoding="utf-8").splitlines() if l.strip()]
        hids = {ident(r) for r in hrows}
        hs = sorted(map(str, pids & hids))
        report["heldout"] = {"set": Path(heldout).stem, "lines": len(hrows), "units": len(hids)}
        if hs:
            report["findings"].append({"kind": "practice_unit_in_heldout", "units": hs})
        hk = {r["key"] for r in hrows} & {r["key"] for r in rows}
        if hk:
            report["findings"].append({"kind": "line_key_in_both", "n": len(hk)})
    report["clean"] = not report["findings"]
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp.audit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overlap")
    o.add_argument("--practice", nargs="+", required=True)
    o.add_argument("--out", default="data/practice/overlap.json")
    h = sub.add_parser("heldout", help="a held-out list: all documents held-out identities, none shared with practice")
    h.add_argument("--heldout", required=True)
    h.add_argument("--practice", nargs="+", required=True)
    h.add_argument("--out", default="data/heldout/overlap.json")
    v = sub.add_parser("validation", help="a validation-based practice set: disjoint from the subject's training pages and from the held-out set")
    v.add_argument("--practice", required=True); v.add_argument("--heldout"); v.add_argument("--job", required=True)
    v.add_argument("--unit", choices=["object", "page"], required=True); v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "validation":
        r = audit_validation(Path(a.practice), Path(a.heldout) if a.heldout else None, Path(a.job), a.unit)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=2, ensure_ascii=False))
        print(f"{r['set']}: {r['lines']} lines, {r['units']} {a.unit}s: " + ("clean" if r["clean"] else "FINDINGS " + json.dumps(r["findings"])))
        return
    ids = heldout_identities()
    if a.cmd == "heldout":
        r = audit_heldout(Path(a.heldout), [Path(p) for p in a.practice], ids)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"heldout_identities": ids, "set": r}, indent=2, ensure_ascii=False))
        status = "clean" if r["clean"] else "FINDINGS " + json.dumps(r["findings"])
        print(f"{r['set']}: {r['lines']} lines, {len(r['documents'])} documents, "
              f"against {[x['practice'] for x in r['against']]}: {status}")
        return
    reports = [audit_set(Path(p), ids) for p in a.practice]
    result = {"heldout_identities": ids, "sets": reports}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    for r in reports:
        status = "clean" if r["clean"] else "FINDINGS " + json.dumps(r["findings"])
        ident = f"{len(r['documents'])} documents" if r["auditable_by_id"] else "not auditable by id (arrow)"
        print(f"{r['set']}: {r['lines']} lines, {ident}: {status}")


if __name__ == "__main__":
    main()
