"""reichenau-heldout-unique: reichenau-heldout with every line once (docs/AUDIT_2026-11-14.md A1, step 1.1).

    python scripts/build_reichenau_heldout_unique.py

``data/heldout/reichenau-heldout.jsonl`` lists 4,374 rows but 2,614 lines: 42 of its 58 pages are in the
source shard under two document ids (1895716 and 1896704) with the same line keys, texts and crops, so
every score on the list counted those pages twice. This list keeps the first row of each key, in source
order: the same keys, crops and image hashes, so every stored reading of ``reichenau-heldout`` can be
re-aggregated on it exactly (as ``blb-eval-hand`` is of ``blb-eval``). It is what
``python -m wsp.data build --heldout --n 0 --dedupe`` gives from the same source.

The old list and its hash stay as they are: the sessions of 7 and 8 November were scored on it, and
their records name it. Its meta file is marked superseded. Needs no image and no model.
"""
import json
from collections import defaultdict
from pathlib import Path

from wsp import audit
from wsp.data import sha256_file
from wsp.metrics import page_of

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data/heldout/reichenau-heldout.jsonl"
OUT = REPO / "data/heldout/reichenau-heldout-unique.jsonl"
PRACTICE = [REPO / "data/practice/reichenau-val-300.jsonl", REPO / "data/practice/reichenau-val-conf-300.jsonl"]


def unique_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    """The first row of each key, and what was dropped. A repeated key must repeat text and crop."""
    first: dict[str, dict] = {}
    kept, dropped = [], 0
    docs_of_page: dict[str, set] = defaultdict(set)
    for r in rows:
        docs_of_page[page_of(r["key"])].add(r["doc"])
        seen = first.get(r["key"])
        if seen is None:
            first[r["key"]] = r
            kept.append(r)
            continue
        if (seen["text"], seen["image_sha256"], seen["image"]) != (r["text"], r["image_sha256"], r["image"]):
            raise ValueError(f"{r['key']}: listed twice with another text or crop; this is not a duplicate to drop")
        dropped += 1
    both = sorted(p for p, d in docs_of_page.items() if len(d) > 1)
    return kept, {"rows_dropped": dropped, "pages": len(docs_of_page), "pages_under_two_documents": both}


def main():
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, info = unique_rows(rows)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    old_meta_path = SRC.with_suffix(".meta.json")
    old = json.loads(old_meta_path.read_text())
    meta = {"set": OUT.stem, "source": str(SRC.relative_to(REPO)), "source_sha256": sha256_file(SRC),
            "source_info": old["source_info"], "n": len(kept), "candidates": len(rows), "sha256": sha256_file(OUT),
            "duplicates_dropped": info["rows_dropped"], "pages": info["pages"],
            "pages_under_two_documents": len(info["pages_under_two_documents"]),
            "documents": sorted({r["doc"] for r in rows}), "skipped": [],
            "selection": "reichenau-heldout, first row of each line key in source order (scripts/build_reichenau_heldout_unique.py); "
                         "the 42 pages listed under both documents keep the document id of their first listing",
            "crops": "those of reichenau-heldout (same image paths and sha256)",
            **({"provenance": old["provenance"]} if "provenance" in old else {})}
    OUT.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    old.update({"superseded_by": OUT.stem,
                "superseded_note": f"{info['rows_dropped']} of {len(rows)} rows repeat a line: {len(info['pages_under_two_documents'])} of "
                                   f"{info['pages']} pages are in the source under two document ids. Kept unchanged because the sessions of "
                                   "7 and 8 November 2026 were scored on it (docs/AUDIT_2026-11-14.md A1); new scores use the unique list."})
    old_meta_path.write_text(json.dumps(old, indent=2, ensure_ascii=False))
    # the audit of the old list, on the unique lines: page ids, line keys and crops against the two Reichenau practice lists
    prac = [json.loads(l) for p in PRACTICE for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    held_pages, prac_pages = {page_of(r["key"]) for r in kept}, {page_of(r["key"]) for r in prac}
    report = {"heldout_lines": len(kept), "heldout_pages": len(held_pages), "practice_conf_pages": len(prac_pages),
              "shared_pages": len(held_pages & prac_pages),
              "shared_line_keys": len({r["key"] for r in kept} & {r["key"] for r in prac}),
              "shared_line_crops_sha256": len({r["image_sha256"] for r in kept} & {r["image_sha256"] for r in prac}),
              "duplicates": audit.duplicates(kept), "duplicates_in_source_list": audit.duplicates(rows),
              "checked": "page ids, line keys and line-crop sha256 against reichenau-val-300 and reichenau-val-conf-300, from the "
                         "committed lists; the page-level image comparison of reichenau-heldout.audit.json holds for a subset of its lines"}
    OUT.with_suffix(".audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(OUT.relative_to(REPO), meta["sha256"], f"{len(kept)} of {len(rows)} rows, {info['pages']} pages, "
          f"{len(info['pages_under_two_documents'])} under two documents")
    print({k: v for k, v in report.items() if k.startswith("shared") or k == "duplicates"})


if __name__ == "__main__":
    main()
