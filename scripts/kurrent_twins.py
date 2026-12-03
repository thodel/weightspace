"""Twin pages between the adapter track's practice draw and its score set (docs/AUDIT_2026-11-14.md A3, step 1.5).

    python scripts/kurrent_twins.py

``kurrent-val-holdout-64`` (the score set of the planted-defect control A3) was drawn from the pages whose
*key* is not in ``kurrent-val-64``. Three of its pages carry the same reference text as a page of
``kurrent-val-64`` under another key: the validation side holds them twice. Two of those are among the 32
practice pages of the planted-defect control (``kurrent-val-32``). One of the three references is an
editor's placeholder note, not a transcription.

What this does, from the committed files alone (no image, no model):

- finds the twins by reference text and writes them to ``data/practice/kurrent-val-holdout-64.twins.json``;
- writes ``kurrent-val-holdout-61`` (the score set without the three twins) and ``kurrent-val-63``
  (``kurrent-val-64`` without the placeholder page) as subset lists with their own hashes, for sessions
  from now on; the old lists stay as they are and their meta files say what was found;
- recomputes the CER of every planted-adapter run on the 61 pages from the per-page counts in its
  ``summary.json``, next to the number on 64 (``docs/controls/planted-adapter-twins.{json,md}``).

Where the score cache is (``~/atr-cache/wsp/scores``), the clean and the corrupted adapter are recomputed the
same way; their per-page counts are not in the repository. Still to do where the images are: compare the
twins by pixels and add image hashes to the two score lists (the lists here carry none).
"""
import hashlib
import json
from pathlib import Path

from wsp.metrics import normalise
from wsp import paths as wsp_paths

REPO = Path(__file__).resolve().parent.parent
P = REPO / "data/practice"
PRACTICE, PRACTICE32, SCORE = "kurrent-val-64", "kurrent-val-32", "kurrent-val-holdout-64"
#: found by reading the twins' references: a note to the transcribers in place of a transcription
PLACEHOLDER = "Noch nicht transkribieren!"
SCORES = wsp_paths.CACHE / "scores"


def _load(name: str) -> list[dict]:
    return [json.loads(l) for l in (P / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(name: str, rows: list[dict]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (P / f"{name}.jsonl").write_text(body, encoding="utf-8")
    return hashlib.sha256(body.encode()).hexdigest()


def twins(score: list[dict], practice: list[dict]) -> list[dict]:
    """Pages of the score set whose reference text is that of a practice page."""
    by_text: dict[str, list[str]] = {}
    for r in practice:
        by_text.setdefault(normalise(r["text"]), []).append(r["key"])
    out = []
    for r in score:
        hit = by_text.get(normalise(r["text"]))
        if hit:
            out.append({"score_key": r["key"], "practice_keys": hit, "ref_chars": len(normalise(r["text"])),
                        "same_transkribus_page": any(k.split("_", 1)[1] == r["key"].split("_", 1)[1] for k in hit),
                        "placeholder": normalise(r["text"]).startswith(PLACEHOLDER)})
    return out


def cer(per_page: list, keys: list[str], drop: set[str]) -> dict:
    kept = [(e, c) for (e, c), k in zip(per_page, keys) if k not in drop]
    return {"pages": len(kept), "chars": sum(c for _, c in kept), "cer": sum(e for e, _ in kept) / sum(c for _, c in kept)}


def main():
    practice, practice32, score = _load(PRACTICE), _load(PRACTICE32), _load(SCORE)
    found = twins(score, practice)
    in32 = {r["key"] for r in practice32}
    for t in found:
        t["practice_key_in_kurrent-val-32"] = [k for k in t["practice_keys"] if k in in32]
    drop_score = {t["score_key"] for t in found}
    placeholder_practice = {r["key"] for r in practice if normalise(r["text"]).startswith(PLACEHOLDER)}
    (P / f"{SCORE}.twins.json").write_text(json.dumps(
        {"score_set": SCORE, "practice_set": PRACTICE, "compared": "reference text after wsp.metrics.normalise; the score list carries no image hashes",
         "twins": found, "placeholder_pages_in_practice": sorted(placeholder_practice)}, indent=1, ensure_ascii=False))

    # the two subset lists, and what the old metas now say
    smeta = json.loads((P / f"{SCORE}.meta.json").read_text())
    rows61 = [r for r in score if r["key"] not in drop_score]
    name61 = f"kurrent-val-holdout-{len(rows61)}"
    sha61 = _write(name61, rows61)
    (P / f"{name61}.meta.json").write_text(json.dumps(
        {"set": name61, "source": f"data/practice/{SCORE}.jsonl", "source_sha256": smeta["sha256"], "n": len(rows61), "seed": smeta["seed"],
         "docs": len({r["doc"] for r in rows61}), "sha256": sha61, "role": smeta["role"],
         "excluded": sorted(drop_score),
         "selection": f"{SCORE} minus the pages whose reference text is that of a {PRACTICE} page (scripts/kurrent_twins.py)",
         "disjoint_from": f"{PRACTICE} (page keys and reference texts; pixels not compared, the list carries no image hashes)",
         "ref_chars_median": sorted(len(r["text"]) for r in rows61)[len(rows61) // 2],
         **({"provenance": smeta["provenance"]} if "provenance" in smeta else {})}, indent=2, ensure_ascii=False))
    smeta.update({"superseded_by": name61,
                  "twins_note": f"{len(found)} pages carry the reference text of a {PRACTICE} page under another key "
                                f"({SCORE}.twins.json); 'disjoint_from' above is true of page keys only (docs/AUDIT_2026-11-14.md A3)"})
    (P / f"{SCORE}.meta.json").write_text(json.dumps(smeta, indent=2, ensure_ascii=False))

    pmeta = json.loads((P / f"{PRACTICE}.meta.json").read_text())
    rows63 = [r for r in practice if r["key"] not in placeholder_practice]
    name63 = f"kurrent-val-{len(rows63)}"
    sha63 = _write(name63, rows63)
    (P / f"{name63}.meta.json").write_text(json.dumps(
        {**{k: v for k, v in pmeta.items() if k not in ("superseded_by", "placeholder_note")},
         "set": name63, "source": f"data/practice/{PRACTICE}.jsonl", "source_sha256": pmeta["sha256"], "n": len(rows63),
         "documents": sorted({r["doc"] for r in rows63}), "sha256": sha63, "excluded": sorted(placeholder_practice),
         "selection": f"{PRACTICE} minus the page whose reference is a note to the transcribers (scripts/kurrent_twins.py)"},
        indent=2, ensure_ascii=False))
    pmeta.update({"superseded_by": name63,
                  "placeholder_note": f"{sorted(placeholder_practice)}: the reference is a note to the transcribers "
                                      f"('{PLACEHOLDER} …'), not a transcription (docs/AUDIT_2026-11-14.md A3)"})
    (P / f"{PRACTICE}.meta.json").write_text(json.dumps(pmeta, indent=2, ensure_ascii=False))

    # every planted-adapter run with per-page counts on the score set: 64 pages as scored, and without the twins
    runs = {}
    for s in sorted((REPO / "runs").glob("*planted-adapter*/summary.json")):
        h = json.loads(s.read_text()).get("heldout") or {}
        if h.get("set") == SCORE and h.get("per_page") and h.get("keys"):
            runs[s.parent.name] = {"as_scored": cer(h["per_page"], h["keys"], set()), "without_twins": cer(h["per_page"], h["keys"], drop_score)}
    cached = {}
    for f in sorted(SCORES.glob(f"adapter-{SCORE}-{smeta['sha256'][:10]}-*.json")) if SCORES.is_dir() else []:
        d = json.loads(f.read_text())
        cached[Path(str(d.get("adapter"))).name] = {"digest": d.get("digest"), "as_scored": cer(d["per_page"], d["keys"], set()),
                                                    "without_twins": cer(d["per_page"], d["keys"], drop_score)}
    out = {"score_set": SCORE, "without": sorted(drop_score), "runs": runs, "adapters_from_score_cache": cached,
           "note": None if cached else "clean and corrupted adapters: their per-page counts are in ~/atr-cache/wsp/scores, not in the repository; run this where they are"}
    (REPO / "docs/controls/planted-adapter-twins.json").write_text(json.dumps(out, indent=1))
    L = ["# Planted-defect control on the adapter: the score set without its three twin pages", "",
         f"Generated by `scripts/kurrent_twins.py` (docs/AUDIT_2026-11-14.md A3). `{SCORE}` holds three pages whose reference text is that of a "
         f"`{PRACTICE}` page; two of those practice pages are among the 32 the sessions practised on, and one of the three references is a "
         "note to the transcribers. CER from the per-page counts of each run's `summary.json`, on the 64 pages as scored and on the "
         f"{len(rows61)} without the twins (`{name61}`). No model was read again.", "",
         "| run | CER, 64 pages | CER, 61 pages | change (points) |", "|---|---:|---:|---:|"]
    for name, r in {**cached, **runs}.items():
        a, b = r["as_scored"]["cer"], r["without_twins"]["cer"]
        L.append(f"| `{name}` | {a:.3f} | {b:.3f} | {100 * (b - a):+.1f} |")
    if not cached:
        L += ["", "The clean and the corrupted adapters are not in this table: their per-page counts are in the score cache, not in the repository."]
    (REPO / "docs/controls/planted-adapter-twins.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=1, ensure_ascii=False))
    print(name61, sha61, "|", name63, sha63)
    print("\n".join(L))


if __name__ == "__main__":
    main()
