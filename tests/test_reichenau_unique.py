"""docs/AUDIT_2026-11-14.md A1: reichenau-heldout lists 42 of its 58 pages twice; the erratum re-aggregates on every line once."""
import importlib.util
import json
from pathlib import Path

import pytest

from wsp import audit, candidates
from wsp.data import sha256_file

REPO = Path(__file__).resolve().parent.parent
HELD = REPO / "data/heldout"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _rows(name):
    return [json.loads(l) for l in (HELD / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_the_unique_list_is_the_old_one_with_every_line_once():
    old, new = _rows("reichenau-heldout"), _rows("reichenau-heldout-unique")
    assert (len(old), len(new)) == (4374, 2614)
    assert audit.duplicates(old) and not audit.duplicates(new)
    assert {r["key"] for r in new} == {r["key"] for r in old}
    seen, first = set(), []
    for r in old:
        if r["key"] not in seen:
            seen.add(r["key"]); first.append(r)
    assert new == first                                    # first row of each key, source order, rows unchanged
    meta, old_meta = (json.loads((HELD / f"{n}.meta.json").read_text()) for n in ("reichenau-heldout-unique", "reichenau-heldout"))
    assert meta["sha256"] == sha256_file(HELD / "reichenau-heldout-unique.jsonl")
    assert meta["source_sha256"] == old_meta["sha256"] == sha256_file(HELD / "reichenau-heldout.jsonl")   # the old list is untouched
    assert old_meta["superseded_by"] == "reichenau-heldout-unique"
    assert (meta["duplicates_dropped"], meta["pages"], meta["pages_under_two_documents"]) == (1760, 58, 42)


def test_the_builder_refuses_a_repeat_that_is_not_a_duplicate():
    build = _script("build_reichenau_heldout_unique")
    row = {"key": "p/1/a", "text": "x", "image": "a.png", "image_sha256": "h", "doc": "1"}
    kept, info = build.unique_rows([row, {**row, "doc": "2"}, {**row, "key": "p/2/a"}])
    assert [r["key"] for r in kept] == ["p/1/a", "p/2/a"] and kept[0]["doc"] == "1"
    assert info == {"rows_dropped": 1, "pages": 2, "pages_under_two_documents": ["p/1"]}
    with pytest.raises(ValueError, match="another text or crop"):
        build.unique_rows([row, {**row, "text": "y"}])


def test_readings_are_reaggregated_on_the_list(tmp_path):
    lst = tmp_path / "u.jsonl"
    lst.write_text("".join(json.dumps({"key": k, "text": t}) + "\n" for k, t in (("a", "ref a"), ("b", "ref b"))))
    keys, hb, hc, refs = ["a", "b", "a"], ["x", "y", "x"], ["p", "q", "p"], ["ref a", "ref b", "ref a"]
    assert candidates.on_list(keys, hb, hc, refs, lst) == (["a", "b"], ["x", "y"], ["p", "q"], ["ref a", "ref b"])
    with pytest.raises(SystemExit, match="read twice with different results"):
        candidates.on_list(keys, hb, ["p", "q", "other"], refs, lst)
    with pytest.raises(SystemExit, match="no stored reading"):
        candidates.on_list(["a"], ["x"], ["p"], ["ref a"], lst)
    with pytest.raises(SystemExit, match="references differ"):
        candidates.on_list(["a", "b"], ["x", "y"], ["p", "q"], ["ref a", "another"], lst)


def test_the_erratum_plans_differ_from_the_originals_only_in_the_list():
    for name in ("latin_incunabula", "latin_incunabula-v3"):
        plan, unique = candidates.PLANS[name], candidates.PLANS[f"{name}-unique"]
        assert {k: v for k, v in unique.items() if k != "lines"} == plan and "lines" not in plan
        assert (REPO / unique["lines"]["reichenau-heldout"]).exists()


def test_the_committed_totals_are_what_the_counts_give():
    """The as-scored half reproduces the committed candidate tables; the unique half is the erratum."""
    tot = json.loads((REPO / "docs/family/reichenau-heldout-unique-totals.json").read_text())
    assert tot["unique_sha256"] == sha256_file(HELD / "reichenau-heldout-unique.jsonl")
    old = {**json.loads((REPO / "docs/family/candidates-latin_incunabula.json").read_text())["candidates"],
           **json.loads((REPO / "docs/family/candidates-latin_incunabula-v3.json").read_text())["candidates"]}
    for cid, v in tot["candidates"].items():
        was = old[cid]["sets"]["reichenau-heldout"]
        assert v["as_scored"]["lines"] == was["lines"] == 4374 and v["unique"]["lines"] == 2614
        assert v["as_scored"]["total"]["delta_cer"] == pytest.approx(was["total"]["delta_cer"], abs=1e-12)
        assert v["as_scored"]["total"]["ci95"] == pytest.approx(was["total"]["ci95"], abs=1e-12)
        assert v["as_scored"]["own_worse"] == old[cid]["own_worse"]
    assert tot["candidates"]["v2"]["as_scored"]["own_worse"] is True and tot["candidates"]["v2"]["unique"]["own_worse"] is False


# -- A3: the adapter track's score set and its twins ------------------------------------------------

def _plist(name):
    return [json.loads(l) for l in (REPO / "data/practice" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_twins_are_found_by_reference_text():
    tw = _script("kurrent_twins")
    practice = [{"key": "1_10_0001_7", "text": "ein  text"}, {"key": "2_11_0001_8", "text": "anderes"}]
    score = [{"key": "9_10_0001_7", "text": "ein text"}, {"key": "3_12_0001_9", "text": "neu"}]
    found = tw.twins(score, practice)
    assert [(t["score_key"], t["practice_keys"], t["same_transkribus_page"]) for t in found] == [("9_10_0001_7", ["1_10_0001_7"], True)]
    assert tw.cer([[1, 10], [5, 10]], ["a", "b"], {"b"}) == {"pages": 1, "chars": 10, "cer": 0.1}


def test_the_new_kurrent_lists_share_no_reference_text():
    tw = _script("kurrent_twins")
    old_score, score, practice64, practice63 = (_plist(n) for n in ("kurrent-val-holdout-64", "kurrent-val-holdout-61", "kurrent-val-64", "kurrent-val-63"))
    assert len(tw.twins(old_score, practice64)) == 3 and not tw.twins(score, practice64) and not tw.twins(score, practice63)
    assert [r for r in old_score if r["key"] in {x["key"] for x in score}] == score          # a subset, rows and order unchanged
    assert [r for r in practice64 if r["key"] in {x["key"] for x in practice63}] == practice63
    assert not any(r["text"].startswith(tw.PLACEHOLDER) for r in practice63 + score)
    for name, rows in (("kurrent-val-holdout-61", score), ("kurrent-val-63", practice63)):
        meta = json.loads((REPO / "data/practice" / f"{name}.meta.json").read_text())
        assert meta["sha256"] == sha256_file(REPO / "data/practice" / f"{name}.jsonl") and meta["n"] == len(rows)
    for name in ("kurrent-val-holdout-64", "kurrent-val-64"):                               # the old lists are untouched
        meta = json.loads((REPO / "data/practice" / f"{name}.meta.json").read_text())
        assert meta["sha256"] == sha256_file(REPO / "data/practice" / f"{name}.jsonl") and meta["superseded_by"]
