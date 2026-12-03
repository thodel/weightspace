"""wsp.data, wsp.audit and wsp.candidates on synthetic inputs (audit G3): PAGE parsing, duplicate keys, the
generated README, the page and identity helpers of the audit, and R12's decision rule."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from wsp import audit, candidates, data

REPO = Path(__file__).resolve().parents[1]
NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"


def page(lines: str, head: str = "") -> str:
    return f'<PcGts xmlns="{NS}"><Metadata>{head}</Metadata><Page><TextRegion id="r1">{lines}</TextRegion></Page></PcGts>'


def line(i: str, text: str | None = "ein wort", baseline: str | None = "0,10 50,10", coords: str | None = "0,0 50,0 50,20 0,20") -> str:
    return (f'<TextLine id="{i}">'
            + (f'<Coords points="{coords}"/>' if coords is not None else "")
            + (f'<Baseline points="{baseline}"/>' if baseline is not None else "")
            + (f"<TextEquiv><Unicode>{text}</Unicode></TextEquiv>" if text is not None else "")
            + "</TextLine>")


def test_page_lines_keeps_only_complete_lines_in_document_order():
    xml = page(line("l1", " erste ") + line("l2", baseline=None) + line("l3", coords=None) + line("l4", text=None)
               + line("l5", text="  ") + line("l6", "letzte", baseline="1.6,10.2 50.9,11"))
    got = data.page_lines(xml)
    assert [x["id"] for x in got] == ["l1", "l6"]
    assert got[0]["text"] == "erste" and got[0]["boundary"] == [(0, 0), (50, 0), (50, 20), (0, 20)]
    assert got[1]["baseline"] == [(1, 10), (50, 11)]                      # coordinates written as floats are truncated


def test_page_doc_id_prefers_transkribus_then_shelfmark_then_fallback():
    assert data.page_doc_id(page("", '<TranskribusMetadata docId="13922499" pageId="1" pageNr="8"/>'), "x") == "13922499"
    assert data.page_doc_id(page("", '<Comments>{"shelfmark": "K 2912,28"}</Comments>'), "x") == "K2912,28"
    assert data.page_doc_id(page("", "<Comments>{not json}</Comments>"), "p0001") == "p0001"
    assert data.page_doc_id(page(""), "p0001") == "p0001"
    assert data.page_nr(page("", '<TranskribusMetadata docId="1" pageNr="8"/>')) == "8" and data.page_nr(page("")) is None


def cand(key: str, text: str) -> data.Candidate:
    return data.Candidate(key=key, text=text, doc="d", page="p", line_id=key, index=None)


def test_duplicate_keys_are_an_error_unless_deduplicated():
    cs = [cand("a", "eins"), cand("b", "zwei"), cand("a", "eins")]
    with pytest.raises(ValueError, match="1 duplicate line keys of 3"):
        data.unique_candidates(cs, dedupe=False, source="src")
    kept, dropped = data.unique_candidates(cs, dedupe=True)
    assert [c.key for c in kept] == ["a", "b"] and dropped == 1
    assert data.unique_candidates(cs[:2], dedupe=False) == (cs[:2], 0)


def test_the_same_key_with_another_text_is_never_dropped():
    cs = [cand("a", "eins"), cand("a", "ains")]
    for dedupe in (False, True):
        with pytest.raises(ValueError, match="different text"):
            data.unique_candidates(cs, dedupe=dedupe)


def test_load_and_file_hash(tmp_path):
    p = tmp_path / "set.jsonl"
    p.write_text('{"key": "a", "text": "ä"}\n\n{"key": "b", "text": "b"}\n', encoding="utf-8")
    assert data.load(p) == [{"key": "a", "text": "ä"}, {"key": "b", "text": "b"}]
    assert data.sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()


def test_the_committed_practice_readme_is_what_the_generator_writes(tmp_path):
    """data/practice/README.md says "do not edit": it must be the generator's output for the committed metas."""
    src = REPO / "data" / "practice"
    for f in list(src.glob("*.meta.json")) + list(src.glob("*.jsonl")):
        (tmp_path / f.name).symlink_to(f)
    out = data.write_readme(tmp_path)
    assert out.read_text(encoding="utf-8") == (src / "README.md").read_text(encoding="utf-8")


def test_readme_counts_rows_from_the_list_and_survives_a_sparse_meta(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"key": "1"}\n{"key": "2"}\n')
    (tmp_path / "a.meta.json").write_text(json.dumps({"set": "a", "n": 700, "sha256": "ff", "seed": 5, "candidates": 9, "documents": ["d1", "d2"]}))
    (tmp_path / "b.meta.json").write_text(json.dumps({"set": "b", "sha256": "ee", "rule": "every third page", "docs": 4}))
    text = data.write_readme(tmp_path).read_text()
    assert "| a | 2 | 9 | 2 | `ff` |" in text                             # 2 rows in the list, whatever n says
    assert "| b | — | — | 4 | `ee` |" in text                             # no list, no candidates: dashes, no KeyError
    assert "`random.Random(5).sample` over 9 candidate lines" in text and "Selection: every third page." in text
    assert "Documents: `d1`, `d2`" in text


def test_audit_page_numbers_and_missing_identities():
    assert audit.norm_page("p0008") == audit.norm_page(8) == audit.norm_page(" 08 ") == "8"
    assert audit.norm_page("fol. 3r") == "fol. 3r"                        # not a page number: left as it is
    assert audit._hertwig_page("A_V_1443_Hertwig_test/p0039/tr_1_tl_2") == 39 and audit._hertwig_page("doc/l1") is None
    assert audit._missing({"missing": []}) == [] and audit._missing({}) == []
    assert audit._missing({"missing": ["/share/export.json"]}) == [{"kind": "identity_source_missing", "files": ["/share/export.json"]}]


def total(delta, lo, hi, clo=None, chi=None):
    return {"total": {"delta_cer": delta, "ci95": [lo, hi], "ci95_cluster": [lo if clo is None else clo, hi if chi is None else chi]}}


def abbrev(lo, hi=0.01):
    return {g: {"delta_share": (lo + hi) / 2, "ci95_share": [lo, hi]} for g in candidates.ABBREV}


PLAN = {"own": "own", "outside": ["o1", "o2"]}


def r12(own_lo=-0.001, abbrev_lo=-0.001, o1=(-0.02, -0.03, -0.01), o2=(0.0, -0.002, 0.002), strata=None):
    own = {**total(0.0, own_lo, 0.002), "abbrev": abbrev(abbrev_lo)}
    if strata:
        own["strata"] = strata
    return candidates.decide_r12({"own": own, "o1": total(*o1), "o2": total(*o2)}, PLAN)


def test_r12_qualifies_only_if_every_condition_holds():
    d = r12()
    assert d["qualifies"] and d["outside_better"] == ["o1"] and not d["loses_abbreviations"] and not d["own_worse"]
    assert d["mean_outside_delta"] == pytest.approx(-0.01) and d["rule"] == candidates.R12


def test_r12_minimum_effects_are_thresholds_not_zero():
    R = candidates.R12
    assert r12(abbrev_lo=R["abbrev_min"])["qualifies"]                    # a loss up to the minimum effect does not count
    lost = r12(abbrev_lo=R["abbrev_min"] + 1e-6)
    assert not lost["qualifies"] and len(lost["loses_abbreviations"]) == len(candidates.ABBREV)
    assert r12(own_lo=R["own_min"])["qualifies"]
    worse = r12(own_lo=R["own_min"] + 1e-6)
    assert worse["own_worse"] and not worse["qualifies"]


def test_r12_a_loss_in_one_stratum_disqualifies():
    d = r12(strata={"latin": {"abbrev": abbrev(-0.001)}, "german": {"abbrev": abbrev(0.001)}})
    assert not d["qualifies"] and all(x.startswith("german: ") for x in d["loses_abbreviations"])


def test_r12_outside_sets():
    assert not r12(o2=(0.01, 0.001, 0.02))["qualifies"]                   # one outside set clearly worse
    none_better = r12(o1=(-0.02, -0.03, 0.001))                           # the page-clustered interval reaches 0
    assert none_better["outside_better"] == [] and not none_better["qualifies"]


def test_schluss_pool_reruns_to_the_recorded_split():
    """scripts/build_schluss_pool.py scanned every list for "pages read before", its own held-out list among
    them once that existed, so a rerun drew from no free page (audit G6)."""
    spec = importlib.util.spec_from_file_location("build_schluss_pool", REPO / "scripts" / "build_schluss_pool.py")
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    rec = json.loads((REPO / "data" / "ood" / "schluss.split.json").read_text())
    names = sorted(rec["pool"]["page_names"] + rec["heldout"]["page_names"])
    used = b.pages_in_earlier_lists()
    assert sorted(used) == rec["pages_in_earlier_lists"]
    assert b.split(names, used) == set(rec["heldout"]["page_names"])
    assert b.split(list(reversed(names)), used) == set(rec["heldout"]["page_names"])      # not a matter of input order
    # what the scan gave before: with the lists drawn from the split counted in, no page is free
    everything = used | {r["key"].split("/")[1] for n in b.DERIVED for d in ("practice", "heldout")
                         for p in [REPO / "data" / d / f"{n}.jsonl"] if p.exists()
                         for r in data.load(p) if r["key"].startswith(b.PROJECT + "/")}
    assert b.split(names, everything) == set()
