"""scripts/overlap_matrix.py on synthetic lists: what counts as shared, and that an unrecorded overlap fails the check."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("overlap_matrix", ROOT / "scripts" / "overlap_matrix.py")
om = importlib.util.module_from_spec(spec)
spec.loader.exec_module(om)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _row(key, text, doc="d1", sha=None):
    return {"key": key, "text": text, "doc": doc, "image": "x.png", "image_sha256": sha or f"sha-{key}"}


def _build(tmp_path, monkeypatch, practice, held, expected=None):
    monkeypatch.setattr(om, "ROOT", tmp_path)
    p = _write(tmp_path / "p.jsonl", practice)
    h = _write(tmp_path / "h.jsonl", held)
    return om.build([p], [h], expected or {})


def test_disjoint_lists_share_nothing(tmp_path, monkeypatch):
    m = _build(tmp_path, monkeypatch, [_row("proj/p1/l1", "a line of some length here")],
               [_row("proj/p2/l1", "another line of some length", doc="d2")])
    assert m["pairs"][0]["level"] == "none" and not m["unexpected"]


def test_levels_from_documents_to_lines(tmp_path, monkeypatch):
    held = [_row("proj/p2/l1", "the reference text of a held-out line")]
    doc = _build(tmp_path, monkeypatch, [_row("proj/p1/l1", "practice text, long enough to count")], held)
    assert doc["pairs"][0]["level"] == "documents" and doc["unexpected"][0]["allowed"] == "none"
    page = _build(tmp_path, monkeypatch, [_row("proj/p2/l9", "practice text, long enough to count")], held)
    assert page["pairs"][0]["level"] == "pages"
    line = _build(tmp_path, monkeypatch, [_row("proj/p2/l1", "x", sha="other")], held)
    assert line["pairs"][0]["level"] == "lines" and line["pairs"][0]["lines"] == 1
    crop = _build(tmp_path, monkeypatch, [_row("other/p9/l1", "x", doc="d9", sha="sha-proj/p2/l1")], held)
    assert crop["pairs"][0]["level"] == "lines" and crop["pairs"][0]["crops"] == 1


def test_same_text_under_another_key_is_reported(tmp_path, monkeypatch):
    text = "Ich vor Johanne vor Torberg hern Johannes seligen"
    m = _build(tmp_path, monkeypatch, [_row("a/p1/l1", text + "  ", doc="d1")], [_row("b/p7/l3", text, doc="d2")])
    c = m["pairs"][0]
    assert c["level"] == "texts" and c["text_examples"][0]["heldout_key"] == "b/p7/l3"
    short = _build(tmp_path, monkeypatch, [_row("a/p1/l1", "Amen.", doc="d1")], [_row("b/p7/l3", "Amen.", doc="d2")])
    assert short["pairs"][0]["level"] == "none"


def test_transkribus_page_meets_across_key_formats():
    line_key = "B_168_14-22_2/1472544_0004_56372581/tr_1_tl_32"
    page_key = "010628_1472544_0004_56372581"
    assert om.page_id(line_key) == om.page_id(page_key) == "tk:1472544_0004_56372581"
    assert om.page_id("A_V_1443_Hertwig_test/p0008/tr_2_tl_1") == "A_V_1443_Hertwig_test/p0008"


def test_recorded_overlap_passes_and_a_deeper_one_fails(tmp_path, monkeypatch):
    held = [_row("proj/p2/l1", "the reference text of a held-out line")]
    ok = _build(tmp_path, monkeypatch, [_row("proj/p1/l1", "practice text, long enough to count")], held,
                {("p", "h"): ("documents", "split by page")})
    assert not ok["unexpected"] and ok["pairs"][0]["reason"] == "split by page"
    bad = _build(tmp_path, monkeypatch, [_row("proj/p2/l9", "practice text, long enough to count")], held,
                 {("p", "h"): ("documents", "split by page")})
    assert bad["unexpected"] == [{"practice": "p", "heldout": "h", "level": "pages", "allowed": "documents"}]


def test_committed_lists_share_only_what_is_recorded():
    m = om.build(*om.lists(ROOT))
    assert m["unexpected"] == [] and m["expected_but_empty"] == []
    committed = json.loads((ROOT / "data" / "overlap-matrix.json").read_text(encoding="utf-8"))
    assert committed["by_level"] == m["by_level"] and committed["n_pairs"] == m["n_pairs"]
