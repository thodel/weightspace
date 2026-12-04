"""scripts/data_index.py: the machine-independent hash of a list (audit H2). The committed lists hold the crop
paths of the server they were built on; the second hash must not depend on that directory, and nothing else of
a list may change when the paths are written relative."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("data_index", ROOT / "scripts" / "data_index.py")
di = importlib.util.module_from_spec(spec)
spec.loader.exec_module(di)


def rows(base: str, text: str | None = None) -> list[dict]:
    return [{"key": "d/p1/l1", "text": "erste zeile", "image": f"{base}/wsp/practice/s/d_p1_l1.png", "doc": "d", "image_sha256": "aa"},
            {"key": "d/p1/l2", "text": text or f"text that names {base} is no path", "image": f"{base}/wsp/practice/s/d_p1_l2.png", "doc": "d"}]


def dump(rs: list[dict]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n").encode("utf-8")


def test_the_portable_form_is_the_same_wherever_the_list_was_built():
    a, b = dump(rows("/home/one/cache")), dump(rows("/srv/two/atr"))
    assert hashlib.sha256(a).digest() != hashlib.sha256(b).digest()
    pa, na = di.portable(a, "/home/one/cache")
    pb, nb = di.portable(b, "/srv/two/atr/")                              # a trailing slash on the base is the same base
    assert na == nb == 2
    got = [json.loads(l) for l in pa.decode().splitlines()]
    assert [r["image"] for r in got] == ["wsp/practice/s/d_p1_l1.png", "wsp/practice/s/d_p1_l2.png"]
    assert got[1]["text"] == "text that names /home/one/cache is no path"  # only strings that start with the base
    assert [{**r, "text": ""} for r in got] == [{**r, "text": ""} for r in map(json.loads, pb.decode().splitlines())]


def test_a_list_with_relative_paths_is_its_own_portable_form():
    rel = di.portable(dump(rows("/home/one/cache")), "/home/one/cache")[0]
    assert di.portable(rel, "/home/one/cache") == (rel, 0)
    assert di.portable(rel) == (rel, 0)


def test_image_paths_counts_what_lies_outside_the_recorded_cache():
    rs = rows(di.IMAGE_BASE) + [{"key": "x", "image": "/somewhere/else/x.png"}, {"key": "y", "image": "wsp/practice/s/y.png"}, {"key": "z"}]
    assert di.image_paths(rs) == (2, 1)
    assert di.image_paths(rows(di.IMAGE_BASE + "-other")) == (0, 2)       # a sibling directory is not under the base


def world(tmp_path: Path, base: str) -> Path:
    for d in ("practice", "heldout"):
        (tmp_path / "data" / d).mkdir(parents=True)
    (tmp_path / "runs").mkdir()
    lst = tmp_path / "data" / "practice" / "s.jsonl"
    lst.write_bytes(dump(rows(base)))
    (tmp_path / "data" / "practice" / "s.meta.json").write_text(json.dumps(
        {"set": "s", "n": 2, "sha256": hashlib.sha256(lst.read_bytes()).hexdigest(), "documents": ["d"]}))
    return tmp_path


def test_scan_reports_a_list_built_under_another_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(di.ROLES, "s", (di.TRAIN, "a synthetic list"))
    items, problems = di.scan(world(tmp_path / "a", di.IMAGE_BASE))
    assert problems == [] and items[0]["image_paths"] == 2 and items[0]["sha256"] != items[0]["sha256_portable"]
    other, problems = di.scan(world(tmp_path / "b", "/home/someone/cache"))
    assert len(problems) == 1 and "2 image paths outside" in problems[0]
    assert other[0]["sha256_portable"] == other[0]["sha256"]              # nothing under the recorded base: unchanged


def test_hash_and_export_commands(tmp_path, capsys):
    lst = tmp_path / "mine.jsonl"
    lst.write_bytes(dump(rows("/srv/two/atr", "zweite zeile")))
    assert di.main(["--hash", str(lst), "--base", "/srv/two/atr"]) == 0
    out = capsys.readouterr().out
    want = hashlib.sha256(di.portable(dump(rows(di.IMAGE_BASE, "zweite zeile")))[0]).hexdigest()   # the same rows, built here
    assert f"sha256_portable  {want}" in out and "(2 paths under /srv/two/atr)" in out
    assert di.main(["--export", str(tmp_path / "out")]) == 0
    rec = {x["set"]: x for x in json.loads((ROOT / "data" / di.HASHES).read_text())["lists"]}
    written = sorted((tmp_path / "out").rglob("*.jsonl"))
    assert len(written) == len(rec)
    for f in written:
        raw = f.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec[f.stem]["sha256_portable"] and b"/home/" not in raw


def test_the_committed_hashes_are_those_of_the_lists_and_only_the_paths_differ():
    rec = json.loads((ROOT / "data" / di.HASHES).read_text())
    assert rec["image_base"] == di.IMAGE_BASE
    items, problems = di.scan(ROOT)
    assert problems == [] and di.hashes(items) == (ROOT / "data" / di.HASHES).read_text()
    x = rec["lists"][0]
    raw = (ROOT / x["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == x["sha256"] and x["image_paths"] == x["rows"]
    before = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    after = [json.loads(l) for l in di.portable(raw)[0].decode().splitlines() if l.strip()]
    assert [{**r, "image": r["image"][len(di.IMAGE_BASE) + 1:]} for r in before] == after
