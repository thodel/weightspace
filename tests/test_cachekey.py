"""wsp.cachekey: a cached score is reused only for the same weights, lists and spec (audit G6)."""
import json
import re
from pathlib import Path

from wsp import cachekey

REPO = Path(__file__).resolve().parents[1]
SCORERS = ("global_interp", "sham_alpha_combined", "sham_combined_f1", "sham_combined_f2", "sham_combined_xv",
           "sham_s2_repeats", "s2_parent_sweep")


def files(tmp_path):
    m1, m2, lst = tmp_path / "a.mlmodel", tmp_path / "b.mlmodel", tmp_path / "set.jsonl"
    m1.write_bytes(b"weights a"); m2.write_bytes(b"weights b"); lst.write_text('{"key": "k", "text": "t"}\n')
    return m1, m2, lst


def test_key_names_files_by_name_and_hash(tmp_path):
    m1, m2, lst = files(tmp_path)
    key = cachekey.inputs(models=[m1, m2], lists=[lst], spec={"id": "alpha0.5", "alpha": 0.5})
    assert set(key["models"]) == {"a.mlmodel", "b.mlmodel"} and set(key["lists"]) == {"set.jsonl"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in list(key["models"].values()) + list(key["lists"].values()))
    assert key["spec"] == {"alpha": 0.5, "id": "alpha0.5"}
    assert json.loads(json.dumps(key)) == key                  # what is stored is what is compared


def test_states(tmp_path):
    m1, m2, lst = files(tmp_path)
    key = cachekey.inputs(models=[m1, m2], lists=[lst], spec={"id": "x"})
    out = tmp_path / "x.json"
    assert cachekey.state(out, key) == cachekey.MISSING and not cachekey.usable(out, key)
    out.write_text(json.dumps({"digest": "d", "inputs": key}))
    assert cachekey.state(out, key) == cachekey.CURRENT and cachekey.usable(out, key)
    out.write_text(json.dumps({"digest": "d"}))
    assert cachekey.state(out, key) == cachekey.UNKEYED
    out.write_text("not json")
    assert cachekey.state(out, key) == cachekey.STALE


def test_changed_weights_list_or_spec_make_a_cache_stale(tmp_path):
    m1, m2, lst = files(tmp_path)
    spec = {"id": "x", "alpha": 0.5}
    out = tmp_path / "x.json"
    out.write_text(json.dumps({"inputs": cachekey.inputs(models=[m1, m2], lists=[lst], spec=spec)}))
    m2.write_bytes(b"weights b, retrained")
    assert cachekey.state(out, cachekey.inputs(models=[m1, m2], lists=[lst], spec=spec)) == cachekey.STALE
    m2.write_bytes(b"weights b")
    assert cachekey.state(out, cachekey.inputs(models=[m1, m2], lists=[lst], spec=spec)) == cachekey.CURRENT
    lst.write_text('{"key": "k", "text": "corrected"}\n')
    assert cachekey.state(out, cachekey.inputs(models=[m1, m2], lists=[lst], spec=spec)) == cachekey.STALE
    lst.write_text('{"key": "k", "text": "t"}\n')
    assert cachekey.state(out, cachekey.inputs(models=[m1, m2], lists=[lst], spec={**spec, "alpha": 0.75})) == cachekey.STALE


def test_a_stale_cache_is_set_aside_not_overwritten(tmp_path, capsys):
    m1, m2, lst = files(tmp_path)
    out = tmp_path / "x.json"
    out.write_text(json.dumps({"digest": "old", "inputs": cachekey.inputs(models=[m1], lists=[lst])}))
    key = cachekey.inputs(models=[m1, m2], lists=[lst])
    assert not cachekey.usable(out, key)
    assert not out.exists() and json.loads((tmp_path / "x.json.stale").read_text())["digest"] == "old"
    assert "set aside (stale)" in capsys.readouterr().err
    out.write_text(json.dumps({"digest": "older", "inputs": {}}))
    assert not cachekey.usable(out, key)
    assert (tmp_path / "x.json.stale2").exists()               # a second one does not replace the first
    assert not list(tmp_path.glob("*.json"))                   # a report's *.json glob reads neither


def test_an_unkeyed_cache_is_reused_and_named_unless_asked(tmp_path, capsys, monkeypatch):
    m1, _, lst = files(tmp_path)
    key = cachekey.inputs(models=[m1], lists=[lst])
    out = tmp_path / "x.json"
    out.write_text(json.dumps({"digest": "before 1 Dec"}))
    monkeypatch.delenv("WSP_REFRESH_UNKEYED", raising=False)
    assert cachekey.usable(out, key) and out.exists()
    assert "without recorded inputs reused" in capsys.readouterr().err
    monkeypatch.setenv("WSP_REFRESH_UNKEYED", "1")
    assert not cachekey.usable(out, key)
    assert not out.exists() and (tmp_path / "x.json.stale").exists()


def test_survey_and_warn(tmp_path, capsys):
    m1, m2, lst = files(tmp_path)
    keys = {n: cachekey.inputs(models=[m1], lists=[lst], spec={"id": n}) for n in ("a", "b", "c", "d")}
    (tmp_path / "a.json").write_text(json.dumps({"inputs": keys["a"]}))
    (tmp_path / "b.json").write_text(json.dumps({}))
    (tmp_path / "c.json").write_text(json.dumps({"inputs": cachekey.inputs(models=[m2], lists=[lst], spec={"id": "c"})}))
    found = cachekey.survey((tmp_path / f"{n}.json" for n in "abcd"), lambda f: keys[f.stem])
    assert found == {"current": ["a.json"], "unkeyed": ["b.json"], "stale": ["c.json"], "missing": ["d.json"], "unverified": []}
    cachekey.warn(found, "here")
    err = capsys.readouterr().err
    assert "1 from the present files, 1 without recorded inputs, 1 from other inputs" in err and "here" in err

    def gone(f):
        raise FileNotFoundError("weights are elsewhere")
    assert cachekey.survey([tmp_path / "a.json"], gone)["unverified"] == ["a.json"]
    cachekey.warn({"current": ["a.json"], "unkeyed": [], "stale": [], "missing": [], "unverified": []})
    assert capsys.readouterr().err == ""                       # nothing to say when every cache is current


def test_the_scoring_scripts_use_the_key():
    """The seven scripts that write one JSON per spec skip only through cachekey.usable, and store the key."""
    for name in SCORERS:
        src = (REPO / "scripts" / f"{name}.py").read_text()
        assert "if cachekey.usable(out, key):" in src, name
        assert '"inputs": key' in src, name
        assert not re.search(r"if out\.exists\(\):\s*\n\s*return", src), name
        assert "cachekey.warn(cachekey.survey(" in src, name
