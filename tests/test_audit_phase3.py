"""Audit phase 3 (docs/AUDIT_2026-11-14.md, C2 to C9): the corrected analysis code, on synthetic inputs and on the
committed files it regenerated. No weights, no engine."""
import importlib.util
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from wsp import align, atlas, blocks, metrics, outgeom, zoo
from wsp import layerview as lv

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeKraken:
    """The two methods wsp.zoo.pair_reading uses."""

    def __init__(self, chars, rng, bias=None, hidden=6):
        self._codec = {c: i + 1 for i, c in enumerate(chars)}
        n = len(chars) + 1
        self._t = {"C_0.co.weight": rng.normal(size=(4, 1, 3, 3)), "C_0.co.bias": rng.normal(size=4),
                   "L_1.layer.weight_ih_l0": rng.normal(size=(8, 4)),
                   "O_2.lin.weight": rng.normal(size=(n, hidden)),
                   "O_2.lin.bias": rng.normal(size=n) if bias is None else np.asarray(bias, float)}

    def tensors(self):
        return self._t

    def codec_map(self):
        return dict(self._codec)


# -- 3.2 the blank bias relative to the other biases, on shared rows --------------------------------------------

def test_blank_relative_bias_is_taken_on_the_rows_both_models_have():
    ba = np.array([1.0, 0.0, 0.0, 0.0])                     # blank, then a b c
    bb = np.array([1.0, -1.0, -1.0, -1.0, 9.0, 9.0])        # the same three rows fell by 1; two new rows sit at +9
    rm = {0: 0, 1: 1, 2: 2, 3: 3}
    k = zoo.blank_reading(ba, bb, rm)
    assert k["shared_rows"] == 3
    assert k["mean_other_delta"] == pytest.approx(-1.0) and k["delta_rel"] == pytest.approx(1.0)
    # over all rows the new rows hide the fall: the figure reported before the correction
    assert k["mean_other_delta_all"] == pytest.approx(3.0) and k["delta_rel_all"] == pytest.approx(-3.0)
    same = zoo.blank_reading(ba, bb[:4], rm)                # identical codecs: one number
    assert same["delta_rel"] == pytest.approx(same["delta_rel_all"])
    with pytest.raises(ValueError):
        zoo.blank_reading(ba, bb, {0: 0})


def test_pair_reading_reports_both_blank_figures_and_pairs_rows_by_character():
    rng = np.random.default_rng(1)
    parent = FakeKraken("abc", rng, bias=[1.0, 0.0, 0.0, 0.0])
    child = FakeKraken("xcbay", rng, bias=[1.5, 9.0, -1.0, -1.0, -1.0, 9.0])       # reordered, two new rows
    r = zoo.pair_reading(parent, child)
    assert r["codec"] == {"parent": 3, "child": 5, "shared": 3, "added": 2}
    assert r["blank"]["delta_raw"] == pytest.approx(0.5)
    assert r["blank"]["delta_rel"] == pytest.approx(1.5) and r["blank"]["delta_rel_all"] == pytest.approx(-2.5)


def test_committed_shared_row_values_reproduce_the_survey_and_the_audit_figure():
    d = json.loads((REPO / "docs/zoo/blank_shared_rows.json").read_text())["pairs"]
    x = d["german-xix-v1->german-xix-blb-v1"]
    assert x["added"] == 72 and x["delta_rel_all"] == pytest.approx(0.163, abs=5e-4)
    assert x["delta_rel"] == pytest.approx(0.5705, abs=5e-4)             # the audit's +0.571
    for k, v in d.items():
        if v["added"] == 0 and v["delta_rel"] is not None:
            assert v["delta_rel"] == pytest.approx(v["delta_rel_all"]), k
    sv = json.loads((REPO / "docs/zoo/survey.json").read_text())
    tested = {f"{p['parent']}->{p['child']}" for p in sv["documented_pairs"] if p["status"] == "tested"}
    assert tested | {f"{p['parent']}->{p['child']}" for p in sv["inferred_pairs"]} == set(d)


def test_shared_row_script_reads_rows_two_ways():
    z = _script("zoo_blank_shared")
    rows = [{"row": 0, "bias_child": 1.5, "bias_parent": 1.0}] + \
           [{"row": i, "bias_child": -1.0, "bias_parent": 0.0} for i in (1, 2, 3)] + \
           [{"row": i, "bias_child": 9.0, "bias_parent": None} for i in (4, 5)]
    a = z.from_rows(rows)
    assert a["delta_rel"] == pytest.approx(1.5) and a["delta_rel_all"] == pytest.approx(-2.5)
    desc = lambda b: {"output_layer": {"classes": len(b), "rows": [{"char": c, "bias": v} for c, v in b.items()]}}
    b = z.from_describe(desc({"<blank>": 1.0, "a": 0.0, "b": 0.0, "c": 0.0}),
                        desc({"<blank>": 1.5, "x": 9.0, "c": -1.0, "b": -1.0, "a": -1.0, "y": 9.0}))
    assert b["delta_rel"] == pytest.approx(a["delta_rel"]) and b["delta_rel_all"] == pytest.approx(a["delta_rel_all"])


# -- 3.7 the rare-row proxy follows the codec's script ---------------------------------------------------------

ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def test_script_and_proxy():
    assert zoo.codec_script("abcäöü .,1") == "LATIN"
    assert zoo.codec_script(ARABIC + "abc 12") == "ARABIC"
    assert zoo.codec_script(" .,12") == "LATIN"
    assert zoo.basic_for("LATIN") is zoo.is_basic
    b = zoo.basic_for("ARABIC")
    assert b("ب") and b("١") and b(" ") and b(".") and b("7")
    assert not b("a") and not b("َ")                       # a Latin letter and a vowel mark are the special ones


def test_arabic_pair_is_read_with_its_own_proxy_and_keeps_the_old_reading():
    rng = np.random.default_rng(2)
    chars = ARABIC + "abcde َُ"
    r = zoo.pair_reading(FakeKraken(chars, rng), FakeKraken(chars, rng))
    o, old = r["obs1"], r["obs1_latin_proxy"]
    assert o["script"] == "ARABIC" and o["special_rows"] == 7          # five Latin letters and two marks
    assert old["special_rows"] == len(ARABIC) + 2                      # the inverted proxy: every Arabic letter "rare"
    assert o["frequent_rows"] == 0 and zoo.criteria(o)[2] is None      # no frequent letters defined: (c) not evaluated
    lat = zoo.pair_reading(FakeKraken("abcdeniartsou ̈", rng), FakeKraken("abcdeniartsou ̈", rng))
    assert lat["obs1"]["script"] == "LATIN" and "obs1_latin_proxy" not in lat


# -- 3.3 criteria (a) and (b) in both orientations ----------------------------------------------------------------

def test_a_and_b_flip_when_the_pair_is_swapped():
    rng = np.random.default_rng(3)
    chars = "abcdeniartsou" + "äöüßſ§·¬♀♂"
    x, y = FakeKraken(chars, rng), FakeKraken(chars, rng)
    f, r = zoo.pair_reading(x, y)["obs1"], zoo.pair_reading(y, x)["obs1"]
    assert f["special_norm_up"] == r["special_norm_down"] and f["special_bias_down"] == r["special_bias_up"]
    ab, exact = zoo.reverse_ab(f)
    assert exact and ab == zoo.criteria(r)[:2]
    old = {k: v for k, v in f.items() if k not in ("special_norm_down", "special_bias_up")}     # a reading stored before the fix
    assert zoo.reverse_ab(old) == (ab, False)


def test_seed_pairs_of_the_committed_null_in_both_orientations():
    R = json.loads((REPO / "docs/seed-null/readings.json").read_text())["pairs"]
    seeds = [k for k in R if k.startswith("seed")]
    assert len(seeds) == 10
    fwd = [zoo.criteria(R[k]["obs1"]) for k in seeds]
    assert [c[:4] for c in fwd] == [R[k]["criteria_abcd"] for k in seeds]
    rev = [zoo.reverse_ab(R[k]["obs1"])[0] for k in seeds]
    assert (sum(c[0] for c in fwd), sum(c[1] for c in fwd)) == (3, 2)              # as SEED_NULL T3 had it
    assert (sum(c[0] for c in rev), sum(c[1] for c in rev)) == (7, 8)              # the other way round
    assert sum(c[0] and c[1] for c in fwd) == 1 and sum(c[0] and c[1] for c in rev) == 6
    t = (REPO / "docs/seed-null/tables.md").read_text()
    assert "| 3 and 7 of 10 |" in t and "| 2 and 8 of 10 |" in t


# -- 3.4 the sign of an adapter direction is a convention ---------------------------------------------------------

def test_oriented_lens_entry_does_not_depend_on_the_svd_sign():
    ar = pytest.importorskip("wsp.adapter_read")
    e = {"dir": 0, "sv": 2.0, "watch_z": {"<|im_end|>": -3.6, "<|endoftext|>": 0.4, "\\n": -5.5, "¬": 8.1},
         "promotes": ["A", "B"], "suppresses": ["y", "z"]}
    flipped = dict(e, watch_z={k: -v for k, v in e["watch_z"].items()}, promotes=e["suppresses"], suppresses=e["promotes"])
    a, b = ar.oriented(e), ar.oriented(flipped)
    assert a["flipped"] and not b["flipped"]
    assert {k: v for k, v in a.items() if k != "flipped"} == {k: v for k, v in b.items() if k != "flipped"}
    assert a["watch_z"]["<|im_end|>"] == 3.6 and a["watch_z"]["\\n"] == 5.5 and a["watch_z"]["¬"] == -8.1
    assert a["with_im_end"] == ["y", "z"] and a["against_im_end"] == ["A", "B"]


@pytest.mark.parametrize("name", ["kurrent-page-v1", "kurrent-page-v2"])
def test_committed_adapter_readings_carry_the_oriented_block(name):
    ar = pytest.importorskip("wsp.adapter_read")
    d = json.loads((REPO / f"docs/readings/adapter_{name}.json").read_text())
    lens = [l for r in d["modules"] for l in r.get("lens", [])]
    assert lens and "arbitrary" in d["sign_note"]
    for l in lens:
        assert l["oriented"] == ar.oriented(l) and l["oriented"]["watch_z"]["<|im_end|>"] >= 0
    md = (REPO / f"docs/readings/adapter_{name}.md").read_text()
    assert "lower the end-of-turn token" not in md and "raise it most" not in md


# -- 3.5 characters are counted and aligned in the codec's normal form --------------------------------------------

def test_codec_form():
    assert align.codec_form("abcä") == "NFC" and align.codec_form("abc̈") == "NFD" and align.codec_form("abc") == "NFD"
    nfd = unicodedata.normalize("NFD", "Bär  über")
    assert align.in_codec_form(nfd, "abä") == "Bär über"
    assert align.in_codec_form("Bär", "ab̈") == unicodedata.normalize("NFD", "Bär")


def test_outgeom_counts_precomposed_characters():
    items = [{"text": unicodedata.normalize("NFD", "ä" * 12 + "b" * 3)}]
    c = outgeom.count_chars(items, ["a", "ä", "b", "̈"])
    assert c == Counter({"ä": 12, "b": 3})                      # under NFD: a 12, U+0308 12, ä 0
    g = {"rows": [{"row": 0, "char": "", "parent_row": 0, "count": 0, "class": "blank", "norm_child": 1.0, "norm_parent": 1.0,
                   "bias_child": 0.0, "bias_parent": 0.0, "moved": 0.0}] +
                 [{"row": i + 1, "char": ch, "parent_row": i + 1, "count": 0, "class": "rare", "norm_child": 2.0,
                   "norm_parent": 1.0, "bias_child": 0.0, "bias_parent": 0.5, "moved": 1.0} for i, ch in enumerate("äb̈")]}
    g = outgeom.reclass(g, c)
    cls = {x["char"]: x["class"] for x in g["rows"]}
    assert cls["ä"] == "frequent" and cls["̈"] == "rare" and g["by_class"]["rare"]["rows"] == 1


def test_committed_output_geometry_counts_umlauts():
    g = json.loads((REPO / "docs/viz/outgeom-kraken-german-xix-blb-v1.json").read_text())
    rows = {x["char"]: x for x in g["rows"]}
    assert g["count_form"] == "NFC" and g["reclassed"]["rows_changed"] == 4
    assert all(rows[c]["count"] >= 10 and rows[c]["class"] == "other" for c in "äöü")
    assert {c: v["rows"] for c, v in g["by_class"].items()} == {"frequent": 20, "other": 50, "rare": 154, "new": 72, "blank": 1}
    assert g["by_class"] == outgeom.by_class(g["rows"])


def test_layerview_aligns_a_precomposed_character_as_one_label():
    class S:
        def codec_map(self):
            return {"a": 1, "ä": 2, "b": 3}
    path = [0, 2, 2, 0, 3, 0]
    x = np.zeros((len(path), 4)); x[np.arange(len(path)), path] = 8.0
    cap = {"logp": x - np.logaddexp.reduce(x, axis=1, keepdims=True), "frames": len(path)}
    r = lv.read_line(S(), {"key": "k", "text": unicodedata.normalize("NFD", "äb")}, cap)
    assert r["ref"] == "äb" and r["labels"] == [2, 3] and r["hyp"] == "äb" and r["status"] == ["ok", "ok"]


# -- 3.6 TrOCR: tokens up to the end token ------------------------------------------------------------------------

def test_generated_tokens_stop_at_the_end_token_not_at_the_padding():
    ts = pytest.importorskip("wsp.trocr_subject")
    assert ts.generated_tokens([2, 5, 6, 2, 1, 1, 1], {2}) == (3, True)       # start token 2 == end token: skipped
    assert ts.generated_tokens([2, 5, 6, 7, 8, 9, 2], {2}) == (6, True)
    assert ts.generated_tokens([2, 5, 6, 7], {2}) == (3, False)               # ran to the cap: no end token, no padding
    assert ts.generated_tokens([2, 2], {2}) == (1, True)


# -- 3.7 pairing sites, receptive field, labels --------------------------------------------------------------------

def test_positional_pairing_refuses_lists_of_different_length():
    with pytest.raises(ValueError):
        metrics.per_line_edits(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        blocks.per_line_counts(["a", "b"], ["a"])
    with pytest.raises(ValueError):
        metrics.score(["a"], ["a", "b"])


def test_paired_by_key():
    items = [{"key": "k1", "text": "eins"}, {"key": "k2", "text": "zwei"}]
    rd = [{"key": "k2", "text": "zwej"}, {"key": "k1", "text": "eins"}]
    assert metrics.paired_by_key(rd, items) == (["eins", "zwej"], ["eins", "zwei"])       # reordered file: list order
    for bad in (rd[:1], rd + [{"key": "k3", "text": "x"}], rd + rd[:1], [{"text": "eins"}, rd[0]]):
        with pytest.raises(ValueError):
            metrics.paired_by_key(bad, items)
    with pytest.raises(ValueError):
        metrics.paired_by_key(rd, items + items[:1])


def test_receptive_field_counts_a_conv_stride():
    plain = atlas.spec_rf("[1,16,0,1 Cr{C_0}3,5,2 Mp{Mp_1}2,2 Cr{C_3}3,3,2 O{O_18}1c3]")
    assert plain["C_0"] == {"rf": 5, "jump": 1} and plain["C_3"] == {"rf": 10, "jump": 2}
    strided = atlas.spec_rf("[1,120,0,1 Cr{C_0}4,2,32,4,2 Cr{C_1}4,2,64,1,1 Mp{Mp_2}4,2,4,2 Cr{C_3}3,3,128,1,1 O{O_9}1c3]")
    assert strided["C_0"] == {"rf": 2, "jump": 2}
    assert strided["C_1"] == {"rf": 4, "jump": 2}
    assert strided["C_3"] == {"rf": 4 + 2 + 2 * 4, "jump": 4}


def test_planted_adapter_labels():
    pa = pytest.importorskip("wsp.plant_adapter")
    m = pa.planted_module("p6-scale3-late")
    assert len(m) == 8 and m[0].endswith("24.mlp.down_proj") and m[-1].endswith("31.mlp.down_proj")
    assert pa.planted_module("p3-alpha2") == pa.planted_module("p5-alpha05") == "all (config)"
    assert pa.planted_module("p1-scale3") == pa.MOD_SCALE
    with pytest.raises(KeyError):
        pa.planted_module("p9")
