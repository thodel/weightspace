"""wsp.exchange on a stand-in subject: which tensors a move moves, that every grid cell starts from S unedited,
that S is restored afterwards, and that unrelated lineages are refused.

The stand-in has the interface of wsp.kraken_subject.KrakenSubject (tensors() is the live dict, set_tensor
replaces an entry) and a reading that depends on its weights, so an exchange has a measurable effect:
the first ``round(sum(C_0) - 4)`` characters of a line are misread, and so is every character whose output
bias is negative.
"""
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from wsp import exchange as X

PE = "ꝑ"                       # ꝑ, in the MUFI overlay: an abbreviation character
LINES = ["abba " + PE + " zab", "baba abab", "zz " + PE + PE + " ab", "ab ba ab ba"] * 3


class FakeSubject:
    made: list = []

    def __init__(self, path, device=None):
        d = json.loads(Path(path).read_text())
        self._state = {k: np.array(v, dtype=np.float32) for k, v in d["tensors"].items()}
        self._codec = d["codec"]
        FakeSubject.made.append(self)

    def tensors(self): return self._state
    def codec_map(self): return dict(self._codec)

    def set_tensor(self, name, value):
        value = np.asarray(value, dtype=np.float32)
        assert name in self._state and value.shape == self._state[name].shape
        self._state[name] = value

    def digest(self):
        h = hashlib.sha256()
        for n in sorted(self._state):
            h.update(n.encode()); h.update(self._state[n].tobytes())
        return h.hexdigest()

    def forward(self, items):
        k = max(0, int(round(float(self._state["C_0.co.weight"].sum()) - 4)))
        bad = {ch for ch, row in self._codec.items() if self._state["O_18.lin.bias"][row] < 0}
        out = []
        for it in items:
            t = "".join("?" if c in bad else c for c in it["text"])
            out.append(types.SimpleNamespace(key=it["key"], text="#" * min(k, len(t)) + t[k:]))
        return out


def model(tmp_path: Path, name: str, c0: float, lstm: float, codec: dict, bias: list[float], weight: float) -> Path:
    n = len(bias)
    p = tmp_path / f"{name}.mlmodel"
    p.write_text(json.dumps({"codec": codec, "tensors": {
        "C_0.co.weight": [c0] * 4, "C_0.co.bias": [0.5, 0.5],
        "L_12.layer.weight_ih_l0": [[lstm, 1.0], [1.0, lstm]],
        "O_18.lin.weight": [[weight * (r + 1), -weight * (r + 1)] for r in range(n)], "O_18.lin.bias": bias}}))
    return p


@pytest.fixture
def world(tmp_path, monkeypatch):
    mod = types.ModuleType("wsp.kraken_subject"); mod.KrakenSubject = FakeSubject
    monkeypatch.setitem(sys.modules, "wsp.kraken_subject", mod)
    monkeypatch.setattr(X, "REPO", tmp_path)
    FakeSubject.made = []
    (tmp_path / "data" / "practice").mkdir(parents=True)
    for s in ("own", "other"):
        (tmp_path / "data" / "practice" / f"{s}.jsonl").write_text(
            "".join(json.dumps({"key": f"{s}/p{i // 4}/l{i}", "text": t}) + "\n" for i, t in enumerate(LINES)))
    S = model(tmp_path, "S", 1.0, 2.0, {"a": 1, "b": 2, PE: 3, "z": 4}, [0.0, 1.0, 1.0, 1.0, 1.0], 1.0)
    # G: same lineage (close body), rows in another order, lacks z, has q; its 'a' and its ꝑ rows are negative
    G = model(tmp_path, "G", 1.5, 2.2, {"b": 1, "a": 2, PE: 3, "q": 4}, [0.5, 1.0, -1.0, -1.0, 1.0], 2.0)
    U = model(tmp_path, "U", -1.0, -2.0, {"a": 1, "b": 2, PE: 3, "z": 4}, [0.0, 1.0, 1.0, 1.0, 1.0], 1.0)
    return types.SimpleNamespace(S=S, G=G, U=U, root=tmp_path, readings=tmp_path / "readings")


def fresh(path: Path) -> FakeSubject:
    s = FakeSubject(path); FakeSubject.made.pop(); return s


def test_body_cosine_ignores_the_output_layer_and_other_shapes():
    a = {"C_0.co.weight": np.array([1.0, 0.0]), "O_18.lin.weight": np.array([5.0, 5.0]), "L_12.x": np.ones(3)}
    b = {"C_0.co.weight": np.array([0.0, 1.0]), "O_18.lin.weight": np.array([5.0, 5.0]), "L_12.x": np.ones(4)}
    assert X.body_cosine(a, b) == 0.0
    assert np.isclose(X.body_cosine(a, {**a, "O_18.lin.weight": -a["O_18.lin.weight"]}), 1.0)


def test_parse_combo():
    assert X.parse_combo("v3=Gn_1:1,Gn_3:1,O_15/nonabbrev:0.5") == ("v3", [("Gn_1", 1.0), ("Gn_3", 1.0), ("O_15/nonabbrev", 0.5)])


def test_selected_rows_are_paired_by_character(world):
    S, G = fresh(world.S), fresh(world.G)
    assert X.selected_rows(S, G, "letters") == {0: "<blank>", 1: "a", 2: "b"}            # z is not in G; ꝑ is no letter
    assert X.selected_rows(S, G, "nonabbrev") == {0: "<blank>", 1: "a", 2: "b"}           # ꝑ is protected
    assert X.selected_rows(S, G, "nonabbrev-noblank") == {1: "a", 2: "b"}
    with pytest.raises(KeyError, match="unknown row selection"):
        X.selected_rows(S, G, "vowels")


def test_abbreviation_characters_are_protected():
    assert X._protected(PE) and X._protected("̄") and X._protected("ab")
    assert not X._protected("a") and not X._protected("ß")


def test_a_masked_output_move_moves_only_the_selected_rows(world):
    S, G = fresh(world.S), fresh(world.G)
    st = {k: v.copy() for k, v in S.tensors().items()}
    out_al = X.aligned_parent_output(G, S)
    assert out_al["_rows_shared"] == 4 and out_al["_rows_new"] == 1                       # blank, a, b, ꝑ; z is S's own
    full = X.move_target("O_18", st, G.tensors(), out_al, S, G)
    assert np.array_equal(full["O_18.lin.bias"], np.array([0.5, -1.0, 1.0, -1.0, 1.0], dtype=np.float32))   # G's rows in S's order, z kept
    masked = X.move_target("O_18/nonabbrev-noblank", st, G.tensors(), out_al, S, G)
    assert np.array_equal(masked["O_18.lin.bias"], np.array([0.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32))  # only a and b from G
    assert np.array_equal(masked["O_18.lin.weight"][[0, 3, 4]], st["O_18.lin.weight"][[0, 3, 4]])
    assert np.array_equal(masked["O_18.lin.weight"][[1, 2]], full["O_18.lin.weight"][[1, 2]])
    body = X.move_target("C_0", st, G.tensors(), out_al)
    assert set(body) == {"C_0.co.weight", "C_0.co.bias"} and np.array_equal(body["C_0.co.weight"], G.tensors()["C_0.co.weight"])


def test_exchange_grid(world):
    r = X.exchange(world.S, world.G, ["own", "other"], ["C_0", "O_18"], [0.0, 0.5, 1.0], world.readings, log=lambda *_: None)
    assert r["specific"] == "S" and r["general"] == "G" and r["own_set"] == "own" and r["body_cosine"] > 0.9
    assert r["output_rows_shared"] == 4 and r["output_rows_new"] == 1
    assert r["c0"]["own"]["cer"] == 0.0 and r["general_cer"]["own"] > 0
    rows = {(x["block"], x["beta"]): x for x in r["rows"]}
    assert list(rows) == [(b, beta) for b in ("C_0", "O_18") for beta in (0.0, 0.5, 1.0)]
    start = fresh(world.S).digest()
    for b in ("C_0", "O_18"):                                                             # beta 0 is S unedited
        assert rows[b, 0.0]["digest"] == start and rows[b, 0.0]["sets"]["own"]["vs_S"]["delta_cer"] == 0
    # C_0 moved all the way: G's block in S, nothing else; two characters misread at the start of every line
    want = fresh(world.S)
    for n in ("C_0.co.weight", "C_0.co.bias"):
        want.set_tensor(n, fresh(world.G).tensors()[n])
    assert rows["C_0", 1.0]["digest"] == want.digest()
    chars = sum(len(t) for t in LINES)
    assert np.isclose(rows["C_0", 1.0]["sets"]["own"]["cer"], 2 * len(LINES) / chars)
    assert np.isclose(rows["C_0", 0.5]["sets"]["own"]["cer"], 1 * len(LINES) / chars)
    # the output cell starts from S again, not from the C_0 cell before it: only G's negative rows are misread
    bad = sum(t.count("a") + t.count(PE) for t in LINES)
    assert np.isclose(rows["O_18", 1.0]["sets"]["other"]["cer"], bad / chars)
    assert rows["O_18", 1.0]["sets"]["own"]["vs_S"]["ci95"][0] > 0
    # S is back to its own weights at the end; G was never edited
    S_used, G_used = FakeSubject.made
    assert S_used.digest() == start and G_used.digest() == fresh(world.G).digest()


def test_exchange_stores_the_readings_it_compared(world):
    X.exchange(world.S, world.G, ["own"], ["C_0"], [1.0], world.readings, log=lambda *_: None)
    assert sorted(p.name for p in (world.readings / "own").iterdir()) == ["C_0-b1.0.jsonl", "G.jsonl", "S.jsonl"]
    rows = [json.loads(l) for l in (world.readings / "own" / "C_0-b1.0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(LINES) and rows[0] == {"key": "own/p0/l0", "hyp": "##" + LINES[0][2:], "ref": LINES[0]}
    s = [json.loads(l) for l in (world.readings / "own" / "S.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(x["hyp"] == x["ref"] for x in s)


def test_unrelated_lineages_are_refused_for_body_blocks(world):
    with pytest.raises(SystemExit, match="not one lineage"):
        X.exchange(world.S, world.U, ["own"], ["C_0"], [1.0], world.readings, log=lambda *_: None)
    r = X.exchange(world.S, world.U, ["own"], ["O_18"], [1.0], world.readings, log=lambda *_: None)   # output rows pair by character
    assert r["body_cosine"] < 0.5 and len(r["rows"]) == 1
    r = X.exchange(world.S, world.U, ["own"], ["C_0"], [1.0], world.readings, allow_unrelated=True, log=lambda *_: None)
    assert len(r["rows"]) == 1
    with pytest.raises(SystemExit, match="not one lineage"):
        X.combine(world.S, world.U, ["own"], [("c", [("C_0", 1.0)])], world.readings, log=lambda *_: None)


def test_combinations_each_start_from_s(world):
    combos = [X.parse_combo("body=C_0:1,L_12:0.5"), X.parse_combo("letters=O_18/letters:1")]
    r = X.combine(world.S, world.G, ["own", "other"], combos, world.readings, log=lambda *_: None)
    assert r["kind"] == "combinations" and [x["combo"] for x in r["rows"]] == ["body", "letters"]
    body, letters = r["rows"]
    S, G = fresh(world.S), fresh(world.G)
    for n in ("C_0.co.weight", "C_0.co.bias"):
        S.set_tensor(n, G.tensors()[n])
    n = "L_12.layer.weight_ih_l0"
    S.set_tensor(n, S.tensors()[n] + 0.5 * (G.tensors()[n] - S.tensors()[n]))
    assert body["digest"] == S.digest() and body["moves"] == [["C_0", 1.0], ["L_12", 0.5]] and "rows_moved" not in body
    # the second combination does not carry the first: only the letters' output rows differ from S
    S = fresh(world.S)
    al = X.aligned_parent_output(G, S)
    for n, v in X.move_target("O_18/letters", {k: v.copy() for k, v in S.tensors().items()}, G.tensors(), al, S, G).items():
        S.set_tensor(n, v)
    assert letters["digest"] == S.digest()
    assert letters["rows_moved"] == {"O_18/letters": ["<blank>", "a", "b"]}
    chars = sum(len(t) for t in LINES)
    assert np.isclose(letters["sets"]["own"]["cer"], sum(t.count("a") for t in LINES) / chars)            # ꝑ kept S's row
    assert FakeSubject.made[0].digest() == fresh(world.S).digest()                                          # S restored


def test_an_unknown_block_in_a_combination_is_an_error(world):
    with pytest.raises(KeyError, match="no block"):
        X.combine(world.S, world.G, ["own"], [("x", [("C_99", 1.0)])], world.readings, log=lambda *_: None)
