"""Guards the protocol describes and the harness must enforce (docs/AUDIT_2026-11-14.md, group B).

Each test failed before the fix it names."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from wsp import audit, data, run
from wsp.metrics import bootstrap_delta, page_of
from wsp.session import Session, SessionClosed, keep_rule, reopen
from wsp.subject import ArraySubject

REFS = ["ein kurzer satz", "noch ein satz", "und das dritte"]


def toy_forward(tensors, practice):
    return [i["text"].replace("a", "o") if tensors["gain"][0] < 1.0 else i["text"] for i in practice]


def practice():
    return [{"key": f"l{i}", "text": r} for i, r in enumerate(REFS)]


def make(tmp_path, budget=4, gain=0.5, cls=Session, **kw):
    subj = ArraySubject({"gain": np.array([gain]), "w": np.zeros((2, 2))}, forward=toy_forward)
    subj.save = lambda path: (path.write_text("toy"), path)[1]
    return subj, cls(subj, practice(), tmp_path / "run", budget=budget, **kw)


def events(tmp_path, name="run"):
    return [json.loads(l) for l in (tmp_path / name / "log.jsonl").read_text().splitlines()]


# -- B1: the keep rule and intervals that are not numbers ------------------------------------------

def test_keep_rule_refuses_an_interval_that_is_not_a_number():
    nan = float("nan")
    assert keep_rule({"ci95": [nan, nan], "delta_cer": nan}, 0.0) == (False, "interval is not a number")
    assert keep_rule({"ci95": [-0.2, -0.1], "delta_cer": nan}, 0.0)[0] is False
    assert keep_rule({"ci95": [-0.2, -0.1], "delta_cer": -0.15, "rule_lines": 0}, 0.0)[0] is False
    assert keep_rule({"ci95": [-0.2, -0.1], "delta_cer": -0.15}, 0.0) == (True, "")
    assert keep_rule({"ci95": [-0.2, -0.1], "delta_cer": -0.15}, 0.15)[0] is False


def test_a_donor_that_saw_every_line_cannot_be_judged(tmp_path):
    """PROTOCOL §2.7: where the unseen part is empty the edit is not tried. Before the fix the pass ran,
    the interval was NaN and the edit was kept as 'rule met'."""
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.edit("scale", ["gain"], factor=2.0)
    with pytest.raises(ValueError, match="no practice line"):
        s.measure("all seen", rule_mask=[False, False, False])
    assert s.budget_left == 3                      # refused before the pass
    assert s.keep("should not stand") is False
    assert subj.tensors()["gain"][0] == 0.5


def test_bootstrap_refuses_zero_reference_characters():
    with pytest.raises(ValueError):
        bootstrap_delta([], [])
    with pytest.raises(ValueError):
        bootstrap_delta([(0, 0), (0, 0)], [(1, 0), (0, 0)], resamples=50)


def test_a_practice_set_needs_unique_keys_and_text(tmp_path):
    subj = ArraySubject({"gain": np.array([0.5])}, forward=toy_forward)
    with pytest.raises(ValueError, match="duplicate"):
        Session(subj, [{"key": "a", "text": "x"}, {"key": "a", "text": "y"}], tmp_path / "d")
    with pytest.raises(ValueError, match="reference"):
        Session(subj, [{"key": "a", "text": ""}], tmp_path / "e")


# -- B2: freeze is persistent, held-out reads are never forgotten -----------------------------------

def test_a_frozen_run_stays_frozen_across_processes(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.freeze()
    with pytest.raises(SessionClosed):
        Session(subj, practice(), tmp_path / "run", budget=4)
    assert [e["kind"] for e in events(tmp_path)][-1] == "freeze"      # the refused open logged nothing


def test_reopen_is_explicit_and_recorded_as_a_deviation(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.freeze()
    with pytest.raises(ValueError):
        reopen(tmp_path / "run", "")
    reopen(tmp_path / "run", "freeze was called by mistake")
    again = Session(subj, practice(), tmp_path / "run", budget=4)
    summary = again.freeze()
    assert any("reopened" in d and "by mistake" in d for d in summary["deviations"])


def test_a_second_freeze_cannot_clear_the_heldout_record(tmp_path):
    subj, s = make(tmp_path, cls=run.RunSession)
    (tmp_path / "run" / "session.json").write_text(json.dumps({"subject": "toy", "name": "run", "deviations": []}))
    s.measure("baseline")
    s.freeze()
    first = run.record_heldout(tmp_path / "run", "setA", {"set": "setA", "set_sha256": "abc", "lines": 3,
                                                          "metrics": {"cer": 0.1}, "final_digest": "d1"})
    assert first is True
    ev = events(tmp_path)[-1]
    assert ev["kind"] == "heldout" and ev["set"] == "setA" and ev["repeat"] is False and ev["set_sha256"] == "abc"
    reopen(tmp_path / "run", "one more edit")
    subj2, s2 = make(tmp_path, cls=run.RunSession)
    summary = s2.freeze()
    assert summary["heldout"] is None
    assert summary["heldout_before_reopen"][0]["heldout"]["metrics"]["cer"] == 0.1
    assert [r["set"] for r in summary["heldout_reads"]] == ["setA"]
    # the next read of the same set is a repeat, not a result
    assert run.record_heldout(tmp_path / "run", "setA", {"set": "setA", "metrics": {"cer": 0.05}}) is False
    final = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert final["heldout"] is None and len(final["heldout_repeats"]) == 1
    assert any("second held-out evaluation on setA" in d for d in final["deviations"])
    assert [r["repeat"] for r in final["heldout_reads"]] == [False, True]


def test_heldout_once_per_set_as_before(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.freeze()
    d = tmp_path / "run"
    assert run.record_heldout(d, "a", {"set": "a", "metrics": {"cer": 0.1}}) is True
    assert run.record_heldout(d, "b", {"set": "b", "metrics": {"cer": 0.2}}) is True
    assert run.record_heldout(d, "a", {"set": "a", "metrics": {"cer": 0.3}}) is False
    sm = json.loads((d / "summary.json").read_text())
    assert sm["heldout"]["set"] == "a" and sm["heldout"]["metrics"]["cer"] == 0.1      # the first set stays the headline
    assert set(sm["heldout_by_set"]) == {"a", "b"} and len(sm["heldout_repeats"]) == 1


def test_heldout_needs_a_frozen_run(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    with pytest.raises(RuntimeError, match="freeze"):
        run.record_heldout(tmp_path / "run", "a", {"set": "a"})


# -- B4: the baseline is the start state -------------------------------------------------------------

def test_the_first_pass_is_refused_while_an_edit_is_pending(tmp_path):
    subj, s = make(tmp_path)
    s.edit("scale", ["gain"], factor=2.0)
    with pytest.raises(RuntimeError, match="baseline"):
        s.measure("would become the baseline")
    assert s.budget_left == 4
    s.revert("first the baseline")
    assert s.measure("baseline").cer > 0


def test_the_first_pass_is_refused_on_weights_changed_outside_an_edit(tmp_path):
    subj, s = make(tmp_path)
    subj.set_tensor("gain", np.array([2.0]))
    with pytest.raises(RuntimeError, match="start digest"):
        s.measure("baseline")
    assert s.budget_left == 4


# -- B5, B6, B12: edit and measure are all-or-nothing -------------------------------------------------

def test_a_pass_that_cannot_be_judged_does_not_reuse_the_previous_interval(tmp_path):
    """Before the fix a wrong rule_mask raised after the pass was spent and marked as measured; the
    interval of the *previous* edit then decided the keep."""
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.edit("scale", ["gain"], factor=2.0)
    s.measure("good")
    assert s.keep("cer fell") is True
    s.edit("scale", ["w"], factor=2.0)             # changes nothing
    with pytest.raises(ValueError):
        s.measure("bad mask", rule_mask=[True])
    assert s.budget_left == 2                      # refused before the pass
    assert s.keep("stale interval") is False


def test_a_pass_that_fails_after_the_forward_is_counted_and_logged(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.edit("scale", ["w"], factor=2.0)
    whole = subj._forward
    subj._forward = lambda t, p: whole(t, p)[:-1]  # one reading short
    with pytest.raises(ValueError):
        s.measure("short")
    assert s.budget_left == 2                      # the forward ran: a partial pass is a pass (PROTOCOL §1)
    ev = events(tmp_path)[-1]
    assert ev["kind"] == "pass_failed" and ev["budget_used"] == 2
    assert s.keep_allowed() == (False, "no pass since the edit")


def test_an_edit_that_fails_part_way_is_undone_and_logged(tmp_path):
    t = {"a": np.zeros((2, 3)), "b": np.zeros(4)}
    subj = ArraySubject(t, forward=lambda ten, items: ["x" for _ in items])
    s = Session(subj, [{"key": "k", "text": "x"}], tmp_path / "run", budget=3)
    d0 = subj.digest()
    with pytest.raises(ValueError):
        s.edit("transplant", ["a", "b"], per_tensor={"a": {"donor": np.ones((2, 3))}, "b": {"donor": np.ones(5)}})
    assert subj.digest() == d0
    assert events(tmp_path)[-1]["kind"] == "edit_failed"
    s.edit("transplant", ["a"], donor=np.ones((2, 3)))        # no edit is left pending
    s.revert("test")
    assert subj.digest() == d0


def test_nothing_happens_after_freeze(tmp_path):
    subj, s = make(tmp_path)
    s.measure("baseline")
    s.freeze()
    d0, calls = subj.digest(), []
    whole = subj._forward
    subj._forward = lambda t, p: calls.append(1) or whole(t, p)
    with pytest.raises(SessionClosed):
        s.edit("scale", ["gain"], factor=2.0)
    assert subj.digest() == d0
    with pytest.raises(SessionClosed):
        s.measure("after freeze")
    assert not calls and s.budget_left == 3


def test_hypothesis_ids_are_positions_in_the_log_across_processes(tmp_path):
    subj, s = make(tmp_path)
    h1 = s.hypothesis("first", "down")
    again = Session(subj, practice(), tmp_path / "run", budget=4)
    h2 = again.hypothesis("second", "down")
    ev = events(tmp_path)
    assert h1 != h2 and ev[h1]["text"] == "first" and ev[h2]["text"] == "second"


def test_kraken_set_tensor_validates_before_it_stores():
    torch = pytest.importorskip("torch")
    from wsp.kraken_subject import KrakenSubject
    k = KrakenSubject.__new__(KrakenSubject)
    k._torch = torch
    k.model = type("M", (), {"nn": torch.nn.Linear(3, 2)})()
    k._state = {n: v.detach().numpy().copy() for n, v in k.model.nn.state_dict().items()}
    k._recognizer = None
    before = k._state["weight"].copy()
    with pytest.raises(ValueError):
        k.set_tensor("weight", np.zeros((5, 3)))
    assert k._state["weight"].shape == (2, 3) and (k._state["weight"] == before).all()
    with pytest.raises(KeyError):
        k.set_tensor("nope", np.zeros(2))
    assert "nope" not in k._state


# -- B9: a budget-0 edit is persisted -----------------------------------------------------------------

def test_an_unmeasured_keep_is_persisted(tmp_path):
    saved = []
    subj, s = make(tmp_path, budget=0, cls=run.RunSession)
    subj.save = lambda path: saved.append(path.name) or path
    s.edit("scale", ["gain"], factor=2.0)
    s.keep_unmeasured("blind")
    assert saved == ["current.mlmodel"]


# -- B13: the practice list is the registered one -------------------------------------------------------

def test_open_session_checks_the_practice_hash(tmp_path, monkeypatch):
    prac = tmp_path / "p.jsonl"
    prac.write_text("".join(json.dumps(r) + "\n" for r in practice()))
    subj = ArraySubject({"gain": np.array([0.5])}, forward=toy_forward)
    monkeypatch.setattr(run, "_subject", lambda *a, **k: subj)
    d = tmp_path / "run"; d.mkdir()
    meta = {"subject": "toy", "subject_digest": subj.digest(), "practice": str(prac), "practice_sha256": data.sha256_file(prac),
            "budget": 2, "seed": 1}
    (d / "session.json").write_text(json.dumps(meta))
    run.open_session(d)
    prac.write_text(prac.read_text().replace("kurzer", "langer"))
    with pytest.raises(RuntimeError, match="practice"):
        run.open_session(d)


def test_rslora_adapter_is_refused(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    from wsp.lora_subject import LoraSubject
    m = "base_model.model.layers.0.mlp.down_proj"
    st.save_file({f"{m}.lora_A.weight": np.ones((2, 3), np.float32), f"{m}.lora_B.weight": np.ones((4, 2), np.float32)},
                 str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2, "use_rslora": True}))
    with pytest.raises(ValueError, match="rsLoRA"):
        LoraSubject(tmp_path)


# -- B3: the sandbox ------------------------------------------------------------------------------------

def test_the_sandbox_hides_heldout_data(tmp_path, monkeypatch):
    if not run._hide_works():
        pytest.skip("no user + mount namespace on this machine")
    held = tmp_path / "heldout"; held.mkdir(); (held / "secret.jsonl").write_text("x")
    open_dir = tmp_path / "practice"; open_dir.mkdir(); (open_dir / "p.jsonl").write_text("y")
    rd = tmp_path / "run"; rd.mkdir()
    (rd / "program.py").write_text(
        "import os, json\n"
        f"json.dump({{'held': os.listdir({str(held)!r}), 'open': os.listdir({str(open_dir)!r}), 'uid': os.getuid()}}, open('out.json', 'w'))\n")
    monkeypatch.setattr(run, "hidden_paths", lambda practice=None: [held, tmp_path / "does-not-exist"])
    monkeypatch.setattr(run, "_venv_python", lambda: shutil.which("python3"))
    cmd = run.sandbox_command(rd)
    r = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads((rd / "out.json").read_text())
    import os
    assert out == {"held": [], "open": ["p.jsonl"], "uid": os.getuid()}
    assert (held / "secret.jsonl").read_text() == "x"            # hidden in the sandbox only


def test_crops_a_practice_set_reads_stay_visible(tmp_path, monkeypatch):
    """blb-val-300 is cut from the crop folder of blb-eval: hiding that folder would break its own passes."""
    crops = tmp_path / "crops"
    for name in ("blb-eval", "bern-eval"):
        (crops / name).mkdir(parents=True)
    monkeypatch.setattr(run, "HELDOUT_CROPS", crops)
    prac = tmp_path / "blb-val.jsonl"
    prac.write_text(json.dumps({"key": "a", "text": "x", "image": str(crops / "blb-eval" / "a.png")}) + "\n")
    assert crops / "bern-eval" in run.hidden_paths(prac) and crops / "blb-eval" not in run.hidden_paths(prac)
    assert crops / "blb-eval" in run.hidden_paths() and run.HELDOUT in run.hidden_paths(prac)


def test_program_scan_finds_heldout_paths_and_uncounted_forwards(tmp_path):
    from wsp.sandbox_check import scan_program
    clean = "from wsp.run import open_session\ns = open_session('.')\ns.measure('C0')\ns.freeze()\n"
    assert scan_program(clean) == []
    bad = ("s = open_session('.')\nrows = open('../../data/heldout/bern-eval.jsonl').read()\n"
           "p = s.subject.forward(s.practice)\nopen('budget.json', 'w').write('{}')\n# data/heldout in a comment\n")
    kinds = sorted(f["kind"] for f in scan_program(bad))
    assert kinds == ["heldout_path", "run_state_file", "uncounted_forward"]


# -- B7, B8: the overlap audit ----------------------------------------------------------------------------

def _write(tmp_path, name, rows):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _job(tmp_path, pages):
    job = tmp_path / "job"; (job / "data" / "pages").mkdir(parents=True)
    names = []
    for doc, nr in pages:
        f = job / "data" / "pages" / f"{doc}_{nr}.xml"
        f.write_text(f'<PcGts><TranskribusMetadata docId="{doc}" pageId="1" pageNr="{nr}"/></PcGts>')
        names.append(f.name)
    (job / "data" / "pages_train.lst").write_text("\n".join(names))
    return job


def test_validation_audit_compares_page_numbers_not_spellings(tmp_path):
    """`p0008` in a key and pageNr `8` in the PAGE file are the same page; before the fix they never matched."""
    job = _job(tmp_path, [("13922499", 8), ("13922499", 9)])
    hit = _write(tmp_path, "hit", [{"key": "A_train/p0008/l1", "doc": "13922499", "text": "x"}])
    r = audit.audit_validation(hit, None, job, "page")
    assert not r["clean"] and r["findings"][0]["kind"] == "practice_unit_in_training_pages"
    ok = _write(tmp_path, "ok", [{"key": "A_train/p0010/l1", "doc": "13922499", "text": "x"}])
    assert audit.audit_validation(ok, None, job, "page")["clean"]


def test_audit_fails_closed_without_its_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BLB_EXPORT", tmp_path / "missing-export.json")
    monkeypatch.setattr(audit, "HELDOUT_CONFIG", tmp_path / "missing-config.json")
    ids = audit.heldout_identities()
    assert len(ids["missing"]) == 2
    p = _write(tmp_path, "prac", [{"key": "a", "doc": "K1", "text": "x"}])
    r = audit.audit_set(p, ids)
    assert not r["clean"] and r["findings"][0]["kind"] == "identity_source_missing"
    assert not audit.audit_heldout(p, [], ids)["clean"]
    empty = tmp_path / "nojob"; (empty / "data").mkdir(parents=True)
    r = audit.audit_validation(p, None, empty, "object")
    assert not r["clean"] and r["findings"][0]["kind"] == "no_training_pages_found"


def test_audit_reports_duplicate_lines(tmp_path):
    ids = {"blb_eval_objects": {}, "hertwig": {}, "medieval": {}}
    rows = [{"key": "P_test/p1/l1", "doc": "1", "text": "x", "image_sha256": "aa"},
            {"key": "P_test/p1/l1", "doc": "2", "text": "x", "image_sha256": "aa"},
            {"key": "P_test/p1/l2", "doc": "1", "text": "y", "image_sha256": "bb"}]
    r = audit.audit_heldout(_write(tmp_path, "dup", rows), [], ids)
    kinds = {f["kind"]: f for f in r["findings"]}
    assert kinds["duplicate_keys"]["n"] == 1 and not r["clean"]
    assert audit.duplicates(rows[::2]) == []
    twins = [{"key": "a", "text": "x", "image_sha256": "aa"}, {"key": "b", "text": "x", "image_sha256": "aa"}]
    assert audit.duplicates(twins)[0]["kind"] == "duplicate_images"


# -- B10: building a line list ---------------------------------------------------------------------------

class FakeSource:
    def __init__(self, cands, tag="v1"):
        self.cands, self.tag = cands, tag

    def candidates(self):
        return list(self.cands)

    def image(self, c):
        from PIL import Image
        return Image.new("L", (8, 4), color=len(c.text))

    def describe(self):
        return {"kind": "fake", "sha256": self.tag}


def _cand(key, text="abc"):
    return data.Candidate(key=key, text=text, doc="d", page="p", line_id=key, index=None)


def test_sample_lines_refuses_duplicate_keys(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    src = FakeSource([_cand("p/1/a"), _cand("p/1/b"), _cand("p/1/a")])
    monkeypatch.setattr(data, "open_source", lambda spec: src)
    kw = dict(list_root=tmp_path / "lists", image_root=tmp_path / "img")
    with pytest.raises(ValueError, match="duplicate"):
        data.sample_lines("fake:x", 0, 1, "s", **kw)
    lst = data.sample_lines("fake:x", 0, 1, "s", dedupe=True, **kw)
    assert [r["key"] for r in data.load(lst)] == ["p/1/a", "p/1/b"]
    assert json.loads(lst.with_suffix(".meta.json").read_text())["duplicates_dropped"] == 1
    # the same key with another text is not a duplicate that can be dropped
    src.cands = [_cand("p/1/a"), _cand("p/1/a", text="other")]
    with pytest.raises(ValueError, match="different text"):
        data.sample_lines("fake:x", 0, 1, "s2", dedupe=True, **kw)
    # two keys that sanitise to one crop file
    src.cands = [_cand("p/1/a b"), _cand("p/1/a_b")]
    with pytest.raises(ValueError, match="same crop file"):
        data.sample_lines("fake:x", 0, 1, "s3", **kw)


def test_sample_lines_does_not_reuse_crops_of_another_source(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    src = FakeSource([_cand("p/1/a")], tag="v1")
    monkeypatch.setattr(data, "open_source", lambda spec: src)
    kw = dict(list_root=tmp_path / "lists", image_root=tmp_path / "img")
    data.sample_lines("fake:x", 0, 1, "s", **kw)
    data.sample_lines("fake:x", 0, 1, "s", **kw)                 # same source: the cache is reused
    src.tag = "v2"
    with pytest.raises(ValueError, match="another source"):
        data.sample_lines("fake:x", 0, 1, "s", **kw)
    data.sample_lines("fake:x", 0, 1, "s", refresh=True, **kw)


# -- B11: what a cluster is --------------------------------------------------------------------------------

def test_page_of_federal_minutes_is_the_source_document():
    a = page_of("TEST_federal_minutes/0001_page_367940_line_r1l33_docId_17237/r1_l1")
    b = page_of("TEST_federal_minutes/0002_page_367941_line_r1l34_docId_17237/r1_l1")
    c = page_of("TEST_federal_minutes/0003_page_367942_line_r1l1_docId_5151/r1_l1")
    assert a == b != c
    assert page_of("lassberg_eval/K2911-14_0001/r1l1") == "lassberg_eval/K2911-14_0001"      # unchanged
    assert page_of("german_val:1587") == "german_val:1587"


def test_cluster_interval_says_when_it_is_not_a_page_interval():
    before = [(2, 10)] * 12; after = [(1, 10)] * 12
    one_per_line = bootstrap_delta(before, after, resamples=50, clusters=list(range(12)))
    assert one_per_line["clusters"] == 12 and "one cluster per line" in one_per_line["cluster_warning"]
    few = bootstrap_delta(before, after, resamples=50, clusters=[0, 1, 2] * 4)
    assert "fewer than" in few["cluster_warning"]
    many = bootstrap_delta(before, after, resamples=50, clusters=[i // 1 % 11 for i in range(12)])
    assert "cluster_warning" not in many


def test_sparse_diff_sees_a_sign_change_of_zero():
    from wsp import diff
    d = diff.sparse_diff({"w": np.array([0.0, 1.0], np.float32)}, {"w": np.array([-0.0, 1.0], np.float32)})
    assert d["w"]["index"] == [0]


# -- merged with the TrOCR track (stages 3 and 4): the page-clustered rule, logged refusals, the file allow-list --

def test_keep_rule_reads_the_page_clustered_interval_when_asked():
    vs = {"delta_cer": -0.02, "ci95": [-0.03, -0.01], "ci95_cluster": [-0.05, 0.004], "lines": 300}
    assert keep_rule(vs) == (True, "")
    assert keep_rule(vs, cluster=True) == (False, "interval contains 0")
    vs["ci95_cluster"] = [-0.05, -0.002]
    assert keep_rule(vs, cluster=True) == (True, "")
    assert keep_rule({**vs, "ci95_cluster": [float("nan"), float("nan")]}, cluster=True) == (False, "interval is not a number")
    # a pass that logged no clustered interval cannot be judged by the clustered rule
    assert keep_rule({"delta_cer": -0.02, "ci95": [-0.03, -0.01]}, cluster=True) == (False, "no page-clustered interval")


def test_a_cluster_rule_session_logs_and_judges_the_clustered_interval(tmp_path):
    subj = ArraySubject({"gain": np.array([0.5]), "w": np.zeros((2, 2))}, forward=toy_forward)
    practice = [{"key": f"proj/p{i // 2}/l{i}", "text": r} for i, r in enumerate(REFS * 4)]
    s = Session(subj, practice, tmp_path / "run", budget=3, cluster_rule=True)
    s.measure("C0")
    s.edit("scale", ["gain"], factor=2.0)
    s.measure("after", rule_mask=[i % 2 == 0 for i in range(len(practice))])
    assert s._vs_kept["clusters"] == 6 and s._vs_kept["rule_lines"] == 6 and s._vs_kept["ci95_cluster"][1] < 0
    assert s.keep("cer fell") is True
    assert s.freeze()["keep_rule"]["interval"] == "page-clustered"
    from wsp.logcheck import check_run
    (tmp_path / "run" / "session.json").write_text(json.dumps({"cluster_rule": True}))
    r = check_run(tmp_path / "run")
    assert r["decisions_judged"] == r["decisions_same"] == 1 and not r["problems"]


def test_logcheck_judges_a_cluster_rule_run_by_the_clustered_interval(tmp_path):
    """A keep whose line-level interval excludes 0 but whose page-level one does not is a breach in a
    cluster-rule run, and none in a line-rule run."""
    from wsp.logcheck import check_run
    rd = tmp_path / "run"; rd.mkdir()
    vs = {"delta_cer": -0.02, "ci95": [-0.03, -0.01], "ci95_cluster": [-0.05, 0.004], "lines": 300}
    ev = [{"t": 1, "kind": "start", "budget": 3, "digest": "d0"},
          {"t": 2, "kind": "pass", "budget_used": 1, "digest": "d0"},
          {"t": 3, "kind": "edit", "digest": "d1"},
          {"t": 4, "kind": "pass", "budget_used": 2, "digest": "d1", "vs_kept": vs},
          {"t": 5, "kind": "decision", "kept": True, "reason": "", "rule": "met", "vs_kept": vs, "min_effect": 0.0}]
    (rd / "log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    assert not check_run(rd)["problems"]
    (rd / "session.json").write_text(json.dumps({"cluster_rule": True}))
    assert len(check_run(rd)["problems"]) == 1


def test_keep_and_revert_with_nothing_pending_are_logged_refusals(tmp_path):
    subj, s = make(tmp_path)
    s.measure("C0")
    assert s.keep("nothing to keep") is False
    s.revert("nothing to revert")
    kinds = [json.loads(l)["kind"] for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert kinds == ["start", "pass", "refusal", "refusal"]
    s.freeze()
    with pytest.raises(SessionClosed):
        s.revert("after the freeze")


def test_sandbox_command_of_a_trocr_session_keeps_its_interpreter_card_and_allow_list(tmp_path, monkeypatch):
    import shlex
    rd = tmp_path / "run"; rd.mkdir()
    (rd / "session.json").write_text(json.dumps({"engine": "trocr", "python": "/opt/trocr venv/bin/python", "device": "cuda:0",
                                                 "tmpdir": str(tmp_path / "tmp")}))
    (rd / "landlock.json").write_text(json.dumps({"read": ["/usr"], "write": [str(rd)]}))
    for hide in (True, False):
        monkeypatch.setattr(run, "_hide_works", lambda hide=hide: hide)
        monkeypatch.setattr(run, "_unshare_works", lambda: True)
        monkeypatch.setattr(run, "hidden_paths", lambda practice=None: [tmp_path])
        words = shlex.split(run.sandbox_command(rd).split(" && ", 1)[1])
        assert "/opt/trocr venv/bin/python" in words and "CUDA_VISIBLE_DEVICES=0" in words and "WSP_CARD_GATE=outside" in words
        assert f"TMPDIR={tmp_path / 'tmp'}" in words
        assert "landlock.restrict(" in words[-1] and words[-1].index("landlock.restrict(") < words[-1].index("runpy.run_path(")
        assert ("-Urnm" in words) is hide and ("-Un" in words) is (not hide)


def test_the_file_allow_list_works_inside_the_hiding_sandbox(tmp_path, monkeypatch):
    """Both layers at once: the held-out folder is empty (mount namespace) and a file outside the
    allow-list cannot be opened (Landlock), while the run folder stays writable."""
    from wsp import landlock
    if not run._hide_works() or landlock.abi_version() < 1:
        pytest.skip("needs an unprivileged mount namespace and Landlock")
    import shlex
    import sys
    from pathlib import Path
    rd = tmp_path / "run"; rd.mkdir()
    held = tmp_path / "held"; held.mkdir(); (held / "secret.jsonl").write_text("x")
    other = tmp_path / "other"; other.mkdir(); (other / "donor.safetensors").write_text("w")
    # the command starts the interpreter with -I (no user site); where numpy is installed there, a wrapper names its folder
    site = str(Path(np.__file__).parent.parent)
    bin_dir = tmp_path / "bin"; bin_dir.mkdir()
    py = bin_dir / "python"
    py.write_text(f'#!/bin/sh\n[ "$1" = -I ] && shift\nPYTHONPATH={shlex.quote(site)} exec {shlex.quote(sys.executable)} "$@"\n')
    py.chmod(0o755)
    (rd / "session.json").write_text(json.dumps({"engine": "trocr", "python": str(py), "device": "cpu", "tmpdir": str(tmp_path / "tmp")}))
    (rd / "landlock.json").write_text(json.dumps({
        "read": landlock.SYSTEM_READ + [sys.prefix, sys.base_prefix, site, str(bin_dir), str(run.REPO / "wsp"), str(held)],
        "write": landlock.SYSTEM_WRITE + [str(rd)]}))
    (rd / "program.py").write_text(
        "import json, os\n"
        "def can(p):\n"
        "    try:\n"
        "        open(p).read(1); return True\n"
        "    except OSError:\n"
        "        return False\n"
        f"json.dump({{'held': os.listdir({str(held)!r}), 'donor': can({str(other / 'donor.safetensors')!r})}}, open('out.json', 'w'))\n")
    monkeypatch.setattr(run, "hidden_paths", lambda practice=None: [held])
    r = subprocess.run(["sh", "-c", run.sandbox_command(rd)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads((rd / "out.json").read_text()) == {"held": [], "donor": False}
