"""wsp.replay on synthetic sessions: the check says "exact" only if digests, decisions, final digest and
every reading agree, and it records what a replay did otherwise."""
import json
from pathlib import Path

from wsp import replay as R

LOG = [{"kind": "pass", "digest": "d0"}, {"kind": "pass", "digest": "d1"},
       {"kind": "decision", "kept": True, "reason": "better", "rule": "ci"},
       {"kind": "pass", "digest": "d2"}, {"kind": "decision", "kept": False, "reason": "worse", "rule": "ci"}]
READ = {"pass_001": {"a/1": "eins", "a/2": "zwei"}, "pass_002": {"a/1": "eins", "a/2": "zwo"}}

# a "program" that writes what a session leaves behind, from the data below it (no harness, no model)
PROGRAM = '''
import json, pathlib
log, read, final = {log!r}, {read!r}, {final!r}
decisions = json.load(open("replay.json"))["decisions"] if pathlib.Path("replay.json").exists() else None
out = []
k = 0
for e in log:
    if e["kind"] == "decision" and decisions is not None:
        e = dict(e, kept=decisions[k]["kept"]); k += 1
    out.append(e)
pathlib.Path("log.jsonl").write_text("".join(json.dumps(e) + "\\n" for e in out))
pathlib.Path("readings").mkdir(exist_ok=True)
for p, lines in read.items():
    pathlib.Path("readings", p + ".jsonl").write_text("".join(json.dumps({{"key": k, "text": t}}) + "\\n" for k, t in lines.items()))
pathlib.Path("summary.json").write_text(json.dumps({{"final_digest": final}}))
{tail}
'''


def session(root: Path, log=LOG, read=READ, final="d1", program=None, tail="") -> Path:
    """A finished session folder; ``program`` is what its program.py does when run again."""
    src = root / "src"; (src / "readings").mkdir(parents=True)
    (src / "log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    for p, lines in read.items():
        (src / "readings" / f"{p}.jsonl").write_text("".join(json.dumps({"key": k, "text": t}) + "\n" for k, t in lines.items()))
    (src / "summary.json").write_text(json.dumps({"final_digest": final}))
    (src / "session.json").write_text("{}"); (src / "preregistration.md").write_text("rule\n")
    again = program or {}
    (src / "program.py").write_text(PROGRAM.format(log=again.get("log", log), read=again.get("read", read),
                                                   final=again.get("final", final), tail=tail))
    return src


def test_a_faithful_replay_is_exact(tmp_path):
    src = session(tmp_path)
    c = R.replay(src, tmp_path / "out")
    assert c["exact"] and c["error"] is None
    assert c["passes"] == {"original": 3, "replay": 3, "digests_equal": True}
    assert c["decisions"]["original"] == [True, False] == c["decisions"]["replay"]
    assert c["readings"]["passes_compared"] == 2 and c["readings"]["identical"]
    assert json.loads((tmp_path / "out" / "replay_check.json").read_text())["exact"]
    assert (tmp_path / "out" / "preregistration.md").read_text() == "rule\n"


def test_the_original_decisions_are_handed_to_the_replay(tmp_path):
    src = session(tmp_path)
    R.replay(src, tmp_path / "out")
    rj = json.loads((tmp_path / "out" / "replay.json").read_text())
    assert rj["source"] == str(src.resolve())
    assert rj["decisions"] == [{"kept": True, "reason": "better", "rule": "ci"}, {"kept": False, "reason": "worse", "rule": "ci"}]


def test_a_different_reading_is_counted_per_pass(tmp_path):
    other = {"pass_001": {"a/1": "eins", "a/2": "zwei"}, "pass_002": {"a/1": "ains", "a/2": "zwei"}}
    c = R.replay(session(tmp_path, program={"read": other}), tmp_path / "out")
    assert not c["exact"] and not c["readings"]["identical"]
    assert c["readings"]["lines_differing_per_pass"] == {"pass_001": 0, "pass_002": 2}
    assert c["passes"]["digests_equal"] and c["final_digest"]["equal"]      # only the text differs


def test_a_missing_pass_of_readings_is_not_identical(tmp_path):
    c = R.replay(session(tmp_path, program={"read": {"pass_001": READ["pass_001"]}}), tmp_path / "out")
    assert not c["readings"]["identical"] and c["readings"]["lines_differing_per_pass"]["pass_002"] == 2


def test_other_digests_or_final_state_are_not_exact(tmp_path):
    log2 = [dict(e, digest="x") if e.get("digest") == "d2" else e for e in LOG]
    c = R.replay(session(tmp_path / "a", program={"log": log2}), tmp_path / "a" / "out")
    assert not c["passes"]["digests_equal"] and not c["exact"]
    c = R.replay(session(tmp_path / "b", program={"final": "other"}), tmp_path / "b" / "out")
    assert c["final_digest"] == {"original": "d1", "replay": "other", "equal": False} and not c["exact"]


def test_a_program_that_fails_is_recorded_not_raised(tmp_path):
    c = R.replay(session(tmp_path, tail="raise RuntimeError('card busy')"), tmp_path / "out")
    assert not c["exact"] and "card busy" in c["error"]


def test_sys_exit_in_the_program_is_not_an_error(tmp_path):
    c = R.replay(session(tmp_path, tail="raise SystemExit(0)"), tmp_path / "out")
    assert c["error"] is None and c["exact"]


def test_the_output_folder_is_replaced_and_the_working_directory_restored(tmp_path, monkeypatch):
    out = tmp_path / "out"; out.mkdir(); (out / "left-over.txt").write_text("from an earlier replay")
    monkeypatch.chdir(tmp_path)
    R.replay(session(tmp_path), out)
    assert not (out / "left-over.txt").exists()
    assert Path.cwd() == tmp_path


def test_no_readings_at_all_is_not_exact(tmp_path):
    c = R.replay(session(tmp_path, read={}), tmp_path / "out")
    assert c["readings"]["passes_compared"] == 0 and not c["readings"]["identical"] and not c["exact"]
