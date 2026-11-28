"""wsp.logcheck: the decisions in the committed logs are those the current keep rule gives."""
import json
from pathlib import Path

from wsp.logcheck import check_all, check_run

REPO = Path(__file__).resolve().parent.parent


def test_every_committed_rule_decision_is_re_derived():
    r = check_all(REPO / "runs")
    assert r["runs"] > 100 and r["decisions_judged"] > 300
    assert r["decisions_same"] == r["decisions_judged"]
    assert r["runs_with_problems"] == []


def _log(tmp_path, events):
    d = tmp_path / "run"; d.mkdir()
    (d / "log.jsonl").write_text("".join(json.dumps({"t": i, "budget_used": 0, **e}) + "\n" for i, e in enumerate(events)))
    return d


def test_a_kept_edit_on_a_nan_interval_is_reported(tmp_path):
    nan = float("nan")
    d = _log(tmp_path, [{"kind": "start", "budget": 2, "digest": "d0"},
                        {"kind": "pass", "digest": "d0", "budget_used": 1},
                        {"kind": "edit", "op": "scale"},
                        {"kind": "pass", "digest": "d1", "budget_used": 2},
                        {"kind": "decision", "kept": True, "rule": "met", "min_effect": 0.0,
                         "vs_kept": {"delta_cer": nan, "ci95": [nan, nan]}}])
    r = check_run(d)
    assert r["decisions_judged"] == 1 and r["decisions_same"] == 0 and "the rule now gives False" in r["problems"][0]


def test_work_after_a_freeze_and_a_shifted_baseline_are_reported(tmp_path):
    d = _log(tmp_path, [{"kind": "start", "budget": 1, "digest": "d0"},
                        {"kind": "edit", "op": "scale"},
                        {"kind": "pass", "digest": "d1", "budget_used": 1},
                        {"kind": "freeze"},
                        {"kind": "pass", "digest": "d1", "budget_used": 2}])
    p = " | ".join(check_run(d)["problems"])
    assert "after the freeze" in p and "start digest" in p and "2 passes for a budget of 1" in p
