"""Re-derive every logged decision of every committed run from its own log, with the current rule.

    python -m wsp.logcheck runs/ --out docs/controls/logcheck.json

A change to the harness must leave earlier decisions as they were. The weights are not in the
repository, so this is not ``wsp.replay`` (which runs a session again where the models are); it reads
``log.jsonl`` only and checks, for each run:

- every decision taken by the keep rule (``rule: met`` or ``refused``) is the decision
  ``wsp.session.keep_rule`` gives today for the interval, ``min_effect`` and cap counts the log holds
  (the page-clustered interval where ``session.json`` says ``cluster_rule``);
- no pass beyond the budget; the pass count equals the last ``budget_used``;
- no edit, pass or decision after the last freeze (unless a ``reopen`` is logged);
- the first pass was read on the start digest (the baseline is the start state);
- a held-out score in ``summary.json`` belongs to the final digest and was written after the freeze.

``record_gaps`` lists what a record cannot show (no held-out event in the log, a digest of another
scheme); these are limits of the older records, not breaches.

Decisions with another ``rule`` (replayed, unmeasured, the rule before 06.11.2026) and plain reverts
are counted, not judged.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from wsp.session import keep_rule


def _ts(when) -> float | None:
    try:
        return datetime.fromisoformat(when).timestamp()
    except (TypeError, ValueError):
        return None


def check_run(run: Path) -> dict:
    ev = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((run / "session.json").read_text()) if (run / "session.json").exists() else {}
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    unit = meta.get("unit", "line")
    cluster = bool(meta.get("cluster_rule"))          # TrOCR track: the rule read the page-clustered interval
    problems: list[str] = []
    gaps: list[str] = []                  # what the record cannot show; not a breach of the protocol
    judged = same = other = 0
    budget = next((e.get("budget") for e in ev if e["kind"] == "start"), None)
    start_digest = next((e.get("digest") for e in ev if e["kind"] == "start"), None)
    passes = [e for e in ev if e["kind"] == "pass"]
    kept_at_cap = last_at_cap = None
    measured = False                      # a pass since the last edit
    frozen_at = None
    for i, e in enumerate(ev):
        k = e["kind"]
        if k == "freeze":
            frozen_at = i
        elif k == "reopen":
            frozen_at = None
        elif k in ("edit", "pass", "decision") and frozen_at is not None:
            problems.append(f"event {i} ({k}) after the freeze at event {frozen_at}")
        if k == "edit":
            measured = False
        elif k == "pass":
            measured = True
            if "page" in e:
                last_at_cap = e["page"].get("at_cap")
                if kept_at_cap is None:
                    kept_at_cap = last_at_cap
        elif k == "decision":
            rule = e.get("rule")
            if rule in ("met", "refused"):
                judged += 1
                ok, why = keep_rule(e.get("vs_kept") if measured else None, e.get("min_effect", 0.0), unit,
                                    last_at_cap, kept_at_cap, cluster=cluster)
                if ok == bool(e["kept"]):
                    same += 1
                else:
                    problems.append(f"event {i}: logged kept={e['kept']} ({e.get('reason')!r}), the rule now gives {ok} ({why!r})")
            else:
                other += 1
            if e["kept"] and unit == "page":
                kept_at_cap = last_at_cap
    if budget is not None and len(passes) > budget:
        problems.append(f"{len(passes)} passes for a budget of {budget}")
    if passes and passes[-1].get("budget_used") != len(passes):
        problems.append(f"{len(passes)} pass events but budget_used {passes[-1].get('budget_used')}")
    if passes and start_digest and passes[0].get("digest") != start_digest:
        problems.append("the first pass was not read on the start digest")
    freezes = [e for e in ev if e["kind"] == "freeze"]
    h = summary.get("heldout")
    if h:
        if not freezes:
            problems.append("held-out score without a freeze in the log")
        else:
            t = _ts(h.get("when"))
            if t is not None and t < freezes[0]["t"]:
                problems.append("held-out score dated before the first freeze")
        fd = h.get("final_digest")
        if fd and summary.get("final_digest") and fd != summary["final_digest"]:
            # adapter records before 14.11.2026 hash the held-out state by another scheme than final_digest
            (gaps if unit == "page" else problems).append("held-out score carries another digest than final_digest")
        if not any(e["kind"] == "heldout" for e in ev):
            gaps.append("no held-out event in the log (written by a harness that did not log the read)")
    return {"run": run.name, "events": len(ev), "passes": len(passes), "budget": budget,
            "decisions_judged": judged, "decisions_same": same, "decisions_not_judged": other,
            "frozen": bool(freezes), "heldout": bool(h), "problems": problems, "record_gaps": gaps}


def check_all(root: Path) -> dict:
    runs = [check_run(r) for r in sorted(Path(root).iterdir()) if (r / "log.jsonl").exists()]
    return {"root": str(root), "runs": len(runs),
            "decisions_judged": sum(r["decisions_judged"] for r in runs),
            "decisions_same": sum(r["decisions_same"] for r in runs),
            "decisions_not_judged": sum(r["decisions_not_judged"] for r in runs),
            "runs_with_problems": [r["run"] for r in runs if r["problems"]],
            "runs_with_record_gaps": sum(1 for r in runs if r["record_gaps"]), "per_run": runs}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp.logcheck")
    ap.add_argument("root", nargs="?", default="runs")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = check_all(Path(a.root))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
    print(f"{r['runs']} runs with a log; {r['decisions_same']} of {r['decisions_judged']} rule decisions re-derived "
          f"({r['decisions_not_judged']} not judged: reverts, replays, unmeasured, earlier rule); "
          f"{r['runs_with_record_gaps']} runs with record gaps")
    for run in r["per_run"]:
        for p in run["problems"]:
            print(f"  {run['run']}: {p}")
    raise SystemExit(1 if r["runs_with_problems"] else 0)


if __name__ == "__main__":
    main()
