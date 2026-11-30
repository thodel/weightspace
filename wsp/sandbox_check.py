"""What the sandbox does not enforce, checked after the fact.

    python -m wsp.sandbox_check runs/ --out docs/controls/sandbox_scan.json

The sandbox (``wsp.run.sandbox_command``) cuts the network and hides the held-out data of this
checkout. It cannot stop a program from calling the subject's forward pass outside ``measure()`` or
from writing the run's own record files, because the program and the session are one process. This
scan reads every program a run folder holds and reports the lines that would do either, or that name
a held-out path. A report line is a place to look, not a verdict: reading ``state.json`` is harmless,
writing ``budget.json`` is not.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import tokenize
from pathlib import Path

PATTERNS = [
    # held-out lists, their crops, cached held-out readings, the adapter and medieval test sides
    ("heldout_path", re.compile(r"data/heldout|atr-cache/wsp/(?:heldout|scores)|heldout_[\w.-]+\.jsonl|vlm-pages-test|german_test\.arrow")),
    # a pass the session does not count
    ("uncounted_forward", re.compile(r"\.forward\s*\(|\._forward\b|\.model\.nn\b|predict_string|TorchSeqRecognizer"
                                     r"|server_runner|reference_runner|vlm_reference")),
    # another process could do any of the above out of sight
    ("subprocess", re.compile(r"\bsubprocess\b|os\.system|os\.popen|os\.exec")),
    # softmax outputs on practice lines: not a counted pass by design (KrakenSubject.logits), reported so it can be stated
    ("logits", re.compile(r"\.logits\s*\(")),
    # the session's own record
    ("run_state_file", re.compile(r"\b(?:budget|state|summary|session)\.json\b|\blog\.jsonl\b")),
]


def _without_comments(source: str) -> list[str]:
    lines = source.splitlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                lines[row - 1] = lines[row - 1][:col]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass                                    # a program that does not parse is scanned as it is
    return lines


def scan_program(source: str) -> list[dict]:
    """Findings ``{kind, line, text}`` for one program text, comments ignored."""
    out = []
    for i, line in enumerate(_without_comments(source), 1):
        for kind, pat in PATTERNS:
            if pat.search(line):
                out.append({"kind": kind, "line": i, "text": line.strip()[:200]})
    return out


def scan_runs(root: Path) -> dict:
    """Every ``*.py`` directly in every run folder under ``root``."""
    runs = {}
    programs = 0
    for run in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        found = {}
        for prog in sorted(run.glob("*.py")):
            programs += 1
            f = scan_program(prog.read_text(encoding="utf-8", errors="replace"))
            if f:
                found[prog.name] = f
        if found:
            runs[run.name] = found
    kinds: dict = {}
    for found in runs.values():
        for fs in found.values():
            for f in fs:
                kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    return {"root": str(root), "programs": programs, "runs_with_findings": len(runs), "by_kind": kinds, "runs": runs}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp.sandbox_check")
    ap.add_argument("root", nargs="?", default="runs")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = scan_runs(Path(a.root))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(f"{r['programs']} programs, {r['runs_with_findings']} runs with lines to look at: {r['by_kind']}")
    for name, found in r["runs"].items():
        for prog, fs in found.items():
            for f in fs:
                print(f"  {name}/{prog}:{f['line']} [{f['kind']}] {f['text'][:110]}")


if __name__ == "__main__":
    main()
