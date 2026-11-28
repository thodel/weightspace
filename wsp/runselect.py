"""Which run folder fills which cell of an aggregated table.

The aggregators used to take ``sorted(glob)[-1]``. Run names start with the date, so the last match is
the newest run, and since 11.11.2026 a rerun with another programmer (``-f1-``) matches the globs of
the first generation: a rerun of ``scripts/aggregate_planted.py`` would have replaced the 28 Sonnet
cells of CONTROLS §2 with the Fable runs without a word (docs/AUDIT_2026-11-14.md, C1).

``pick`` returns the run a cell is pinned to in ``docs/controls/planted_runs.json``. A cell that is not
pinned must match exactly one folder; two or more is an error that names them.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "docs" / "controls" / "planted_runs.json"


class AmbiguousRun(RuntimeError):
    pass


def pick(table: str, cell: str, pattern: str, root: Path | str = "runs", manifest: Path | str | None = MANIFEST,
         need_summary: bool = True) -> Path | None:
    """The run folder for ``cell`` of ``table``, or ``None`` when no run exists for it.

    ``pattern`` is the glob for runs that could fill the cell; it is used only for a cell the manifest
    does not pin, and then it must match exactly one folder (with a ``summary.json`` if ``need_summary``)."""
    root = Path(root)
    pins = json.loads(Path(manifest).read_text()).get(table, {}) if manifest and Path(manifest).exists() else {}
    name = pins.get(cell)
    if name:
        run = root / name
        if not run.is_dir():
            raise FileNotFoundError(f"{table} {cell} is pinned to {name}, which is not under {root}")
        return run
    runs = [r for r in sorted(root.glob(pattern)) if r.is_dir() and (not need_summary or (r / "summary.json").exists())]
    if len(runs) > 1:
        raise AmbiguousRun(f"{table} {cell}: {len(runs)} runs match {pattern!r} ({', '.join(r.name for r in runs)}); "
                           f"pin one in {manifest}")
    return runs[0] if runs else None
