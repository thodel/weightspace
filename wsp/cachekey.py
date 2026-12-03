"""Keys for skip-if-exists caches: a cached score is reused only for the same weights, lists and spec (audit G6).

The scoring scripts under ``scripts/`` write one JSON per spec and skipped a spec whose file existed, whatever
model files and lists it had been computed from. A cache file now carries ``inputs``: the sha256 of every model
file and list it was computed from, and the spec. ``usable`` compares that with the files as they are now.

    key = cachekey.inputs(models=[SUBJ, DONOR], lists=[PRACTICE, HELDOUT], spec=sp)
    if cachekey.usable(out, key):
        return                      # same inputs: reuse
    ...
    out.write_text(json.dumps({..., "inputs": key}))

A file with other inputs is set aside as ``<name>.stale`` (kept, not read by the reports) and the spec is computed
again. A file from before 1 Dec 2026 has no ``inputs``: it is reused and named on stderr, because nothing in it
says what it was computed from; ``WSP_REFRESH_UNKEYED=1`` sets it aside and computes it again as well.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

#: States of a cache file against a key.
MISSING, CURRENT, UNKEYED, STALE = "missing", "current", "unkeyed", "stale"


@lru_cache(maxsize=256)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path | str) -> str:
    """sha256 of the file's bytes; hashed once per (path, size, mtime) in a process."""
    p = Path(path)
    st = p.stat()
    return _sha256(str(p.resolve()), st.st_size, st.st_mtime_ns)


def inputs(models: Iterable[Path | str] = (), lists: Iterable[Path | str] = (), spec=None, extra: dict | None = None) -> dict:
    """The key of one cached result: file hashes by file name, the spec, and anything else that decides the result."""
    key = {"models": {Path(m).name: file_sha256(m) for m in models},
           "lists": {Path(x).name: file_sha256(x) for x in lists}}
    if spec is not None:
        key["spec"] = json.loads(json.dumps(spec, sort_keys=True, default=str))
    if extra:
        key["extra"] = json.loads(json.dumps(extra, sort_keys=True, default=str))
    return key


def state(out: Path, key: dict) -> str:
    """``missing``, ``current`` (same inputs), ``unkeyed`` (no inputs recorded) or ``stale`` (other inputs, or unreadable)."""
    out = Path(out)
    if not out.exists():
        return MISSING
    try:
        got = json.loads(out.read_text())
    except (OSError, ValueError):
        return STALE
    if not isinstance(got, dict) or "inputs" not in got:
        return UNKEYED
    return CURRENT if got["inputs"] == json.loads(json.dumps(key)) else STALE


def _set_aside(out: Path) -> Path:
    dst = out.with_name(out.name + ".stale")
    n = 1
    while dst.exists():
        n += 1
        dst = out.with_name(f"{out.name}.stale{n}")
    out.rename(dst)
    return dst


def usable(out: Path, key: dict, refresh_unkeyed: bool | None = None) -> bool:
    """True if ``out`` may be reused for ``key``. A stale file is renamed to ``<name>.stale``, never overwritten."""
    out = Path(out)
    if refresh_unkeyed is None:
        refresh_unkeyed = os.environ.get("WSP_REFRESH_UNKEYED") == "1"
    s = state(out, key)
    if s == CURRENT:
        return True
    if s == UNKEYED and not refresh_unkeyed:
        print(f"cache without recorded inputs reused: {out} (WSP_REFRESH_UNKEYED=1 computes it again)", file=sys.stderr)
        return True
    if s in (STALE, UNKEYED):
        print(f"cache set aside ({s}): {out} -> {_set_aside(out).name}", file=sys.stderr)
    return False


def survey(files: Iterable[Path], key_of) -> dict[str, list[str]]:
    """For a report: the cache files by state. ``key_of(path)`` gives the key the file should have, or None to skip it.
    Where an input file is not there to hash (a report made away from the weights) the file counts as ``unverified``."""
    out: dict[str, list[str]] = {CURRENT: [], UNKEYED: [], STALE: [], MISSING: [], "unverified": []}
    for f in sorted(Path(x) for x in files):
        try:
            key = key_of(f)
        except OSError:
            out["unverified"].append(f.name)
            continue
        if key is not None:
            out[state(f, key)].append(f.name)
    return out


def warn(found: dict[str, list[str]], where: str = "") -> None:
    """One line on stderr if a report reads caches that are not known to come from the present files."""
    odd = found[STALE] + found[UNKEYED] + found["unverified"]
    if odd:
        print(f"caches{' in ' + where if where else ''}: {len(found[CURRENT])} from the present files, "
              f"{len(found[UNKEYED])} without recorded inputs, {len(found[STALE])} from other inputs, "
              f"{len(found['unverified'])} not checked for lack of the input files "
              f"({', '.join(odd[:5])}{' ...' if len(odd) > 5 else ''})", file=sys.stderr)
