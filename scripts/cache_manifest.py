"""What the aggregating scripts read from outside the repository, with a hash of every file (audit G4).

    python scripts/cache_manifest.py list              # the table below, no file touched
    python scripts/cache_manifest.py write             # where the files are: docs/CACHE_MANIFEST.json and .md
    python scripts/cache_manifest.py verify            # where the files are: each listed file present, same bytes

The tables under docs/ are made from committed files and from files that are not in the repository: the score
cache, the planted subjects' ``plant.json``, the scorers' caches, stored readings, training logs. Without them a
table cannot be regenerated, and without a record of them nobody can tell whether a copy of them is the one a
table was made from. ``write`` records, per group, every file's path (relative to ``WSP_CACHE`` or ``WSP_ROOT``,
see wsp.paths), size and sha256. It does not copy content into the repository: score caches and readings hold
model readings of held-out lines, and whether those are published is a separate decision.

``write`` stops if it finds no file at all (a machine without the cache must not write an empty manifest), and
names every group it found empty. ``verify`` exits 1 if a listed file has other bytes or if nothing listed is
there; files that are missing are counted, and fail only with ``--strict``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from wsp import paths as wsp_paths  # noqa: E402

OUT = REPO / "docs" / "CACHE_MANIFEST.json"

#: (group, base, glob patterns, read by, gives). base "cache" is WSP_CACHE (default ~/atr-cache), "root" is WSP_ROOT.
INPUTS = [
    ("scores", "cache", ["wsp/scores/*.json"],
     "scripts/aggregate_planted.py, aggregate_planted_f1.py, aggregate_planted_xv.py, aggregate_validation.py, "
     "recompute_intervals.py, kurrent_twins.py; written by wsp.run heldout, wsp.plant, wsp.plant_adapter",
     "docs/controls/ (planted tables, cluster_intervals.json), the validation tables, the twin-page arms"),
    ("plant", "cache", ["wsp/planted/plant.json", "wsp/planted-adapter/plant.json", "wsp/planted-trocr/plant.json"],
     "scripts/aggregate_planted*.py, run_planted*.py, run_trocr_planted.py, run_trocr_programmer.py",
     "what each planted subject is (operation, tensors, seed, digests): models/PLANTED_DIGESTS.md has the digests only"),
    ("controls", "cache", ["wsp/controls/**/*.json", "wsp/parent_sweep/*.json"],
     "scripts/global_interp.py, sham_alpha_combined.py, sham_combined_f1.py, sham_combined_f2.py, sham_combined_xv.py, "
     "sham_s2_repeats.py, s2_parent_sweep.py (each: report)",
     "docs/controls/global_interp.json, runs/*/controls.json, docs/s2_parent_sweep.json"),
    ("replay", "cache", ["wsp/replay/*/readings/*.jsonl", "wsp/replay/*/replay_check.json"],
     "wsp.blockreport", "the block tables of docs/BLOCK_STATS.md for the replayed sessions"),
    ("run-readings", "root", ["runs/*/readings/*.jsonl"],
     "wsp.candidates, wsp.blockreport, scripts/recompute_intervals.py",
     "docs/family/candidates-*.json, block tables, docs/controls/cluster_intervals.json"),
    ("family-readings", "root", ["docs/family/readings/**/*.jsonl"],
     "written by wsp.exchange", "the per-line source of docs/family/exchange-*.json"),
    ("training-logs", "cache", [f"wsp/{d}/*/{f}" for d in ("c4", "c4u", "seed-null")
                                for f in ("train.log", "wall.txt", "gpu_mem.log", "gpu_precheck.txt")],
     "scripts/c4_tables.py, c4u_tables.py, seed_null_curves.py", "docs/c4/runs.json, docs/c4u/runs.json, docs/seed-null/runs.json"),
    ("trocr-c0", "cache", ["trocr/c0/**/*.json"], "scripts/trocr_c0_table.py", "docs/trocr/c0_summary.json"),
    ("strata", "cache", ["wsp/heldout/reichenau-train-heldout/pages.parquet"],
     "wsp.candidates (sub-collection rows)", "the strata of docs/family/candidates-latin_incunabula*.json"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bases(a) -> dict[str, Path]:
    return {"cache": Path(a.cache) if a.cache else wsp_paths.CACHE_BASE, "root": Path(a.root) if a.root else wsp_paths.ROOT}


def scan(base: Path, patterns: list[str]) -> list[Path]:
    found = {p for pat in patterns for p in base.glob(pat) if p.is_file()}
    return sorted(found, key=lambda p: p.relative_to(base).as_posix())


def build(b: dict[str, Path]) -> dict:
    groups = []
    for name, base, patterns, read_by, gives in INPUTS:
        files = [{"path": p.relative_to(b[base]).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in scan(b[base], patterns)]
        listing = hashlib.sha256("".join(f"{f['sha256']}  {f['path']}\n" for f in files).encode()).hexdigest()
        groups.append({"group": name, "base": base, "patterns": patterns, "read_by": read_by, "gives": gives,
                       "files": len(files), "bytes": sum(f["bytes"] for f in files), "sha256_of_listing": listing, "entries": files})
    return {"written": time.strftime("%Y-%m-%d"), "bases": {"cache": "WSP_CACHE (default ~/atr-cache)", "root": "WSP_ROOT (the checkout with the weights and readings)"},
            "groups": groups}


def render(m: dict) -> str:
    lines = ["# Files outside the repository that the tables are made from", "",
             f"Generated by `python scripts/cache_manifest.py write` on {m['written']}; do not edit. Every file's path, size and sha256 "
             "are in `CACHE_MANIFEST.json`; `python scripts/cache_manifest.py verify` compares a copy of the files with it.", "",
             "| group | under | files | bytes | read by | gives |", "|---|---|---:|---:|---|---|"]
    for g in m["groups"]:
        lines.append(f"| {g['group']} | `{g['base']}`: " + ", ".join(f"`{p}`" for p in g["patterns"])
                     + f" | {g['files']} | {g['bytes']} | {g['read_by']} | {g['gives']} |")
    empty = [g["group"] for g in m["groups"] if not g["files"]]
    if empty:
        lines += ["", "No file found for: " + ", ".join(empty) + "."]
    return "\n".join(lines) + "\n"


def write(a) -> int:
    m = build(bases(a))
    if not sum(g["files"] for g in m["groups"]):
        print("no file of any group found under", {k: str(v) for k, v in bases(a).items()}, "- nothing written", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.write_text(json.dumps(m, indent=1) + "\n")
    out.with_suffix(".md").write_text(render(m))
    for g in m["groups"]:
        print(f"{g['group']:16s} {g['files']:6d} files {g['bytes']:12d} bytes" + ("   EMPTY" if not g["files"] else ""))
    print(out)
    return 0


def verify(a) -> int:
    m = json.loads(Path(a.out).read_text())
    b = bases(a)
    same = changed = missing = 0
    for g in m["groups"]:
        for f in g["entries"]:
            p = b[g["base"]] / f["path"]
            if not p.is_file():
                missing += 1
            elif p.stat().st_size != f["bytes"] or sha256(p) != f["sha256"]:
                changed += 1
                print(f"changed: {g['group']}: {f['path']}")
            else:
                same += 1
        listed = {f["path"] for f in g["entries"]}
        extra = [p for p in scan(b[g["base"]], g["patterns"]) if p.relative_to(b[g["base"]]).as_posix() not in listed]
        if extra:
            print(f"not in the manifest: {g['group']}: {len(extra)} files, e.g. {extra[0].relative_to(b[g['base']]).as_posix()}")
    print(f"{same} files as recorded, {changed} changed, {missing} missing (manifest of {m['written']})")
    return 1 if changed or not same or (a.strict and missing) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["list", "write", "verify"])
    ap.add_argument("--cache", help="the cache base (default: WSP_CACHE, see wsp.paths)")
    ap.add_argument("--root", help="the checkout with the readings (default: WSP_ROOT)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--strict", action="store_true", help="verify: a missing file fails as well")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for name, base, patterns, read_by, gives in INPUTS:
            print(f"{name}\n  under {base}: {', '.join(patterns)}\n  read by: {read_by}\n  gives: {gives}")
        return 0
    return write(a) if a.cmd == "write" else verify(a)


if __name__ == "__main__":
    sys.exit(main())
