#!/usr/bin/env python3
"""Fill the open pairs of docs/zoo/blank_shared_rows.json from the weight files (audit C2, step 3.2, on asteraix).

    .venv/bin/python scripts/zoo_blank_weights.py [--search DIR ...]

`scripts/zoo_blank_shared.py` works the shared-row blank value out of committed files where it can and lists the other
pairs as open. This script takes each open pair, finds the two model files by the sha256 that docs/zoo/survey.json
records for them (in the in-house folder and in the given search folders; no download), reads the pair with
`wsp.zoo.pair_reading`, checks that the raw change and the all-rows figure reproduce the survey (to 1e-6), and writes
the shared-row figure into the same file with its source. A pair whose files are not found stays open.
"""
import argparse, hashlib, json
from pathlib import Path

from wsp import paths as wsp_paths
from wsp.kraken_subject import KrakenSubject
from wsp.zoo import pair_reading

REPO = Path(__file__).resolve().parent.parent
SURVEY = REPO / "docs" / "zoo" / "survey.json"
OUT = REPO / "docs" / "zoo" / "blank_shared_rows.json"
SEARCH = [wsp_paths.MODELS, wsp_paths.CACHE / "family" / "zenodo", wsp_paths.CACHE_BASE / "bases",
          wsp_paths.CACHE_BASE / "164" / "bases", Path.home() / ".local" / "share" / "htrmopo"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def index(dirs) -> dict[str, Path]:
    out = {}
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.rglob("*.mlmodel")):
                out.setdefault(sha256(f), f)
    return out


def model_id(name: str, models: dict) -> str:
    return name if name in models else f"kraken-{name}" if f"kraken-{name}" in models else name.removeprefix("kraken-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", nargs="*", default=[])
    a = ap.parse_args()
    sv = json.loads(SURVEY.read_text()); models = sv["models"]
    out = json.loads(OUT.read_text())
    have = index(SEARCH + [Path(p) for p in a.search])
    for key, row in out["pairs"].items():
        if row.get("delta_rel") is not None:
            continue
        p, c = key.split("->")
        files = []
        for n in (p, c):
            m = models.get(model_id(n, models))
            files.append(have.get(m["sha256"]) if m else None)
        if None in files:
            print(f"{key}: open (file not found)"); continue
        b = pair_reading(KrakenSubject(files[0]), KrakenSubject(files[1]))["blank"]
        for x, y in ((b["delta_raw"], row["delta_raw"]), (b["delta_rel_all"], row["delta_rel_all"]),
                     (b["mean_other_delta_all"], row["mean_other_delta_all"])):
            if abs(x - y) > 1e-6:
                raise SystemExit(f"{key}: the weights do not reproduce the survey ({x} against {y})")
        row.update(delta_rel=b["delta_rel"], mean_other_delta=b["mean_other_delta"], shared_rows=b["shared_rows"],
                   source="weights (scripts/zoo_blank_weights.py, files found by sha256)")
        print(f"{key}: all rows {b['delta_rel_all']:+.3f}, shared rows {b['delta_rel']:+.3f} ({b['shared_rows']} rows)")
    out["known"] = sum(r.get("delta_rel") is not None for r in out["pairs"].values())
    out["open"] = len(out["pairs"]) - out["known"]
    out["note"] = (out["note"].split(" Pairs with a weights source")[0]
                   + " Pairs with a weights source were filled from the model files by scripts/zoo_blank_weights.py.")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
