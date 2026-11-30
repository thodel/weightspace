#!/usr/bin/env python3
"""The blank bias relative to the other biases on SHARED rows, for the pairs of docs/zoo/survey.json where committed
files are enough to work it out without the weights (audit C2, step 3.2).

    PYTHONPATH=. python3 scripts/zoo_blank_shared.py            # writes docs/zoo/blank_shared_rows.json

A survey written before 30.11.2026 gives the relative value over all rows of each model. Two sources give the
shared-row value without a weight file:

* **identical codecs** (no row added, every row shared): the two figures are the same number;
* **docs/viz/outgeom-<child>.json**: every output row of the child with the paired parent row's bias;
* **docs/readings/describe_<model>.json** of both models: every output row with its character and bias, paired here
  by character.

For the last two the all-rows figure recomputed from the rows must equal the survey's (checked to 1e-6); then the mean
is retaken over the shared rows. Where both sources exist they must agree.

Every other pair is listed as open. ``python -m wsp.zoo survey`` (where the weights are) writes both figures for all
pairs and makes this file unnecessary.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SURVEY = REPO / "docs" / "zoo" / "survey.json"
VIZ = REPO / "docs" / "viz"
READ = REPO / "docs" / "readings"
OUT = REPO / "docs" / "zoo" / "blank_shared_rows.json"


def from_rows(rows: list[dict]) -> dict:
    """Shared-row and all-row figures from outgeom rows (row 0 = blank; ``bias_parent`` None on rows the parent lacks)."""
    blank = next(r for r in rows if r["row"] == 0)
    others = [r for r in rows if r["row"] != 0]
    shared = [r for r in others if r["bias_parent"] is not None]
    mean = lambda v: sum(v) / len(v)
    raw = blank["bias_child"] - blank["bias_parent"]
    mo_sh = mean([r["bias_child"] for r in shared]) - mean([r["bias_parent"] for r in shared])
    mo_all = mean([r["bias_child"] for r in others]) - mean([r["bias_parent"] for r in shared])   # parent: all its rows are shared here
    return {"delta_raw": raw, "shared_rows": len(shared), "mean_other_delta": mo_sh, "delta_rel": raw - mo_sh,
            "mean_other_delta_all": mo_all, "delta_rel_all": raw - mo_all}


def from_describe(parent: dict, child: dict) -> dict:
    """The same from two ``describe`` files: rows paired by character."""
    rp = {r["char"]: r["bias"] for r in parent["output_layer"]["rows"]}
    rc = {r["char"]: r["bias"] for r in child["output_layer"]["rows"]}
    if len(rp) != parent["output_layer"]["classes"] or len(rc) != child["output_layer"]["classes"]:
        raise SystemExit("describe file does not list every output row once")
    shared = [c for c in rp if c in rc and c != "<blank>"]
    mean = lambda v: sum(v) / len(v)
    raw = rc["<blank>"] - rp["<blank>"]
    mo_sh = mean([rc[c] for c in shared]) - mean([rp[c] for c in shared])
    mo_all = mean([b for c, b in rc.items() if c != "<blank>"]) - mean([b for c, b in rp.items() if c != "<blank>"])
    return {"delta_raw": raw, "shared_rows": len(shared), "mean_other_delta": mo_sh, "delta_rel": raw - mo_sh,
            "mean_other_delta_all": mo_all, "delta_rel_all": raw - mo_all}


def check(r: dict, k: dict, row: dict, name: str, key: str) -> None:
    for a, b in ((r["delta_raw"], k["delta_raw"]), (r["delta_rel_all"], row["delta_rel_all"]),
                 (r["mean_other_delta_all"], row["mean_other_delta_all"])):
        if abs(a - b) > 1e-6:
            raise SystemExit(f"{name} does not reproduce the survey for {key}: {a} against {b}")


def main():
    sv = json.loads(SURVEY.read_text())
    pairs = [p for p in sv["documented_pairs"] if p["status"] == "tested"] + sv["inferred_pairs"]
    geom = {}
    for f in sorted(VIZ.glob("outgeom-*.json")):
        g = json.loads(f.read_text())
        geom[(g["parent"].removeprefix("kraken-"), g["child"].removeprefix("kraken-"))] = (f, g)
    out = {}
    for p in pairs:
        k = p["reading"]["blank"]; c = p["reading"]["codec"]
        key = f"{p['parent']}->{p['child']}"
        row = {"added": c["added"], "shared": c["shared"], "delta_raw": k["delta_raw"],
               "delta_rel_all": k.get("delta_rel_all", k["delta_rel"]),
               "mean_other_delta_all": k.get("mean_other_delta_all", k["mean_other_delta"])}
        g = geom.get((p["parent"].removeprefix("kraken-"), p["child"].removeprefix("kraken-")))
        if "delta_rel_all" in k:
            row.update(delta_rel=k["delta_rel"], mean_other_delta=k["mean_other_delta"], source="survey")
        elif c["added"] == 0 and c["parent"] == c["child"] == c["shared"]:
            row.update(delta_rel=k["delta_rel"], mean_other_delta=k["mean_other_delta"], source="identical codecs: all rows are shared")
        elif g is not None:
            f, gj = g
            if gj["shared"] - 1 != c["parent"]:
                raise SystemExit(f"{f.name}: the parent has rows the child lacks; its all-rows mean cannot be checked from this file")
            r = from_rows(gj["rows"]); check(r, k, row, f.name, key)
            row.update(delta_rel=r["delta_rel"], mean_other_delta=r["mean_other_delta"], shared_rows=r["shared_rows"],
                       source=f"rows of docs/viz/{f.name}; its all-rows figure equals the survey's")
        else:
            row.update(delta_rel=None, mean_other_delta=None, source=None)
        dp, dc = (READ / f"describe_{x.removeprefix('kraken-')}.json" for x in (p["parent"], p["child"]))
        if dp.exists() and dc.exists() and "delta_rel_all" not in k:
            r = from_describe(json.loads(dp.read_text()), json.loads(dc.read_text())); check(r, k, row, dc.name, key)
            if row["delta_rel"] is not None and abs(row["delta_rel"] - r["delta_rel"]) > 1e-6:
                raise SystemExit(f"{key}: two committed sources disagree on the shared-row value")
            if row["delta_rel"] is None:
                row.update(delta_rel=r["delta_rel"], mean_other_delta=r["mean_other_delta"], shared_rows=r["shared_rows"],
                           source=f"rows of docs/readings/{dp.name} and {dc.name}, paired by character; the all-rows figure equals the survey's")
            else:
                row["source"] += f"; docs/readings/{dp.name} and {dc.name} give the same"
        out[key] = row
    known = [k for k, v in out.items() if v["delta_rel"] is not None]
    res = {"note": "Blank bias relative to the mean of the other biases, on the rows both codecs share. Written by "
                   "scripts/zoo_blank_shared.py from committed files only; pairs with delta_rel null need the weights "
                   "(python -m wsp.zoo survey).",
           "known": len(known), "open": len(out) - len(known), "pairs": out}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for k, v in out.items():
        print(f"{k:62s} added {v['added']:3d}  all {v['delta_rel_all']:+.3f}  shared "
              + ("open" if v["delta_rel"] is None else f"{v['delta_rel']:+.4f}  ({v['source'][:48]})"))


if __name__ == "__main__":
    main()
