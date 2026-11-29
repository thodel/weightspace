#!/usr/bin/env python3
"""Stage 5, subject B: the one further model read on B's confirmation half (docs/TROCR_STAGE5_PREREG.md section 7, Amendments 1-2; requested by Tobias, 29.11.2026).

    PYTHONPATH=. ~/atr-cache/trocr/venv/bin/python scripts/trocr_stage5_confirm_B.py

Reads c4big-B-lr1e-5-s2 (the model wsp.stage5.select_other picks for B on discovery) once on the 1,125 confirmation lines. The unedited B and arm I (alpha 0.3) are NOT
read again: their per-line edits are taken from docs/trocr/stage4_B_confirmation.jsonl (stage-4 amendment 6). This is the second use of B's half. Result: docs/trocr/stage5_confirmation_B.jsonl."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trocr_stage4_discovery as DS
import trocr_stage4_grid as G
from wsp import data, metrics
from wsp.trocr_subject import TrocrSubject

OUT = G.REPO / "docs/trocr/stage5_confirmation_B.jsonl"
PRIOR = G.REPO / "docs/trocr/stage4_B_confirmation.jsonl"
C4 = G.AC / "stage5/c4big-B-lr1e-5-s2"


def main():
    split = json.loads(DS.SPLIT.read_text())
    conf = set(split["objects"]["confirmation"])
    rows = [r for r in data.load(str(DS.HELD)) if r["doc"] in conf]
    assert len(rows) == split["lines"]["confirmation"] == 1125
    if not DS.jl(OUT):
        ed = G.edits(G.read(TrocrSubject(C4, device="cuda:0", batch=8), rows), rows)
        rec = {"subject": "B", "what": "c4big", "lines": len(rows), "cer": sum(e for e, _ in ed) / sum(c for _, c in ed), "edits": ed}
        with OUT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print("c4big confirmation CER", round(100 * rec["cer"], 2), flush=True)
    prior = {r["what"]: r for r in DS.jl(PRIOR)}
    e = {"baseline": prior["baseline"]["edits"], "armI": prior["armI"]["edits"], "c4big": DS.jl(OUT)[0]["edits"]}
    e = {k: [tuple(x) for x in v] for k, v in e.items()}
    cl = [metrics.page_of(r["key"]) for r in rows]
    for w, b in (("armI", "baseline"), ("c4big", "baseline"), ("c4big", "armI")):
        d = metrics.bootstrap_delta(e[b], e[w], clusters=cl, resamples=2000)
        print(w, "vs", b, round(100 * d["delta_cer"], 2), [round(100 * float(x), 2) for x in d["ci95_cluster"]])


if __name__ == "__main__":
    main()
