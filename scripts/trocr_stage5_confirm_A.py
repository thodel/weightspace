#!/usr/bin/env python3
"""Stage 5, subject A: the one confirmation-half read approved by Tobias on 28.11.2026 ("Read A only"; docs/TROCR_STAGE5_PREREG.md section 7, Amendments 1-2).

    PYTHONPATH=. ~/atr-cache/trocr/venv/bin/python scripts/trocr_stage5_confirm_A.py

Reads the 1,125 lines of the 12 CONFIRMATION objects of blb-eval-hand, each of three models exactly once: the unedited A (from-kurrent-v2), arm I (alpha 0.6 toward
XVI-XVII, as in stage 4) and c4big-A-lr1e-5-s3 (the model wsp.stage5.select_other picks on discovery). Subject A only; no B read, no sham, no other model. A finished
read is never repeated (a rerun skips it); a failed read is not rerun without asking. Results: docs/trocr/stage5_confirmation_A.jsonl."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trocr_stage4_discovery as DS
import trocr_stage4_grid as G
from wsp import data, metrics
from wsp.trocr_subject import TrocrSubject

OUT = G.REPO / "docs/trocr/stage5_confirmation_A.jsonl"
C4 = G.AC / "stage5/c4big-A-lr1e-5-s3"
ALPHA = 0.6


def main():
    split = json.loads(DS.SPLIT.read_text())
    conf = set(split["objects"]["confirmation"])
    rows = [r for r in data.load(str(DS.HELD)) if r["doc"] in conf]
    assert len(rows) == split["lines"]["confirmation"] == 1125, (len(rows), split["lines"])
    done = {r["what"]: r for r in DS.jl(OUT)}

    def read(what, sub):
        if what in done:
            return
        ed = G.edits(G.read(sub, rows), rows)
        rec = {"subject": "A", "what": what, "lines": len(rows), "cer": sum(e for e, _ in ed) / sum(c for _, c in ed), "edits": ed}
        with OUT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done[what] = rec
        print(what, "confirmation CER", round(100 * rec["cer"], 2), flush=True)

    if not {"baseline", "armI"} <= set(done):
        sub = TrocrSubject(G.MODELS["A"], device="cuda:0", batch=8)
        don = TrocrSubject(G.MODELS["D"], device="cpu", batch=8, check_card=False)
        orig = {n: v.copy() for n, v in sub.tensors().items()}
        names = DS.shared(sub, don)
        read("baseline", sub)
        if "armI" not in done:
            DS.interp(sub, don, orig, names, ALPHA)
            read("armI", sub)
            DS.restore(sub, orig, names)
        del sub
    if "c4big" not in done:
        read("c4big", TrocrSubject(C4, device="cuda:0", batch=8))
    cl = [metrics.page_of(r["key"]) for r in rows]
    e = {w: [tuple(x) for x in r["edits"]] for w, r in done.items()}
    for w in ("armI", "c4big"):
        d = metrics.bootstrap_delta(e["baseline"], e[w], clusters=cl, resamples=2000)
        print(w, "delta", round(100 * d["delta_cer"], 2), [round(100 * x, 2) for x in d["ci95_cluster"]])
    d = metrics.bootstrap_delta(e["armI"], e["c4big"], clusters=cl, resamples=2000)
    print("c4big vs armI", round(100 * d["delta_cer"], 2), [round(100 * x, 2) for x in d["ci95_cluster"]])


if __name__ == "__main__":
    main()
