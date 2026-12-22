#!/usr/bin/env python3
"""Compare two `wsp.layerview` probe files of the same model and set (audit step 3.5: NFD against codec-form alignment).

    python3 scripts/compare_probe_runs.py OLD.json NEW.json

Prints the share of deleted characters (and of deleted letters) decodable at no layer, the per-layer identity
accuracy on correctly read letters, and the emission accuracy of deleted and kept spaces, for both files.
"""
import json, sys


def summary(path):
    d = json.load(open(path))
    lost = d["deleted_lost_at"]; n = sum(lost.values())
    sp = d["deleted_space_lost_at"]; ns = sum(sp.values())
    out = {"lines": d["meta"].get("lines_scored"), "deleted": n, "never": lost.get("never", 0),
           "never_share": lost.get("never", 0) / n if n else None,
           "deleted_letters": n - ns, "never_letters": lost.get("never", 0) - sp.get("never", 0),
           "deleted_spaces": ns, "spaces_lost_at_O18": sp.get("O_18", 0)}
    out["never_letters_share"] = out["never_letters"] / out["deleted_letters"] if out["deleted_letters"] else None
    out["layers"] = {k: {m: v for m, v in L.items() if isinstance(v, (int, float))} for k, L in d["layers"].items()}
    return out


def main():
    a, b = summary(sys.argv[1]), summary(sys.argv[2])
    for k in ("lines", "deleted", "never", "never_share", "deleted_letters", "never_letters", "never_letters_share",
              "deleted_spaces", "spaces_lost_at_O18"):
        x, y = a[k], b[k]
        f = (lambda v: f"{v:.3f}") if isinstance(x, float) else str
        print(f"{k:22s} {f(x):>8s} -> {f(y):>8s}")
    metrics = sorted({m for L in a["layers"].values() for m in L})
    for m in metrics:
        row = [f"{a['layers'][k].get(m, float('nan')):.2f}->{b['layers'][k].get(m, float('nan')):.2f}" for k in a["layers"]]
        print(f"{m:34s} " + " ".join(row))
    print("layers:", " ".join(a["layers"]))
    da, db = json.load(open(sys.argv[1]))["layers"], json.load(open(sys.argv[2]))["layers"]
    for g, key in (("char_ok", "identity"), ("char_del", "identity"), ("char_ok", "emission"), ("space_ok", "emission"),
                   ("space_del", "emission")):
        if g in da["O_18"]:
            row = [f"{da[k][g][key]:.2f}->{db[k][g][key]:.2f}" for k in da if g in da[k]]
            print(f"{g} {key} (n {da['O_18'][g]['n']}->{db['O_18'][g]['n']}): " + " ".join(row))


if __name__ == "__main__":
    main()
