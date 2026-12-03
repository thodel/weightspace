"""scripts/cache_manifest.py on a synthetic cache: what it records, that it refuses an empty machine, and that
verify tells a changed file from a missing one (audit G4). Run as a process, with the two settings of wsp.paths."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(cmd: str, cache: Path, root: Path, out: Path, *extra: str):
    env = {**os.environ, "WSP_CACHE": str(cache), "WSP_ROOT": str(root)}     # the script finds the checkout itself
    return subprocess.run([sys.executable, str(REPO / "scripts" / "cache_manifest.py"), cmd, "--out", str(out), *extra],
                          capture_output=True, text=True, env=env, cwd=REPO)


def world(tmp_path: Path):
    cache, root = tmp_path / "cache", tmp_path / "root"
    files = {cache / "wsp/scores/heldout-a-123-abc.json": '{"hyps": ["x"]}',
             cache / "wsp/scores/adapter-b-456-def.json": "{}",
             cache / "wsp/scores/adapter-passes/b/pass.json": "not a score cache: one level too deep",
             cache / "wsp/planted/plant.json": '{"k1": {}}',
             cache / "wsp/controls/combined/base.json": '{"digest": "d"}',
             cache / "wsp/controls/combined/base.json.stale": "set aside, not read by any report",
             cache / "wsp/c4/A_seed1/wall.txt": "wall 120 s",
             cache / "trocr/c0/gpu/m.json": "{}",
             root / "runs/20261106-x-b10-1/readings/pass_001.jsonl": '{"key": "k", "text": "t"}\n',
             root / "runs/20261106-x-b10-1/summary.json": "committed: not an outside input"}
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    return cache, root, tmp_path / "CACHE_MANIFEST.json"


def test_write_records_each_group_relative_to_its_base(tmp_path):
    cache, root, out = world(tmp_path)
    r = run("write", cache, root, out)
    assert r.returncode == 0, r.stderr
    m = json.loads(out.read_text())
    g = {x["group"]: x for x in m["groups"]}
    assert [e["path"] for e in g["scores"]["entries"]] == ["wsp/scores/adapter-b-456-def.json", "wsp/scores/heldout-a-123-abc.json"]
    assert [e["path"] for e in g["plant"]["entries"]] == ["wsp/planted/plant.json"]
    assert [e["path"] for e in g["controls"]["entries"]] == ["wsp/controls/combined/base.json"]          # the .stale file is no input
    assert [e["path"] for e in g["run-readings"]["entries"]] == ["runs/20261106-x-b10-1/readings/pass_001.jsonl"]
    assert g["training-logs"]["files"] == 1 and g["trocr-c0"]["files"] == 1
    assert g["replay"]["files"] == 0 and g["strata"]["files"] == 0
    assert g["scores"]["bytes"] == len('{"hyps": ["x"]}') + 2
    text = out.read_text() + out.with_suffix(".md").read_text()
    assert str(tmp_path) not in text and "/home/" not in text                                             # no machine paths
    assert "No file found for: replay, family-readings, strata." in out.with_suffix(".md").read_text()
    assert "EMPTY" in r.stdout


def test_write_refuses_a_machine_without_the_files(tmp_path):
    (tmp_path / "cache").mkdir(); (tmp_path / "root").mkdir()
    out = tmp_path / "m.json"
    r = run("write", tmp_path / "cache", tmp_path / "root", out)
    assert r.returncode == 1 and "nothing written" in r.stderr and not out.exists()


def test_verify(tmp_path):
    cache, root, out = world(tmp_path)
    assert run("write", cache, root, out).returncode == 0
    r = run("verify", cache, root, out)
    assert r.returncode == 0 and "7 files as recorded, 0 changed, 0 missing" in r.stdout
    (cache / "wsp/planted/plant.json").write_text('{"k1": {"seed": 2}}')
    r = run("verify", cache, root, out)
    assert r.returncode == 1 and "changed: plant: wsp/planted/plant.json" in r.stdout and "1 changed" in r.stdout
    (cache / "wsp/planted/plant.json").write_text('{"k1": {}}')
    (cache / "trocr/c0/gpu/m.json").unlink()
    (cache / "wsp/scores/heldout-new-789-fff.json").write_text("{}")
    r = run("verify", cache, root, out)
    assert r.returncode == 0 and "6 files as recorded, 0 changed, 1 missing" in r.stdout                  # a partial copy is fine
    assert "not in the manifest: scores: 1 files" in r.stdout
    assert run("verify", cache, root, out, "--strict").returncode == 1
    r = run("verify", tmp_path / "nothing", tmp_path / "nothing", out)
    assert r.returncode == 1 and "0 files as recorded" in r.stdout                                        # nothing there is not a pass


def test_list_names_every_group_without_reading_files(tmp_path):
    r = run("list", tmp_path / "none", tmp_path / "none", tmp_path / "m.json")
    assert r.returncode == 0
    for name in ("scores", "plant", "controls", "replay", "run-readings", "family-readings", "training-logs", "trocr-c0", "strata"):
        assert f"\n{name}\n" in "\n" + r.stdout
