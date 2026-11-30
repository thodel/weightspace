"""wsp.runselect: an aggregated cell is a pinned run, never the last folder a glob happens to match."""
import json

import pytest

from wsp import runselect
from wsp.runselect import AmbiguousRun, pick


def _runs(tmp_path, names):
    for n in names:
        (tmp_path / "runs" / n).mkdir(parents=True)
        (tmp_path / "runs" / n / "summary.json").write_text("{}")
    return tmp_path / "runs"


SONNET, FABLE = "20261107-planted-k9-noise-a-b10-1", "20261111-planted-k9-noise-a-f1-b10-1"


def test_two_generations_are_an_error_not_the_newest(tmp_path):
    root = _runs(tmp_path, [SONNET, FABLE])
    assert sorted(root.glob("*planted-k9-noise-a-*"))[-1].name == FABLE         # what the aggregator used to take
    with pytest.raises(AmbiguousRun, match="2 runs"):
        pick("planted", "k9-noise/a", "*planted-k9-noise-a-*", root=root, manifest=None)


def test_a_pinned_cell_wins_and_must_exist(tmp_path):
    root = _runs(tmp_path, [SONNET, FABLE])
    man = tmp_path / "pins.json"
    man.write_text(json.dumps({"planted": {"k9-noise/a": SONNET, "k1/a": "20261107-planted-k1-a-b10-1"}}))
    assert pick("planted", "k9-noise/a", "*planted-k9-noise-a-*", root=root, manifest=man).name == SONNET
    with pytest.raises(FileNotFoundError):
        pick("planted", "k1/a", "*planted-k1-a-*", root=root, manifest=man)


def test_an_unpinned_cell_with_one_run_or_none(tmp_path):
    root = _runs(tmp_path, [SONNET])
    assert pick("planted", "k9-noise/a", "*planted-k9-noise-a-*", root=root, manifest=None).name == SONNET
    assert pick("planted", "k2/a", "*planted-k2-a-*", root=root, manifest=None) is None


def test_the_committed_manifest_pins_the_committed_tables():
    """Every cell of the committed planted tables is pinned to the run the table names, and the first-generation
    table holds no rerun."""
    man = json.loads(runselect.MANIFEST.read_text())
    table = json.loads((runselect.REPO / "docs/controls/planted.json").read_text())
    for cid, row in table["corruptions"].items():
        for arm, a in row["arms"].items():
            assert man["planted"][f"{cid}/{arm}"] == a["run"]
            assert "-f1-" not in a["run"]
            assert pick("planted", f"{cid}/{arm}", f"*planted-{cid}-{arm}-b*", root=runselect.REPO / "runs").name == a["run"]
