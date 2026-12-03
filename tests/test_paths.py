"""wsp.paths: without WSP_ROOT / WSP_CACHE the paths are the ones the code wrote out before (audit G5)."""
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def fresh(monkeypatch, home: Path, **env):
    """wsp.paths as a process with this HOME and these variables would import it."""
    monkeypatch.setenv("HOME", str(home))
    for k in ("WSP_ROOT", "WSP_CACHE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    import wsp.paths
    return importlib.reload(wsp.paths)


@pytest.fixture(autouse=True)
def restore():
    yield
    import wsp.paths
    importlib.reload(wsp.paths)          # the module other tests see is the one of the real environment


def test_defaults_where_the_main_checkout_exists(tmp_path, monkeypatch):
    (tmp_path / "Repo" / "weightspace").mkdir(parents=True)
    p = fresh(monkeypatch, tmp_path)
    assert p.ROOT == tmp_path / "Repo/weightspace"
    assert p.MODELS == tmp_path / "Repo/weightspace/models/kraken"
    assert p.RUNS == tmp_path / "Repo/weightspace/runs"
    assert p.CACHE_BASE == tmp_path / "atr-cache"
    assert p.CACHE == tmp_path / "atr-cache/wsp"
    assert p.TMP == tmp_path / "atr-cache/tmp"
    assert p.describe()["root_from"] == "main checkout"


def test_root_is_this_checkout_where_there_is_no_main_checkout(tmp_path, monkeypatch):
    p = fresh(monkeypatch, tmp_path)
    assert p.ROOT == p.CHECKOUT == REPO
    assert p.describe()["root_from"] == "this checkout"


def test_the_two_variables_override(tmp_path, monkeypatch):
    (tmp_path / "Repo" / "weightspace").mkdir(parents=True)
    p = fresh(monkeypatch, tmp_path, WSP_ROOT=tmp_path / "elsewhere", WSP_CACHE=tmp_path / "c")
    assert p.ROOT == tmp_path / "elsewhere" and p.MODELS == tmp_path / "elsewhere/models/kraken"
    assert p.CACHE_BASE == tmp_path / "c" and p.CACHE == tmp_path / "c/wsp" and p.TMP == tmp_path / "c/tmp"
    assert p.describe()["root_from"] == "env" and p.describe()["cache_from"] == "env"


def test_no_module_or_script_writes_the_two_places_out():
    """New code takes the two places from wsp.paths; run records (runs/) keep what they recorded."""
    out = subprocess.run(["git", "grep", "-n", "-I", "-E",
                          r"Path\.home\(\) */ *[\"'](Repo([\"'] */ *[\"']|/)weightspace|atr-cache)|expanduser\([\"']~/(Repo/weightspace|atr-cache)",
                          "--", "wsp/*.py", "scripts/*.py"], cwd=REPO, capture_output=True, text=True).stdout
    hits = [line for line in out.splitlines() if not line.startswith("wsp/paths.py:")]
    assert hits == []


def test_shell_scripts_take_the_two_places_from_the_variables():
    out = subprocess.run(["git", "grep", "-n", "-I", "-E", r"(\$HOME|~|/home/[a-z]+)/(Repo/weightspace|atr-cache)([^\w-]|$)",
                          "--", "scripts/*.sh", "deploy/*.sh"], cwd=REPO, capture_output=True, text=True).stdout
    hits = [line for line in out.splitlines()
            if not line.split(":", 2)[2].lstrip().startswith("#")
            and "${WSP_ROOT:-$HOME/Repo/weightspace}" not in line and "${WSP_CACHE:-$HOME/atr-cache}" not in line]
    assert hits == []


def test_main_prints_the_settings():
    out = subprocess.run([sys.executable, "-m", "wsp.paths"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert "WSP_ROOT:" in out and "WSP_CACHE:" in out
