"""Where the project's files are: two settings, read once at import.

``WSP_ROOT``   the checkout that holds the weights (``models/``, git-ignored) and the run folders with their
               readings. Default: ``~/Repo/weightspace`` where that folder exists (asteraix: sessions run in
               worktrees, the weights are only in the main checkout), otherwise the checkout this file is in.
``WSP_CACHE``  the cache base. Default ``~/atr-cache``. This project's files are under ``wsp/`` in it
               (``CACHE``); the atlas, the TrOCR track and temporary files have ``atlas/``, ``trocr/`` and
               ``tmp/`` beside it.

Without the two variables every path below has the value the modules and scripts wrote out before
(``Path.home() / "Repo/weightspace/..."``, ``Path.home() / "atr-cache/..."``); ``tests/test_paths.py`` holds that.
The share (``/mnt/wbkolleg_dh_1``) and the trainer's checkout (``~/Repo/training-atr-models``) are not settings.

``~`` is ``Path.home()`` of the importing process. Inside the programmer's sandbox HOME is the run folder
(``wsp.run.sandbox_command``); ``wsp.vlm_reference.HOME`` is the account's home for code that runs there.
"""
from __future__ import annotations

import os
from pathlib import Path

#: The checkout this file is in (code, lists, docs): a worktree's own files.
CHECKOUT = Path(__file__).resolve().parent.parent


def _root() -> Path:
    env = os.environ.get("WSP_ROOT")
    if env:
        return Path(env).expanduser()
    main = Path.home() / "Repo" / "weightspace"
    return main if main.is_dir() else CHECKOUT


def _cache_base() -> Path:
    env = os.environ.get("WSP_CACHE")
    return Path(env).expanduser() if env else Path.home() / "atr-cache"


ROOT = _root()
CACHE_BASE = _cache_base()
CACHE = CACHE_BASE / "wsp"
MODELS = ROOT / "models" / "kraken"
RUNS = ROOT / "runs"
TMP = CACHE_BASE / "tmp"


def describe() -> dict[str, str]:
    """The settings in force, for run records and for ``python -m wsp.paths``."""
    return {"WSP_ROOT": str(ROOT), "WSP_CACHE": str(CACHE_BASE), "checkout": str(CHECKOUT),
            "root_from": "env" if os.environ.get("WSP_ROOT") else ("main checkout" if ROOT != CHECKOUT else "this checkout"),
            "cache_from": "env" if os.environ.get("WSP_CACHE") else "default"}


if __name__ == "__main__":
    for k, v in describe().items():
        print(f"{k}: {v}")
