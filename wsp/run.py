"""The session runner: new / freeze / heldout / export, and the programmer's entry point.

    python -m wsp.run new --subject models/kraken/<id>.mlmodel --practice data/practice/<set>.jsonl --budget 25
    python -m wsp.run freeze runs/<session>
    python -m wsp.run heldout runs/<session> --set <name>
    python -m wsp.run reopen runs/<session> --reason "..."     # a frozen run; recorded as a deviation
    python -m wsp.run export runs/<session> --as <id>

Inside the sandbox the programmer does::

    from wsp.run import open_session
    s = open_session(".")          # cwd is the run folder
    s.hypothesis(...); s.edit(...); s.measure(); s.keep() / s.revert(); s.freeze()

``open_session`` loads the subject from the run's ``session.json`` and, when
``current.mlmodel`` exists, restores the edited weights into it (the start
tensors stay those of the original artefact, so the diff is against the
pre-registered digest). ``keep()`` writes ``current.mlmodel``; ``freeze()``
writes ``final.mlmodel`` and the summary.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shlex
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from wsp.data import load, sha256_file
from wsp.session import Session, SessionClosed, _log_events, is_frozen, reopen

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
HELDOUT = REPO / "data" / "heldout"
SCORES = Path.home() / "atr-cache" / "wsp" / "scores"
HELDOUT_CROPS = Path.home() / "atr-cache" / "wsp" / "heldout"
KURRENT = Path("/mnt/wbkolleg_dh_1/Textrecognition_Training/eval_sets/german-kurrent-xvi-xix-v1")
#: Adapter held-out sets: frozen trainer draws, scored by the trainer's own evaluate_qlora (PHASE5_PLAN §7.3).
ADAPTER_HELDOUT = {"kurrent-test": KURRENT / "vlm-pages-test"}

PREREGISTRATION = """# Pre-registration — {name}

Filled in **before the first pass** (PROTOCOL.md §2). Empty fields are a deviation.

1. **Subject:** `{subject}` — tensor digest `{digest}`, file sha256 `{file_sha}`.
   Donors (parent/siblings) and their digests:
2. **Practice set:** `{practice}` — {lines} lines, list sha256 `{practice_sha}`.
   Source and split side: (train side only) — selection rule: see `data/practice/{practice_stem}.meta.json`.
3. **Held-out set:** identity (document ids / projects), size, sha256:
   Overlap audit result (`data/practice/overlap.json`):
4. **Budget:** {budget} passes.
5. **Hypotheses** (each with predicted direction and magnitude of CER change, and the edit class):
   - H1:
   - H2:
   - H3:
6. **Controls to run:** C0 no-op, C1 parent, C2 average, C3 α-sweep, C4 retrain, C5 sham, C6 blind — which, and when.
"""


def _is_adapter(path: str | Path) -> bool:
    return Path(path).is_dir() and (Path(path) / "adapter_config.json").is_file()


def _is_trocr(path: str | Path) -> bool:
    return Path(path).is_dir() and (Path(path) / "config.json").is_file() and (Path(path) / "model.safetensors").is_file()


def _ext(subject) -> str:
    """What a saved state of this subject is called: a CoreML file, a peft directory or a hub-format TrOCR directory."""
    from wsp.lora_subject import LoraSubject
    if type(subject).__name__ == "TrocrSubject":
        return ".trocr"
    return ".adapter" if isinstance(subject, LoraSubject) else ".mlmodel"


def _subject(path: str | Path, device: str = "cpu", meta: dict | None = None, run_dir: Path | None = None):
    """A kraken file, or a peft directory (phase 5). An adapter gets its forward pass only
    inside a session: the trainer's evaluate_qlora on the session's practice pages."""
    p = Path(path)
    if p.suffix == ".mlmodel":
        from wsp.kraken_subject import KrakenSubject
        return KrakenSubject(p, device=device)
    if _is_trocr(p):
        # the TrOCR family (docs/TROCR_STAGE3_PREREG.md): CPU unless the session says cuda:0 (then each pass asks wsp.card.ready)
        from wsp.trocr_subject import TrocrSubject
        return TrocrSubject(p, device=(meta or {}).get("device", "cpu"), batch=(meta or {}).get("batch", 8))
    if _is_adapter(p):
        from wsp.lora_subject import LoraSubject, reference_runner
        fwd = None
        if meta and run_dir and meta.get("spool"):
            from wsp.lora_subject import server_runner
            fwd = server_runner(meta["spool"], run_dir / "passes")
        elif meta and run_dir:
            fwd = reference_runner(meta["practice"], meta["data_root"], run_dir / "passes")
        return LoraSubject(p, forward=fwd, work_dir=(run_dir / "work.adapter") if run_dir else None)
    raise ValueError(f"no subject for {p}")


def _file_sha(path: Path) -> str:
    """sha256 of a file, or of an adapter's or a TrOCR directory's weights file."""
    if path.is_dir():
        return sha256_file(path / ("model.safetensors" if (path / "model.safetensors").is_file() else "adapter_model.safetensors"))
    return sha256_file(path)


def _unshare_works() -> bool:
    try:
        return subprocess.run(["unshare", "-Un", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def _venv_python() -> str:
    return str(Path.home() / "Repo" / "weightspace" / ".venv" / "bin" / "python")


def _practice_dirs(practice: str | Path | None) -> set[Path]:
    """The folders a practice list reads its images from."""
    if not practice or not Path(practice).exists():
        return set()
    return {Path(r["image"]).parent for r in load(practice) if r.get("image")}


def hidden_paths(practice: str | Path | None = None) -> list[Path]:
    """What a program in the sandbox must not be able to read: the held-out line lists of this checkout
    (the reference texts), the cached held-out readings, the frozen adapter test draws, and every
    folder of held-out crops. A folder the session's own practice list reads its images from stays
    visible: ``blb-val-300`` is cut from the same crop folder as ``blb-eval`` (images only; the texts are
    in the hidden lists). Other checkouts' ``data/heldout`` and other runs' ``readings/heldout_*`` are not
    covered; ``wsp.sandbox_check`` scans every program for such paths after the fact."""
    needed = _practice_dirs(practice)
    crops = sorted(c for c in HELDOUT_CROPS.iterdir() if c.is_dir()) if HELDOUT_CROPS.is_dir() else []
    return [p for p in [HELDOUT, SCORES, *ADAPTER_HELDOUT.values(), *crops]
            if not any(p == n or p in n.parents for n in needed)]


def _hide_script(paths: list[Path]) -> str:
    """Shell for the outer namespace: an empty read-only tmpfs over each path, then the command (``"$@"``)
    in an inner user namespace that maps back to the caller's uid and holds no right to unmount."""
    mounts = "".join(f"mount -t tmpfs -o ro,size=4k tmpfs {shlex.quote(str(p))} && " for p in paths)
    return mounts + f'exec unshare -U --map-user={os.getuid()} --map-group={os.getgid()} "$@"'


@functools.lru_cache(maxsize=1)
def _hide_works() -> bool:
    """Whether this machine gives an unprivileged user a mount namespace (``unshare -Urnm``) and a
    nested user namespace (``--map-user``, util-linux >= 2.36)."""
    try:
        return subprocess.run(["unshare", "-Urnm", "sh", "-c", _hide_script([Path("/tmp")]), "sh", "true"],
                              capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def sandbox_level(practice: str | Path | None = None) -> dict:
    """What the sandbox on this machine enforces for a session on ``practice``; written into
    ``session.json`` by ``new``."""
    hide = _hide_works()
    return {"network_cut": hide or _unshare_works(), "heldout_hidden": hide,
            "hidden": [str(p) for p in hidden_paths(practice) if p.is_dir()] if hide else []}


def sandbox_command(run_dir: Path, script: str = "program.py") -> str:
    """The command a program runs under. Enforced: no network (network namespace) and, since 14.11.2026,
    no held-out data (``hidden_paths`` are empty inside a mount namespace; docs/DESIGN.md §4). A session
    made with ``restrict_files`` (TrOCR stage 4) is in addition limited to a file allow-list
    (``wsp/landlock.py``), which also covers the held-out data where no mount namespace is to be had. Not
    enforced by the sandbox: the pass budget and the run's own record files, which the program's process
    writes itself; ``wsp.sandbox_check`` scans programs for forwards outside ``measure()`` and for writes
    to those files. Without namespaces the command falls back to the earlier form and ``new`` records
    the deviation."""
    run_dir = Path(run_dir)
    sj = run_dir / "session.json"
    m = json.loads(sj.read_text()) if sj.exists() else {}
    venv_py, cuda = _venv_python(), ""
    if m.get("engine") == "trocr":                   # a TrOCR session runs in the TrOCR venv, and on card 0 when it says so
        venv_py = str(m["python"])
        cuda = "0" if str(m.get("device", "cpu")).startswith("cuda") else ""
    tmp = Path(m["tmpdir"]) if m.get("tmpdir") else Path.home() / "atr-cache" / "tmp"
    env = ["env", "-i", "PATH=/usr/bin:/bin", f"HOME={run_dir}", f"TMPDIR={tmp}",
           f"CUDA_VISIBLE_DEVICES={cuda}", "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "no_proxy=*"]
    lock = ""
    if (run_dir / "landlock.json").exists():
        # the card gate cannot read the watcher's state file from inside the allow-list (the watcher replaces the file,
        # a Landlock rule keeps the old inode): the runner checks the card before it starts the session
        env.append("WSP_CARD_GATE=outside")
        # stage 4: a file allow-list (wsp/landlock.py) before the program starts; irreversible from inside
        lock = f"import json; from wsp import landlock; landlock.restrict(**json.load(open({str(run_dir / 'landlock.json')!r}))); "
    # -I ignores PYTHONPATH; the shim puts this checkout's wsp first so a worktree runs its own harness
    shim = f"import sys,runpy; sys.path.insert(0, {str(REPO)!r}); {lock}runpy.run_path({script!r}, run_name='__main__')"
    if _hide_works():
        ns = ["unshare", "-Urnm", "sh", "-c", _hide_script([p for p in hidden_paths(m.get("practice")) if p.is_dir()]), "sh"]
    elif _unshare_works():
        ns = ["unshare", "-Un"]
    else:
        ns = []
    return "cd " + shlex.quote(str(run_dir)) + " && " + shlex.join(env + ns + [venv_py, "-I", "-c", shim])


def new(subject: str, practice: str, budget: int, run_id: str | None = None, seed: int = 20261106,
        data_root: str | None = None, spool: str | None = None, device: str = "cpu", min_effect: float = 0.0,
        cluster_rule: bool = False, restrict_files: bool = False, donors: list[str] | None = None) -> Path:
    """``restrict_files`` (stage 4): the session starts under a Landlock allow-list (``landlock.json`` in the run folder, see ``wsp.landlock.session_paths``):
    its interpreter, the harness, the subject, the practice list and images, its own folder; ``donors`` are added only for arms that have them.
    A donor-free session passes ``donors=[]``, so no other model, run folder or held-out line can be opened."""
    subj_path, prac_path = Path(subject), Path(practice)
    s = _subject(subj_path)
    items = load(prac_path)
    stem = run_id or subj_path.stem.replace("kraken-", "")
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    n = 1
    while (RUNS / f"{date}-{stem}-b{budget}-{n}").exists():
        n += 1
    run_dir = RUNS / f"{date}-{stem}-b{budget}-{n}"
    run_dir.mkdir(parents=True)
    meta = {"name": run_dir.name, "subject": str(subj_path.resolve()), "subject_digest": s.digest(),
            "subject_file_sha256": _file_sha(subj_path), "practice": str(prac_path.resolve()),
            "practice_sha256": sha256_file(prac_path), "practice_lines": len(items), "budget": budget, "seed": seed,
            "min_effect": min_effect, "cluster_rule": cluster_rule,
            "created": datetime.now(timezone.utc).isoformat(), "unshare": _unshare_works(), "sandbox": sandbox_level(prac_path),
            "deviations": ([] if _unshare_works() or _hide_works() else ["unshare -Un not available: network cut by offline variables only"])
                          # a session under the file allow-list (restrict_files) cannot open the held-out data either way
                          + ([] if _hide_works() or restrict_files else ["no mount namespace: held-out data is not hidden from the program"])}
    if _is_trocr(subj_path):
        meta.update({"engine": "trocr", "python": str(Path.home() / "atr-cache" / "trocr" / "venv" / "bin" / "python"), "device": device, "batch": 8,
                     "generation": s.generation})
    if _is_adapter(subj_path):
        if not data_root:
            raise ValueError("an adapter session needs --data-root (where the practice pages' images resolve)")
        meta.update({"unit": "page", "data_root": str(Path(data_root).resolve())})
        if spool:  # passes through a running wsp.vllm_server (stage A3: planted-defect control)
            meta.update({"engine": "vllm-server (batched, not run-to-run deterministic)", "spool": str(Path(spool).resolve())})
    if restrict_files:
        if not _is_trocr(subj_path):
            raise ValueError("restrict_files is implemented for TrOCR sessions")
        from wsp import landlock
        tmpdir = Path.home() / "atr-cache" / "tmp" / run_dir.name      # a private temporary directory: the shared one holds other jobs' files
        tmpdir.mkdir(parents=True, exist_ok=True)
        meta["tmpdir"] = str(tmpdir)
        paths = landlock.session_paths(run_dir, subj_path.resolve(), prac_path.resolve(), Path(meta["python"]), REPO, [Path(d).resolve() for d in donors or []],
                                       tmp=tmpdir)
        (run_dir / "landlock.json").write_text(json.dumps(paths, indent=1))
        meta.update({"restrict_files": True, "donors_visible": [str(Path(d).resolve()) for d in donors or []]})
    (run_dir / "session.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "preregistration.md").write_text(PREREGISTRATION.format(
        name=run_dir.name, subject=subj_path, digest=meta["subject_digest"], file_sha=meta["subject_file_sha256"],
        practice=prac_path, practice_stem=prac_path.stem, lines=len(items), practice_sha=meta["practice_sha256"], budget=budget))
    (run_dir / "notes.md").write_text(f"# Notes — {run_dir.name}\n\n")
    (run_dir / "program.py").write_text(
        '"""The programmer\'s script. Runs inside the sandbox; only the wsp API and numpy."""\n'
        "from wsp.run import open_session\n\ns = open_session('.')\nprint(s.subject.describe()['parameters'], 'parameters;', s.budget_left, 'passes left')\n")
    (run_dir / "env.txt").write_text(subprocess.run([str(Path(_venv_python()).with_name("pip")), "freeze"], capture_output=True, text=True).stdout)
    print(run_dir)
    print("sandbox:", sandbox_command(run_dir))
    return run_dir


class RunSession(Session):
    """A Session that persists the edited weights next to its log."""

    #: In a replay (``wsp.replay``) the decisions of the original log, in order; keep/revert then
    #: follow the log instead of the current rule, so a session run under an earlier rule
    #: re-executes exactly as it ran. ``None`` outside a replay.
    _replay: list | None = None

    def _replayed(self, call: str, reason: str) -> bool:
        if not self._replay:
            raise RuntimeError(f"replay: {call}() called but the original log has no decision left")
        rec = self._replay.pop(0)
        if call == "revert" and rec["kept"]:
            raise RuntimeError("replay: the program reverts where the original log kept; it diverged")
        if rec["kept"]:
            self._kept_lines = self._last_lines
            self._decide(True, reason, rule="replayed", original_rule=rec.get("rule"))
        else:
            if self._pre_edit_tensors:
                for n, v in self._pre_edit_tensors.items():
                    self.subject.set_tensor(n, v)
            self._decide(False, rec.get("reason") or reason, rule="replayed", original_rule=rec.get("rule"),
                         requested=reason)
        return bool(rec["kept"])

    def keep(self, reason: str = "") -> bool:
        """The harness's keep rule decides (Session.keep); only a kept state is persisted.
        Until 06.11.2026 this wrapper returned None, so a programmer reading the return value
        saw every keep as refused (session 20261106-bern-combined-v1-b10-1, deviations)."""
        kept = self._replayed("keep", reason) if (self._replay is not None and self._last_edit is not None) else super().keep(reason)
        if kept:
            self.subject.save(self.run_dir / f"current{_ext(self.subject)}")
        return kept

    def keep_unmeasured(self, reason: str = "") -> None:
        """Persisted like any kept state. Until 14.11.2026 a budget-0 edit lived in memory only, and
        ``python -m wsp.run freeze`` from another process froze the original weights under a summary
        that counted one kept edit."""
        super().keep_unmeasured(reason)
        self.subject.save(self.run_dir / f"current{_ext(self.subject)}")

    def revert(self, reason: str = "") -> None:
        if self._replay is not None and self._last_edit is not None:
            self._replayed("revert", reason)
        else:
            super().revert(reason)

    def freeze(self) -> dict:
        summary = super().freeze()
        final = self.subject.save(self.run_dir / f"final{_ext(self.subject)}")
        summary["final_file_sha256"] = _file_sha(final)
        meta = json.loads((self.run_dir / "session.json").read_text())
        summary["deviations"] = meta.get("deviations", []) + summary.get("deviations", [])
        summary["subject"] = meta["subject"]; summary["name"] = meta["name"]
        summary["sandbox"] = sandbox_command(self.run_dir)
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary


def open_session(run_dir: str | Path = ".", device: str = "cpu") -> RunSession:
    run_dir = Path(run_dir).resolve()
    if is_frozen(run_dir):
        raise SessionClosed("the run is frozen; `python -m wsp.run reopen <run> --reason ...` reopens it and records a deviation")
    meta = json.loads((run_dir / "session.json").read_text())
    s = _subject(meta["subject"], device=device, meta=meta, run_dir=run_dir)
    if s.digest() != meta["subject_digest"]:
        raise RuntimeError("subject digest differs from session.json; the artefact changed")
    if sha256_file(meta["practice"]) != meta["practice_sha256"]:
        raise RuntimeError("practice list differs from the sha256 in session.json; the registered set changed")
    items = load(meta["practice"])
    sess = RunSession(s, items, run_dir, budget=meta["budget"], seed=meta["seed"], practice_id=meta["practice_sha256"],
                      unit=meta.get("unit", "line"), min_effect=meta.get("min_effect", 0.0), cluster_rule=meta.get("cluster_rule", False))
    replay = run_dir / "replay.json"
    if replay.exists():
        sess._replay = json.loads(replay.read_text())["decisions"]
    cur = run_dir / f"current{_ext(s)}"
    if cur.exists():
        edited = _subject(cur, device=device)
        for name, value in edited.tensors().items():
            if not (value == s.tensors()[name]).all():
                s.set_tensor(name, value)
        sess.note(f"state restored from current.mlmodel (digest {edited.digest()[:12]})")
    return sess


def freeze(run_dir: str) -> dict:
    sess = open_session(run_dir)
    return sess.freeze()


def score_adapter_on_draw(adapter: Path | None, side: Path, out: Path, chunk: int = 32,
                          rows: list[dict] | None = None, extra_args: list[str] = ()) -> dict:
    """The trainer's evaluate_qlora over a frozen page draw, in chunks of ``chunk`` pages with
    card 0 checked before each (#396), resumable (a chunk whose readings exist is skipped).
    Returns the trainer's numbers summed over chunks and wsp.pages metrics on all readings."""
    from wsp import pages, vlm_reference
    from wsp.lora_subject import _wait_for_card
    rows = rows if rows is not None else load(side / "pages.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(rows), chunk):
        stem = out / f"chunk-{i // chunk:03d}"
        if stem.with_suffix(".raw.jsonl").exists():
            continue
        _wait_for_card(24 * 3600)
        draw = stem.with_suffix(".draw.jsonl")
        draw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[i:i + chunk]), encoding="utf-8")
        argv = ["--pages", str(draw), "--data-root", str(side), "--report", str(stem.with_suffix(".json"))]
        argv += (["--adapter", str(adapter)] if adapter else []) + list(extra_args)
        if vlm_reference.main(argv) != 0:
            raise RuntimeError(f"evaluate_qlora failed on {stem.name}; nothing recorded")
    raw = {}
    trainer = {"chars": 0, "errors": 0, "truncated_at_cap": 0, "samples": 0}
    for f in sorted(out.glob("chunk-*.json")):
        if f.name.endswith(".draw.jsonl"):
            continue
        r = json.loads(f.read_text())
        for k in trainer:
            trainer[k] += r.get(k) or 0
        raw.update(pages.read_reference(f.with_suffix(".raw.jsonl")))
    trainer["cer"] = trainer["errors"] / trainer["chars"] if trainer["chars"] else None
    keys = [Path(r["image"]).stem for r in rows]
    own = pages.score([raw[k]["text"] for k in keys], [r["text"] for r in rows], [raw[k]["at_cap"] for k in keys])
    return {"pages": len(rows), "set_sha256": sha256_file(side / "pages.jsonl"), "trainer": trainer,
            "wsp": {k: v for k, v in own.items() if k != "per_page"}, "per_page": own["per_page"], "keys": keys}


def heldout_sets_read(run_dir: Path, summary: dict) -> set[str]:
    """Every held-out set this run has been scored on, from the summary and from the log, across reopens."""
    sets = set(summary.get("heldout_by_set") or {})
    records = [summary] + list(summary.get("heldout_before_reopen") or [])
    for rec in records:
        sets |= set(rec.get("heldout_by_set") or {})
        if rec.get("heldout"):
            sets.add(rec["heldout"].get("set"))
    sets |= {r.get("set") for r in summary.get("heldout_reads") or []}
    sets |= {e.get("set") for e in _log_events(run_dir) if e.get("kind") == "heldout"}
    return sets - {None}


def record_heldout(run_dir: Path, set_name: str, result: dict) -> bool:
    """Write one held-out score into the run's record; returns whether it is the first on that set.

    The first score per set is the result (``heldout_by_set``; the first set stays the headline
    ``heldout``). Any later score on a set already read — also one read before a reopen — goes to
    ``heldout_repeats`` with a deviation: recorded as such, not a result (PROTOCOL §3). Every read is
    appended to ``heldout_reads`` and to ``log.jsonl`` with its time, set hash and size, so the record
    shows that a read came after the freeze and how often (until 14.11.2026 the log held no such event)."""
    run_dir = Path(run_dir)
    if not is_frozen(run_dir):
        raise RuntimeError("freeze the session first: a held-out read comes after the freeze")
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    first = set_name not in heldout_sets_read(run_dir, summary)
    by_set = summary.setdefault("heldout_by_set", {})
    if summary.get("heldout") is not None and summary["heldout"].get("set") not in by_set:
        by_set[summary["heldout"]["set"]] = summary["heldout"]          # records written before 07.11.2026
    if first:
        by_set[set_name] = result                                       # once per held-out set (PROTOCOL)
        if summary.get("heldout") is None:
            summary["heldout"] = result                                 # the first set stays the headline score
    else:
        summary.setdefault("heldout_repeats", []).append(result)
        summary.setdefault("deviations", []).append(f"second held-out evaluation on {set_name}: not a result")
    read = {"t": time.time(), "set": set_name, "repeat": not first, "set_sha256": result.get("set_sha256"),
            "n": result.get("lines", result.get("pages")),
            "final": result.get("final_digest", result.get("final_sha256")),
            "scored_from_cache": result.get("scored_from_cache")}
    summary.setdefault("heldout_reads", []).append(read)
    summary_path.write_text(json.dumps(summary, indent=2))
    with (run_dir / "log.jsonl").open("a") as fh:
        fh.write(json.dumps({"t": read["t"], "kind": "heldout", "budget_used": summary.get("used"),
                             **{k: v for k, v in read.items() if k != "t"}}) + "\n")
    return first


def heldout_adapter(run_dir: Path, set_name: str) -> dict:
    """Score a frozen adapter once on a frozen trainer draw with the trainer's own scorer
    (transformers, greedy, cap 3,072), and with ``wsp.pages`` on the same readings."""
    final = run_dir / "final.adapter"
    if not final.is_dir() or not is_frozen(run_dir):
        raise RuntimeError("freeze the session first (no final.adapter, or the run was reopened)")
    t = time.time()
    res = score_adapter_on_draw(final, ADAPTER_HELDOUT[set_name], run_dir / "readings" / f"heldout_{set_name}")
    result = {"set": set_name, **{k: v for k, v in res.items() if k != "keys"},
              "final_sha256": _file_sha(final), "when": datetime.now(timezone.utc).isoformat(),
              "wall_s": round(time.time() - t, 1)}
    record_heldout(run_dir, set_name, result)
    print(f"held-out {set_name}: trainer CER {result['trainer']['cer']:.4f}, at cap {result['trainer']['truncated_at_cap']} "
          f"of {result['pages']}; wsp CER {result['wsp']['cer']:.4f}, truncated {result['wsp']['truncated_cer']:.4f}")
    return result


def heldout(run_dir: str, set_name: str) -> dict:
    """Score the frozen artefact once on a held-out set, from outside the sandbox."""
    from wsp.metrics import score, per_line_edits
    run_dir = Path(run_dir).resolve()
    if set_name in ADAPTER_HELDOUT:
        return heldout_adapter(run_dir, set_name)
    final = next((p for p in (run_dir / "final.mlmodel", run_dir / "final.trocr") if p.exists()), run_dir / "final.mlmodel")
    if not final.exists() or not is_frozen(run_dir):
        raise RuntimeError("freeze the session first (no final.mlmodel / final.trocr, or the run was reopened)")
    set_path = HELDOUT / f"{set_name}.jsonl"
    if not set_path.exists():
        raise FileNotFoundError(f"{set_path}: held-out sets are built outside phase 0 (none exist yet)")
    items = load(set_path)
    s = _subject(final, meta=json.loads((run_dir / "session.json").read_text()))     # a TrOCR held-out pass runs where the session ran (card 0 or CPU)
    t = time.time()
    set_sha = sha256_file(set_path)
    # a score is a function of (weights, list): reuse it when the same digest was scored on the same list
    # (corrupted-model sessions that end unchanged; docs/CONTROLS_REPORT.md). Not a second evaluation.
    cache = SCORES / f"heldout-{set_name}-{set_sha[:12]}-{s.digest()[:16]}.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached:
        hyps = cached["hyps"]; refs = [x["text"] for x in items]
        assert cached["keys"] == [x["key"] for x in items]
    else:
        hyps = [p.text for p in s.forward(items)]; refs = [x["text"] for x in items]
    m = score(hyps, refs)
    if not cached:
        SCORES.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"digest": s.digest(), "set": set_name, "set_sha256": set_sha, "keys": [x["key"] for x in items],
                                     "hyps": hyps, "metrics": m.as_dict()}, ensure_ascii=False))
    result = {"set": set_name, "set_sha256": set_sha, "scored_from_cache": bool(cached), "lines": len(items), "metrics": m.as_dict(),
              "per_line": per_line_edits(hyps, refs), "final_digest": s.digest(), "when": datetime.now(timezone.utc).isoformat(),
              "wall_s": round(time.time() - t, 1)}
    record_heldout(run_dir, set_name, result)
    (run_dir / "readings").mkdir(exist_ok=True)
    (run_dir / "readings" / f"heldout_{set_name}.jsonl").write_text(
        "".join(json.dumps({"key": i["key"], "hyp": h, "ref": r}, ensure_ascii=False) + "\n" for i, h, r in zip(items, hyps, refs)))
    print(f"held-out {set_name}: CER {m.cer:.4f} WER {m.wer:.4f} collapsed {m.collapsed} ({len(items)} lines)")
    return result


def export(run_dir: str, model_id: str) -> Path:
    """Write the frozen .mlmodel and a registry record in the trainer's trained/<id>/ layout.

    Nothing is copied to the share and nothing is registered: that is phase 4.
    """
    run_dir = Path(run_dir).resolve()
    summary = json.loads((run_dir / "summary.json").read_text())
    meta = json.loads((run_dir / "session.json").read_text())
    final = run_dir / "final.mlmodel"
    if not final.exists():
        raise RuntimeError("freeze the session first")
    out = run_dir / "export" / model_id
    out.mkdir(parents=True, exist_ok=True)
    weights = out / f"{model_id}.mlmodel"
    shutil.copy2(final, weights)
    s = _subject(weights)
    heldout_m = (summary.get("heldout") or {}).get("metrics") or {}
    record = {                                  # fields as trained/<id>/metadata.json of the trainer
        "model_id": model_id, "job_id": meta["name"], "engine": "kraken",
        "code": {"weightspace": _git_rev()},
        "created": datetime.now(timezone.utc).isoformat(),
        "weights": weights.name, "source_weights": str(final),
        "weights_digest": {"files": {weights.name: sha256_file(weights)}, "tensors": s.digest()},
        "metrics": {"cer": heldout_m.get("cer"), "wer": heldout_m.get("wer"), "length_ratio": heldout_m.get("length_ratio"),
                    "measured_on": (summary.get("heldout") or {}).get("set"), "samples": (summary.get("heldout") or {}).get("lines")},
        "request": {"engine": "kraken", "model_id": model_id, "base_model": meta["subject"],
                    "method": "weight-space programming (no gradient)", "budget": summary["budget"], "passes_used": summary["used"],
                    "practice": meta["practice"], "practice_sha256": meta["practice_sha256"],
                    "edits": summary["edits"], "kept": summary["kept"], "diff": str(run_dir / "diff.json")},
        "progress": {"val_accuracy": None},
    }
    (out / "metadata.json").write_text(json.dumps(record, indent=2))
    registry = {"id": model_id, "engine": "kraken", "enabled": False, "base_model": Path(meta["subject"]).stem,
                "task": "htr", "level": "line", "local_path": str(weights), "weights_digest": record["weights_digest"],
                "notes": f"weight-space edit of {Path(meta['subject']).stem}; session {meta['name']}; NOT registered (phase 4 needs an OK)"}
    (out / f"{model_id}.yaml").write_text(_yaml(registry))
    print(out)
    return out


def _git_rev() -> dict:
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return {"commit": rev, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def _yaml(d: dict, indent: int = 0) -> str:
    out = []
    for k, v in d.items():
        pad = "  " * indent
        if isinstance(v, dict):
            out.append(f"{pad}{k}:"); out.append(_yaml(v, indent + 1))
        elif isinstance(v, bool):
            out.append(f"{pad}{k}: {'true' if v else 'false'}")
        elif v is None:
            out.append(f"{pad}{k}: null")
        else:
            out.append(f"{pad}{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, str) else v}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new"); n.add_argument("--subject", required=True); n.add_argument("--practice", required=True)
    n.add_argument("--budget", type=int, required=True); n.add_argument("--id"); n.add_argument("--seed", type=int, default=20261106)
    n.add_argument("--data-root", help="adapters: where the practice pages' images resolve")
    n.add_argument("--spool", help="adapters: pass through a running wsp.vllm_server (A3) instead of evaluate_qlora")
    f = sub.add_parser("freeze"); f.add_argument("run")
    h = sub.add_parser("heldout"); h.add_argument("run"); h.add_argument("--set", required=True)
    e = sub.add_parser("export"); e.add_argument("run"); e.add_argument("--as", dest="model_id", required=True)
    r = sub.add_parser("reopen", help="reopen a frozen run; logged, and a deviation in the next summary")
    r.add_argument("run"); r.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "new":
        new(a.subject, a.practice, a.budget, a.id, a.seed, a.data_root, a.spool)
    elif a.cmd == "freeze":
        s = freeze(a.run); print(json.dumps({k: s[k] for k in ("name", "used", "edits", "kept", "final_digest")}, indent=1))
    elif a.cmd == "heldout":
        heldout(a.run, a.set)
    elif a.cmd == "export":
        export(a.run, a.model_id)
    elif a.cmd == "reopen":
        reopen(Path(a.run), a.reason)
        print(f"{a.run}: reopened; the next freeze records the deviation")


if __name__ == "__main__":
    main()
