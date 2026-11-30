"""A session: hypotheses first, edits logged, passes budgeted, one freeze."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from wsp import diff as diffmod
from wsp.metrics import Metrics, score, per_line_edits, bootstrap_delta
from wsp.subject import Subject


class BudgetExhausted(RuntimeError):
    pass


class SessionClosed(RuntimeError):
    pass


def keep_rule(vs_kept: dict | None, min_effect: float = 0.0, unit: str = "line",
              last_at_cap: int | None = None, kept_at_cap: int | None = None, cluster: bool = False) -> tuple[bool, str]:
    """The keep rule of PROTOCOL §3 as a function of what a pass logged: the paired interval of
    CER(after) − CER(last kept) (``vs_kept``), the session's ``min_effect`` and, for page sessions,
    the pages at the cap. Returns (ok, reason). ``Session.keep_allowed`` and the check of the committed
    logs (``python -m wsp.logcheck``) both call it, so a logged decision can be re-derived.

    ``cluster`` (a session with ``cluster_rule``, the TrOCR track): the rule reads the page-clustered
    interval ``ci95_cluster`` instead of the line-level ``ci95``; a pass that logged none is refused.

    An interval that is not a number is refused (until 14.11.2026 it passed: every comparison with
    NaN is false), and so is one computed on no line."""
    if vs_kept is None:
        return False, "no pass since the edit"
    if cluster and vs_kept.get("ci95_cluster") is None:
        return False, "no page-clustered interval"
    lo, hi = vs_kept["ci95_cluster"] if cluster else vs_kept["ci95"]
    delta = vs_kept["delta_cer"]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (lo, hi, delta)):
        return False, "interval is not a number"
    if vs_kept.get("rule_lines") == 0 or vs_kept.get("lines") == 0:
        return False, "no line to judge on"
    if lo > 0:
        return False, "CER rose"
    if hi >= -min_effect or delta >= 0:
        return False, "interval contains 0" if min_effect == 0 else f"interval reaches -{min_effect}"
    if unit == "page" and last_at_cap is not None and kept_at_cap is not None and last_at_cap > kept_at_cap:
        return False, f"pages at the cap rose ({kept_at_cap} -> {last_at_cap})"
    return True, ""


def _log_events(run_dir: Path) -> list[dict]:
    log = Path(run_dir) / "log.jsonl"
    return [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []


def is_frozen(run_dir: Path) -> bool:
    """A run is frozen when its log's last ``freeze`` has no ``reopen`` after it. The log is the record:
    until 14.11.2026 the frozen state lived in memory, and a new process could go on editing."""
    state = False
    for e in _log_events(run_dir):
        if e.get("kind") == "freeze":
            state = True
        elif e.get("kind") == "reopen":
            state = False
    return state


def reopen(run_dir: Path, reason: str) -> dict:
    """Reopen a frozen run. A deliberate act from outside the session (``python -m wsp.run reopen``):
    it is logged, the next freeze lists it under ``deviations``, and held-out reads made before it
    stay on record (a later read of the same set is a repeat, PROTOCOL §3)."""
    if not reason.strip():
        raise ValueError("a reopen needs a reason; it becomes a deviation in the summary")
    if not is_frozen(run_dir):
        raise RuntimeError("the run is not frozen")
    e = {"t": time.time(), "kind": "reopen", "reason": reason}
    with (Path(run_dir) / "log.jsonl").open("a") as fh:
        fh.write(json.dumps(e) + "\n")
    return e


@dataclass
class Session:
    subject: Subject
    practice: Sequence[dict]            # items with "key" and "text" (reference)
    run_dir: Path
    budget: int = 25
    seed: int = 20261106
    practice_id: str = ""               # sha256 of the line list, from preregistration
    min_effect: float = 0.0             # PROTOCOL §3 (06.11.2026): keep only if the 95 % interval of
                                        # CER(after) − CER(last kept) lies entirely below −min_effect
    rule_resamples: int = 2000          # resamples for that interval (PROTOCOL §5)
    cluster_rule: bool = False          # TrOCR track (docs/TROCR_STAGE3_PREREG.md): the keep rule reads the page-clustered interval
                                        # (``ci95_cluster``, pages of ``wsp.metrics.page_of``) instead of the line-level one
    unit: str = "line"                  # "page" for VLM subjects: page edits, page metrics and the cap
                                        # condition (docs/PHASE5_PLAN.md P5.5: at-cap count must not rise)
    _log: list[dict] = field(default_factory=list, init=False)
    _used: int = field(default=0, init=False)
    _closed: bool = field(default=False, init=False)
    _start_tensors: dict = field(default_factory=dict, init=False)
    _last_edit: dict | None = field(default=None, init=False)
    _pre_edit_tensors: dict | None = field(default=None, init=False)
    _baseline: Metrics | None = field(default=None, init=False)
    _last_lines: list | None = field(default=None, init=False)
    _baseline_lines: list | None = field(default=None, init=False)
    _kept_lines: list | None = field(default=None, init=False)      # per-line edits of the last kept state
    _vs_kept: dict | None = field(default=None, init=False)         # bootstrap of the last pass vs that state
    _measured_since_edit: bool = field(default=False, init=False)
    _kept_at_cap: int | None = field(default=None, init=False)
    _last_at_cap: int | None = field(default=None, init=False)
    _baseline_dict: dict | None = field(default=None, init=False)   # baseline metrics of a reopened session
    _log_offset: int = field(default=0, init=False)                 # events already in log.jsonl (earlier processes)
    _start_digest: str = field(default="", init=False)

    def __post_init__(self):
        self.run_dir = Path(self.run_dir)
        keys = [item.get("key") for item in self.practice]
        if len(set(keys)) != len(keys):
            raise ValueError(f"practice set has duplicate keys ({len(keys) - len(set(keys))} of {len(keys)} lines)")
        if not any((item.get("text") or "").strip() for item in self.practice):
            raise ValueError("practice set has no reference text")
        if is_frozen(self.run_dir):
            raise SessionClosed("the run is frozen (log.jsonl); `python -m wsp.run reopen <run> --reason ...` "
                                "reopens it and records a deviation")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_offset = len(_log_events(self.run_dir))
        self._start_tensors = {k: v.copy() for k, v in self.subject.tensors().items()}
        self._start_digest = self.subject.digest()
        counter = self.run_dir / "budget.json"
        if counter.exists():
            self._used = json.loads(counter.read_text())["used"]
        state = self.run_dir / "state.json"
        if state.exists():                         # the reference states, across processes
            st = json.loads(state.read_text())
            self._baseline_lines = [tuple(x) for x in st["baseline_lines"]]
            self._kept_lines = [tuple(x) for x in st["kept_lines"]]
            self._kept_at_cap = st.get("kept_at_cap")
            self._baseline_dict = st.get("baseline_metrics")
        self._event("start", budget=self.budget, used=self._used, digest=self._start_digest,
                    practice_lines=len(self.practice), practice_id=self.practice_id,
                    describe=self.subject.describe())

    # -- logging --------------------------------------------------------
    def _save_state(self) -> None:
        """Per-line edits of the baseline and of the last kept state, so a session reopened in a
        new process compares against them. Until 07.11.2026 they lived in memory only, and a
        reopened session took its next pass as both (session 20261107-kurrent-page-v2-b10-1)."""
        (self.run_dir / "state.json").write_text(json.dumps(
            {"baseline_lines": self._baseline_lines, "kept_lines": self._kept_lines,
             "kept_at_cap": self._kept_at_cap,
             "baseline_metrics": self._baseline.as_dict() if self._baseline else self._baseline_dict}))

    def _event(self, kind: str, **fields) -> dict:
        if self._closed:
            raise SessionClosed("session is frozen")
        e = {"t": time.time(), "kind": kind, "budget_used": self._used, **fields}
        self._log.append(e)
        with (self.run_dir / "log.jsonl").open("a") as fh:
            fh.write(json.dumps(e, default=_jsonable) + "\n")
        return e

    @property
    def budget_left(self) -> int:
        return self.budget - self._used

    # -- the protocol ---------------------------------------------------
    def _last_id(self) -> int:
        """Position of the last event in log.jsonl. Until 14.11.2026 ids counted this process's events
        only, so they repeated when a session ran as several programs."""
        return self._log_offset + len(self._log) - 1

    def _restore(self) -> None:
        if self._pre_edit_tensors:
            for n, v in self._pre_edit_tensors.items():
                self.subject.set_tensor(n, v)

    def hypothesis(self, text: str, prediction: str, edit_class: str | None = None) -> int:
        self._event("hypothesis", text=text, prediction=prediction, edit_class=edit_class)
        return self._last_id()

    def note(self, text: str) -> None:
        self._event("note", text=text)

    def edit(self, op: str, names: Sequence[str], hypothesis: int | None = None,
             per_tensor: dict[str, dict] | None = None, **kwargs) -> int:
        """One edit = one op over the named tensors, decided on as a whole. ``per_tensor``
        gives arguments that differ by tensor (a block transplant needs one donor array
        per tensor); they are merged over the shared ``kwargs``."""
        if self._closed:
            raise SessionClosed("session is frozen")
        if self._last_edit is not None:
            raise RuntimeError("decide on the previous edit (keep/revert) first")
        per_tensor = per_tensor or {}
        unknown = set(per_tensor) - set(names)
        if unknown:
            raise KeyError(f"per_tensor names not in names: {sorted(unknown)}")
        self._pre_edit_tensors = {n: self.subject.tensors()[n].copy() for n in names}
        # all or nothing: an op that raises on the third tensor leaves the first two as they were
        # (until 14.11.2026 they stayed edited, unlogged and with nothing to revert)
        try:
            if per_tensor:
                for n in names:
                    self.subject.apply(op, [n], **{**kwargs, **per_tensor.get(n, {})})
            else:
                self.subject.apply(op, names, **kwargs)
            self._last_edit = self._event("edit", op=op, names=list(names), hypothesis=hypothesis,
                                          args={k: _summ(v) for k, v in kwargs.items()},
                                          per_tensor={n: {k: _summ(v) for k, v in a.items()} for n, a in per_tensor.items()} or None,
                                          digest=self.subject.digest())
        except Exception as exc:
            self._restore()
            self._pre_edit_tensors = None
            self._event("edit_failed", op=op, names=list(names), hypothesis=hypothesis,
                        error=f"{type(exc).__name__}: {exc}", digest=self.subject.digest())
            raise
        self._measured_since_edit = False
        self._vs_kept = None
        return self._last_id()

    def unseen_by(self, *donors: str) -> list[bool]:
        """Mask of the practice lines no named donor was trained on (PROTOCOL §2, donor rule). Items carry
        ``seen_by``: a list of model ids that trained on that line; absent = unknown = treated as seen."""
        return [all(d not in (it.get("seen_by") if it.get("seen_by") is not None else [d]) for d in donors)
                for it in self.practice]

    def measure(self, label: str = "", rule_mask: Sequence[bool] | None = None) -> Metrics:
        """One counted pass over the whole practice set. ``rule_mask`` (donor rule, PROTOCOL §2): the keep
        rule's paired interval is computed on the masked lines only; the metrics are still those of all lines."""
        if self._closed:
            raise SessionClosed("session is frozen")
        if self._used >= self.budget:
            raise BudgetExhausted(f"budget of {self.budget} passes used")
        # Everything that can be refused is refused before the pass is spent.
        sel = None
        if rule_mask is not None:
            if len(rule_mask) != len(self.practice):
                raise ValueError("rule_mask must have one entry per practice line")
            sel = [i for i, k in enumerate(rule_mask) if k]
            if not sel or not any((self.practice[i].get("text") or "").strip() for i in sel):
                raise ValueError("rule_mask leaves no practice line to judge on: the donor has seen all of them, "
                                 "and such an edit is not tried (PROTOCOL §2.7)")
        if self._baseline_lines is None:
            # The first pass is the baseline and the first kept state: it must read the start weights.
            # Until 14.11.2026 a pending edit was measured as the baseline and stayed the reference
            # after it was undone.
            if self._last_edit is not None:
                raise RuntimeError("the first pass is the baseline (C0): decide on the pending edit first")
            if self.subject.digest() != self._start_digest:
                raise RuntimeError("the first pass is the baseline (C0) and must be measured on the start digest; "
                                   "the weights were changed outside edit()")
        # Counted once the forward has returned readings: a pass refused before it started
        # (card 0 full, a trainer job waiting) or one that crashed gave the programmer
        # nothing. Until 07.11.2026 the count came first (session 20261107-kurrent-page-v2-b10-1).
        preds = self.subject.forward(self.practice)
        self._used += 1
        (self.run_dir / "budget.json").write_text(json.dumps({"used": self._used, "budget": self.budget}))
        # the pass is spent; until its interval exists no earlier interval may decide a keep
        self._measured_since_edit = False
        self._vs_kept = None
        try:
            return self._score_pass(preds, label, sel)
        except Exception as exc:
            self._event("pass_failed", label=label, error=f"{type(exc).__name__}: {exc}", digest=self.subject.digest())
            raise

    def _score_pass(self, preds, label: str, sel: list[int] | None) -> Metrics:
        if len(preds) != len(self.practice):
            raise ValueError(f"{len(preds)} readings for {len(self.practice)} practice lines")
        hyps = [p.text for p in preds]
        refs = [item["text"] for item in self.practice]
        m = score(hyps, refs)
        page = None
        if self.unit == "page":
            from wsp import pages
            page = pages.score(hyps, refs, [bool((p.extra or {}).get("at_cap")) for p in preds])
            lines = page.pop("per_page")
            self._last_at_cap = page["at_cap"]
            if self._kept_at_cap is None:
                self._kept_at_cap = page["at_cap"]
        else:
            lines = per_line_edits(hyps, refs)
        readings = self.run_dir / "readings"
        readings.mkdir(exist_ok=True)
        (readings / f"pass_{self._used:03d}.jsonl").write_text(
            "".join(json.dumps({"key": p.key, "text": p.text, "extra": p.extra}) + "\n" for p in preds))
        if self._baseline_lines is None:
            self._baseline, self._baseline_lines = m, lines
        if self._kept_lines is None:
            self._kept_lines = lines               # the first pass is the first kept state
        self._save_state()
        self._last_lines = lines
        cl = None
        if self.cluster_rule:                      # TrOCR track: the page of each line, for the clustered interval
            from wsp.metrics import page_of
            cl = [page_of(item["key"]) for item in self.practice]
        if sel is not None:
            vs_kept = bootstrap_delta([self._kept_lines[i] for i in sel], [lines[i] for i in sel],
                                      resamples=self.rule_resamples, seed=self.seed,
                                      clusters=[cl[i] for i in sel] if cl else None)
            vs_kept["rule_lines"] = len(sel)
        else:
            vs_kept = bootstrap_delta(self._kept_lines, lines, resamples=self.rule_resamples, seed=self.seed, clusters=cl)
        self._event("pass", label=label, metrics=m.as_dict(), digest=self.subject.digest(),
                    vs_baseline=bootstrap_delta(self._baseline_lines, lines, resamples=500, seed=self.seed),
                    vs_kept=vs_kept, **({"page": page} if page else {}))
        self._vs_kept = vs_kept
        self._measured_since_edit = True
        return m

    def keep_allowed(self) -> tuple[bool, str]:
        """The keep rule of PROTOCOL §3: a pass since the edit, CER down against the last kept
        state, and the 95 % paired interval entirely below −min_effect. Returns (ok, reason)."""
        if not self._measured_since_edit or self._vs_kept is None:
            return False, "no pass since the edit"
        return keep_rule(self._vs_kept, self.min_effect, self.unit, self._last_at_cap, self._kept_at_cap,
                         cluster=self.cluster_rule)

    def keep(self, reason: str = "") -> bool:
        """Keep the last edit if the rule allows it; otherwise the edit is undone and a
        ``decision`` with ``kept: false`` and the rule's reason is logged. Returns whether it was kept."""
        if self._last_edit is None:                 # no pending edit: keep() after keep()/revert(), or before any edit
            return self._refuse("keep", reason)
        ok, why = self.keep_allowed()
        if not ok:
            self._restore()
            self._decide(False, why, requested=reason, rule="refused")
            return False
        self._kept_lines = self._last_lines
        self._kept_at_cap = self._last_at_cap
        self._save_state()
        self._decide(True, reason, rule="met")
        return True

    def keep_unmeasured(self, reason: str = "") -> None:
        """Budget 0 only (the blind programmer, PROTOCOL §4 C6): no pass is possible, so no rule can be
        applied; the edit stands as written. Refused when the session has any budget."""
        if self.budget != 0:
            raise RuntimeError("keep_unmeasured is for budget-0 sessions")
        self._decide(True, reason, rule="unmeasured (budget 0)")

    def revert(self, reason: str = "") -> None:
        if self._last_edit is None:                 # stage 4 (docs/TROCR_STAGE4_PLAN.md section 7): a refusal that is logged, not a crash.
            self._refuse("revert", reason)          # keep() that is refused has already undone the edit; reverting it again crashed one session (p01, R17)
            return
        self._restore()
        self._decide(False, reason)

    def _refuse(self, call: str, reason: str) -> bool:
        """``keep``/``revert`` with no edit waiting for a decision: nothing changes, the refusal is logged, the program goes on (keep returns False)."""
        self._event("refusal", call=call, reason=reason,
                    why="no edit is waiting for a decision (it was already kept, refused by the rule, or reverted); nothing was changed")
        return False

    def _decide(self, kept: bool, reason: str, **extra) -> None:
        if self._last_edit is None:
            raise RuntimeError("no edit to decide on")
        self._event("decision", kept=kept, reason=reason, edit=self._last_edit.get("op"),
                    digest=self.subject.digest(), vs_kept=self._vs_kept, min_effect=self.min_effect, **extra)
        self._last_edit = None
        self._pre_edit_tensors = None

    def freeze(self) -> dict:
        if self._closed:
            raise SessionClosed("session is frozen")
        if self._last_edit is not None:
            raise RuntimeError("decide on the last edit before freezing")
        # the whole session, from the file: each program runs in a process of its own
        full = _log_events(self.run_dir)
        # A freeze after a reopen must not forget what the first freeze was followed by: the held-out
        # results of the earlier final state move aside, the list of reads is carried on, and the reopen
        # is a deviation. Until 14.11.2026 the summary was rewritten with ``heldout: None`` and the next
        # held-out read was recorded as the first.
        prev_path = self.run_dir / "summary.json"
        prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
        before = list(prev.get("heldout_before_reopen", []))
        carried = {k: prev[k] for k in ("heldout", "heldout_by_set", "heldout_repeats") if prev.get(k)}
        if carried:
            before.append({"final_digest": prev.get("final_digest"), **carried})
        deviations = [f"reopened after a freeze: {e.get('reason', '')}" for e in full if e.get("kind") == "reopen"]
        sparse = diffmod.sparse_diff(self._start_tensors, self.subject.tensors())
        diffmod.save_sparse_diff(sparse, self.run_dir / "diff.json")
        cmp = diffmod.compare(self._start_tensors, self.subject.tensors())
        summary = {
            "budget": self.budget, "used": self._used, "seed": self.seed,
            "keep_rule": {"min_effect": self.min_effect, "resamples": self.rule_resamples,
                          "interval": "page-clustered" if self.cluster_rule else "line level",
                          "rule": "95 % paired interval of CER(after) - CER(last kept) below -min_effect"},
            "practice_lines": len(self.practice), "practice_id": self.practice_id,
            "start_digest": full[0]["digest"], "final_digest": self.subject.digest(),
            "edits": sum(1 for e in full if e["kind"] == "edit"),
            "kept": sum(1 for e in full if e["kind"] == "decision" and e["kept"]),
            "baseline": self._baseline.as_dict() if self._baseline else self._baseline_dict,
            "last_pass": next((e["metrics"] for e in reversed(full) if e["kind"] == "pass"), None),
            "changed_tensors": {k: v for k, v in cmp.items() if v.get("changed")},
            "heldout": None, "deviations": deviations,
        }
        if before:
            summary["heldout_before_reopen"] = before
        if prev.get("heldout_reads"):
            summary["heldout_reads"] = prev["heldout_reads"]
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable))
        self._event("freeze", summary_written=True)
        self._closed = True
        return summary


def _summ(v):
    if isinstance(v, np.ndarray):
        return {"array": list(v.shape), "norm": float(np.linalg.norm(v))}
    return v


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
