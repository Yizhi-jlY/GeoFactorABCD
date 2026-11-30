"""Append-only, resumable checkpoints for long-running experiment sweeps.

Motivation: the lf2 jobs currently rely on tmux + log files only. If a process
is killed mid-sweep, the whole method/scene matrix has to be recomputed. This
module provides checkpoint-level recovery without changing any numerical code.

Design rules
------------
* One JSON object per line in ``checkpoint.jsonl``. Each (method, scene) result
  is appended immediately after it finishes, then flushed and fsynced.
* ``checkpoint_state.json`` holds a small summary and is rewritten atomically
  (write tmp + os.replace), so a crash never leaves a half-written state file.
* The run ``spec`` is pinned by a SHA-256 fingerprint. Loading a checkpoint
  produced by a different spec is REFUSED, never silently merged.
* A truncated or corrupt line (crash during append) is ignored on load and
  counted in ``corrupt_lines``. The clean, parsed records are then atomically
  compacted back into the log, so a later append cannot concatenate onto a
  half-written line. The sweep resumes only the missing keys.
* This module records results, it does not compute them. A failed scene is also
  checkpointed (with its error row) so a deterministic failure is not retried
  forever; the failure stays visible in the final rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

STATE_NAME = "checkpoint_state.json"
LOG_NAME = "checkpoint.jsonl"


class CheckpointSpecMismatch(RuntimeError):
    """Raised when a checkpoint directory belongs to a different run spec."""


def spec_fingerprint(spec):
    """Stable SHA-256 over a JSON-serialisable run specification."""
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def item_key(method, split, scene):
    """Stable identity of one work item in a sweep."""
    return f"{method}|{split}|{scene}"


class RunCheckpoint:
    """Append-only checkpoint store for a (method x scene) sweep."""

    def __init__(self, root, spec):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.spec = dict(spec)
        self.fingerprint = spec_fingerprint(self.spec)
        self.log_path = self.root / LOG_NAME
        self.state_path = self.root / STATE_NAME
        self.records = {}
        self._log_entries = []
        self.corrupt_lines = 0
        self.n_appended = 0
        self._compacted_on_load = False
        self._load()
        if self.corrupt_lines:
            self._compact_log()
        self._write_state()

    # ------------------------------------------------------------------ load
    def _load(self):
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf8"))
            except (ValueError, OSError):
                state = {}
            pinned = state.get("fingerprint")
            if pinned and pinned != self.fingerprint:
                raise CheckpointSpecMismatch(
                    f"checkpoint {self.root} is pinned to {pinned[:12]}..., "
                    f"current spec is {self.fingerprint[:12]}...")
        if not self.log_path.exists():
            return
        with self.log_path.open("r", encoding="utf8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = rec["key"]
                    row = rec["row"]
                    ts = rec.get("ts_utc")
                except (ValueError, KeyError, TypeError):
                    # A crash can leave a partial line. Ignore it, but report
                    # the count so the recovery is auditable.
                    self.corrupt_lines += 1
                    continue
                self.records[key] = row
                self._log_entries.append({"key": key, "row": row, "ts_utc": ts})

    def _compact_log(self):
        """Atomically rewrite the log with only the clean, parsed records."""
        tmp = self.log_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf8") as f:
            for entry in self._log_entries:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(self.log_path))
        self._compacted_on_load = True

    # -------------------------------------------------------------- persistence
    def _write_state(self):
        state = {
            "fingerprint": self.fingerprint,
            "spec": self.spec,
            "n_items": len(self.records),
            "n_failed": sum(1 for r in self.records.values()
                            if isinstance(r, dict) and "error" in r),
            "corrupt_lines_on_load": self.corrupt_lines,
            "compacted_on_load": self._compacted_on_load,
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "log": LOG_NAME,
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True),
                       encoding="utf8")
        os.replace(str(tmp), str(self.state_path))

    def record(self, key, row):
        """Append one finished work item. Re-recording the same key overwrites it."""
        rec = {"key": key, "row": row,
               "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self.log_path.open("a", encoding="utf8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = row
        self._log_entries.append({"key": key, "row": row, "ts_utc": rec["ts_utc"]})
        self.n_appended += 1
        self._write_state()
        return self.n_appended

    # ------------------------------------------------------------------- query
    def is_done(self, key):
        return key in self.records

    def get_row(self, key):
        return self.records[key]

    def done_count(self):
        return len(self.records)

    def state(self):
        return json.loads(self.state_path.read_text(encoding="utf8"))
