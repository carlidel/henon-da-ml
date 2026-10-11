"""Progress reporting, ETAs and job records.

Every pipeline job logs with timestamps (INFO by default) to its log file
under ``results/<preset>/logs/``; long loops report progress with a rate and
an ETA through :class:`Progress`. Every finished job writes a small record to
``results/<preset>/progress/<stage>/<id>.json`` (start, end, seconds, host,
context), which ``henonda status`` uses to estimate the remaining time of the
whole pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level=logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATEFMT, force=True)
    for noisy in ("jax", "absl", "numba", "matplotlib", "xobjects", "xtrack", "xpart", "xdeps"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "unknown"
    seconds = int(round(seconds))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d {h:02d}h {m:02d}m"
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


class Progress:
    """Rate and ETA of a loop of ``total`` units; logs at most every ``every_s``
    seconds (and always at the end)."""

    def __init__(self, name: str, total: float, unit: str = "", logger=None, every_s=30.0,
                 start: float = 0.0):
        self.name, self.total, self.unit = name, float(total), unit
        self.log = logger or logging.getLogger("henonda.progress")
        self.every_s = every_s
        self.t0 = time.time()
        self.start = float(start)  # units already done before this process (resume)
        self.last = 0.0

    def update(self, done: float, extra: str = "", force: bool = False) -> None:
        now = time.time()
        if not force and done < self.total and now - self.last < self.every_s:
            return
        self.last = now
        elapsed = now - self.t0
        new = done - self.start
        rate = new / elapsed if elapsed > 0 and new > 0 else None
        eta = (self.total - done) / rate if rate else None
        pct = 100.0 * done / self.total if self.total else 100.0
        rate_s = f"{rate:.3g} {self.unit}/s" if rate else "rate n/a"
        self.log.info("%s: %s/%s %s (%.1f%%), elapsed %s, %s, ETA %s%s", self.name,
                      _num(done), _num(self.total), self.unit, pct, fmt_duration(elapsed), rate_s,
                      fmt_duration(eta) if done < self.total else "0s",
                      f", {extra}" if extra else "")


def _num(v: float) -> str:
    return f"{int(v):,}" if float(v).is_integer() else f"{v:.3g}"


# ---------------------------------------------------------------- job records
def record_path(results_dir, stage: str, ident: str) -> Path:
    return Path(results_dir) / "progress" / stage / f"{ident}.json"


def write_record(results_dir, stage: str, ident: str, start: float, end: float, context: str,
                 status: str = "done", extra: dict | None = None) -> None:
    path = record_path(results_dir, stage, ident)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"stage": stage, "id": ident, "start": start, "end": end, "seconds": end - start,
            "host": socket.gethostname(), "pid": os.getpid(), "context": context,
            "status": status, **(extra or {})}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def read_records(results_dir) -> list[dict]:
    root = Path(results_dir) / "progress"
    out = []
    for p in root.glob("*/*.json"):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    # the job records of the stages packed into the HDF5 archive of the results directory
    from henonda import archive

    seen = {(r.get("stage"), r.get("id")) for r in out}
    out += [r for r in archive.progress_records(results_dir)
            if (r.get("stage"), r.get("id")) not in seen]
    return out
