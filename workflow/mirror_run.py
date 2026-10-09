"""Mirror run: a second computer works through the generation of a preset from
the other end and writes to ``results-mirrored/<preset>/`` with the same file
names as ``results/<preset>/``.

    python workflow/mirror_run.py --config configs/reduced.yaml --workers 22
    python workflow/mirror_run.py --config configs/reduced.yaml --dry-run

How it works

* Nothing of the primary run is touched: ``results/`` is only read, and this
  script runs the unchanged Snakefile in its own working directory
  (``~/.cache/henonda/mirror-work``, with ``results`` there a symlink to
  ``<repo>/results-mirrored``), so it has its own ``.snakemake`` state and
  lock. The config, and therefore the config hash of every artifact, is the
  same as in the primary run.
* Snakemake picks its jobs in no fixed order, so "the opposite order" is
  implemented as: walk the pairs from the last to the first, pairs with gold
  labels first, then those with long labels, then the others, and each time a
  worker is free give it the
  next pair that the primary run (seen through the synced ``results/`` folder)
  has neither finished nor started tracking to the long or gold horizon.
* A pair is always computed as a whole chain (coarse, orbits, labels,
  replicas, long, gold) by one Snakemake process on one core. When merging,
  copy all the files of a pair from one side, never a mixture: the long run of
  a pair continues the particles of its own labels run.
* Stop with Ctrl-C (or SIGTERM); run the same command again to resume.
  Tracking jobs resume from their checkpoints under
  ``results-mirrored/<preset>/ckpt``.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path.home() / ".cache" / "henonda" / "mirror-work"
MIRROR = REPO / "results-mirrored"
# Per-pair jobs need only the pair table; the other shared files take minutes on
# one core and are built by the first free worker, next to the pairs.
SHARED_FIRST = ["pairs.parquet"]
SHARED_REST = ["modulation.json", "map_features.parquet"]


def _detach() -> None:
    """Own process group (one signal reaches a job and its children), and an
    interrupt if this script dies without stopping its jobs (Linux)."""
    os.setsid()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGINT)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def say(msg: str) -> None:
    try:  # a closed terminal or pipe must never stop the run or its shutdown
        print(f"[mirror {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    except OSError:
        pass


def targets(pair: str, is_long: bool, is_gold: bool) -> list[str]:
    """Final files of one pair, relative to the preset directory."""
    out = [f"orbits/{pair}.parquet", f"replicas/{pair}.npz"]
    if is_long:
        out.append(f"long/{pair}.npz")
    if is_gold:
        out.append(f"gold/{pair}.npz")
    return out


def primary_state(primary: Path, pair: str, files: list[str]) -> str:
    """``done``, ``tracking`` (a long or gold checkpoint or output exists) or ``open``."""
    if all((primary / f).exists() for f in files):
        return "done"
    for stage in ("long", "gold"):
        if (primary / "ckpt" / stage / pair).exists() or (primary / stage / f"{pair}.npz").exists():
            return "tracking"
    return "open"


def snakemake_cmd(config: Path, files: list[str], preset: str) -> list[str]:
    exe = Path(sys.executable).with_name("snakemake")
    return [str(exe) if exe.exists() else "snakemake", "-s", str(REPO / "workflow" / "Snakefile"),
            "--directory", str(WORK), "--configfile", str(config), "--cores", "1", "--nolock",
            "--rerun-incomplete", "--retries", "1", "--printshellcmds", "--show-failed-logs",
            "--latency-wait", "30", *[f"results/{preset}/{f}" for f in files]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="preset YAML, e.g. configs/reduced.yaml")
    ap.add_argument("--workers", type=int, default=1, help="pairs processed at the same time")
    ap.add_argument("--dry-run", action="store_true", help="print the order and what would be skipped")
    ap.add_argument("--skip", nargs="*", default=[], metavar="PAIR",
                    help="pairs never to run here (e.g. handed over to the primary run)")
    ap.add_argument("--only-long", action="store_true",
                    help="only pairs with long or gold labels (the others are cheap for the primary run)")
    args = ap.parse_args()

    from henonda.config import load_config
    from henonda.design import build_pairs

    config = Path(args.config).resolve()
    cfg = load_config(config)
    primary = REPO / cfg.results_dir
    mirror = MIRROR / cfg.name
    pairs = build_pairs(cfg)
    rows = list(zip(pairs.pair_id, pairs["long"], pairs["gold"]))[::-1]
    # gold pairs first: a gold job is one core for ten times a long run, so it sets the end date
    order = ([r for r in rows if r[2]] + [r for r in rows if r[1] and not r[2]]
             + [r for r in rows if not (r[1] or r[2])])

    if args.only_long:
        order = [r for r in order if r[1] or r[2]]
    order = [r for r in order if r[0] not in set(args.skip)]

    def started_here(pair: str) -> bool:
        """This mirror already tracked part of the pair's long or gold stage: finish it even
        if the primary run has started the same pair since."""
        return any((mirror / "ckpt" / st / pair).exists() or (mirror / st / f"{pair}.npz").exists()
                   for st in ("long", "gold"))

    if args.dry_run:
        counts = {"run": 0, "done": 0, "tracking": 0, "mirror has it": 0}
        first = []
        for pair, is_long, is_gold in order:
            files = targets(pair, is_long, is_gold)
            if all((mirror / f).exists() for f in files):
                counts["mirror has it"] += 1
                continue
            state = primary_state(primary, pair, files)
            if state == "tracking" and started_here(pair):
                state = "open"
            counts["run" if state == "open" else state] += 1
            if state == "open" and len(first) < 12:
                first.append(pair + ("(gold)" if is_gold else "(long)" if is_long else ""))
        say(f"{len(order)} pairs: {counts['run']} to run here, {counts['done']} finished and "
            f"{counts['tracking']} in long/gold tracking in {primary}, "
            f"{counts['mirror has it']} already in {mirror}")
        say("first pairs: " + " ".join(first))
        return 0

    WORK.mkdir(parents=True, exist_ok=True)
    MIRROR.mkdir(exist_ok=True)
    link = WORK / "results"
    if link.is_symlink() and link.resolve() != MIRROR.resolve():
        link.unlink()
    if not link.exists():
        link.symlink_to(MIRROR)
    log_dir = mirror / "logs" / "mirror"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}

    say(f"mirror of {primary} in {mirror}, {args.workers} workers, working directory {WORK}")
    with open(log_dir / "_shared.log", "a") as logf:
        res = subprocess.run(snakemake_cmd(config, SHARED_FIRST, cfg.name), env=env, stdout=logf,
                             stderr=subprocess.STDOUT)
    if res.returncode != 0:
        say(f"the pair table could not be built: see {log_dir / '_shared.log'}")
        return 1

    lock = threading.Lock()
    stop = threading.Event()
    running: dict[str, subprocess.Popen] = {}
    stats = {"done": 0, "failed": 0, "skipped": 0}
    queue = iter(order)
    shared = [] if all((mirror / f).exists() for f in SHARED_REST) else [("_shared", SHARED_REST)]

    def next_pair():
        with lock:
            if shared:
                return shared.pop()
            for pair, is_long, is_gold in queue:
                files = targets(pair, is_long, is_gold)
                if all((mirror / f).exists() for f in files):
                    continue
                state = primary_state(primary, pair, files)
                if state == "done" or (state == "tracking" and not started_here(pair)):
                    stats["skipped"] += 1
                    continue
                return pair, files
        return None

    def worker():
        while not stop.is_set():
            item = next_pair()
            if item is None:
                return
            pair, files = item
            t0 = time.time()
            with open(log_dir / f"{pair}.log", "a") as logf:
                proc = subprocess.Popen(snakemake_cmd(config, files, cfg.name), env=env, stdout=logf,
                                        stderr=subprocess.STDOUT, preexec_fn=_detach)
                with lock:
                    running[pair] = proc
                code = proc.wait()
            with lock:
                running.pop(pair, None)
                if not stop.is_set():
                    stats["done" if code == 0 else "failed"] += 1
            if code != 0 and not stop.is_set():
                say(f"FAILED {pair} (exit {code}): see {log_dir / (pair + '.log')}")
            elif code == 0:
                say(f"done {pair} in {time.time() - t0:.0f} s "
                    f"({stats['done']} done, {stats['failed']} failed, {stats['skipped']} left to the primary run)")

    def on_signal(signum, _frame):
        if stop.is_set():
            return
        stop.set()
        with lock:
            for proc in running.values():
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        say("stopping: the running jobs were interrupted (their checkpoints stay in place)")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
    say(f"finished: {stats['done']} pairs done, {stats['failed']} failed, "
        f"{stats['skipped']} left to the primary run" + (" (interrupted)" if stop.is_set() else ""))
    return 1 if stats["failed"] or stop.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
