"""``henonda run``: resumable Snakemake driver for long runs on a personal computer.

* Clears a stale Snakemake lock (left by a crash or a power cut) when no other
  Snakemake process is running.
* Runs Snakemake with ``--rerun-incomplete --keep-going --retries 1`` so an
  interrupted run resumes: finished files are kept, half-written outputs are
  redone, and tracking jobs restart from their last checkpoint.
* Streams Snakemake's output to the console and to
  ``results/<preset>/logs/run_<timestamp>.log``, and prints a ``henonda
  status`` summary (progress per stage, running jobs, ETA) at start, every
  ``--status-every`` seconds and at the end.
* Ctrl-C stops Snakemake cleanly; rerunning the same command resumes.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from henonda.config import REPO_ROOT, load_config


def _other_snakemake_running() -> bool:
    try:
        out = subprocess.run(["pgrep", "-f", "bin/snakemake"], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    pids = [int(p) for p in out.stdout.split() if p.strip().isdigit()]
    return any(p != os.getpid() for p in pids)


def _snakemake_exe() -> str:
    exe = Path(sys.executable).with_name("snakemake")
    return str(exe) if exe.exists() else "snakemake"


def build_command(args) -> list[str]:
    cmd = [_snakemake_exe(), *args.targets, "--configfile", args.config, "--cores", str(args.cores),
           "--rerun-incomplete", "--keep-going", "--retries", "1", "--printshellcmds",
           "--show-failed-logs", "--latency-wait", "30"]
    if args.gpu_slots:
        cmd += ["--resources", f"gpu_slots={args.gpu_slots}"]
    if args.context:
        cmd += ["--config", f"context={args.context}"]
    if args.dry_run:
        cmd += ["--dry-run"]
    extra = [a for a in (args.extra or []) if a != "--"]
    return cmd + extra


def run_snakemake(args) -> int:
    from henonda.status import format_status, pipeline_status

    overrides = {"context": args.context} if args.context else None
    cfg = load_config(args.config, overrides=overrides)
    log_dir = cfg.results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logf = open(log_path, "a", buffering=1)

    def say(msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for line in msg.splitlines():
            print(f"[henonda run {stamp}] {line}", flush=True)
            logf.write(f"[henonda run {stamp}] {line}\n")

    def status() -> None:
        try:
            say(format_status(pipeline_status(cfg, slots=args.cores // max(1, cfg.compute.omp_threads)
                                              if not args.gpu_slots else args.gpu_slots)))
        except Exception as exc:  # status must never stop the run
            say(f"status unavailable: {exc}")

    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    locks = REPO_ROOT / ".snakemake" / "locks"
    if locks.exists() and any(locks.iterdir()):
        if _other_snakemake_running():
            say("another Snakemake is running in this directory: not touching its lock")
        else:
            say("stale Snakemake lock found (previous run interrupted): unlocking")
            res = subprocess.run([_snakemake_exe(), "--unlock", "--configfile", args.config,
                                  "--cores", "1"], cwd=REPO_ROOT, env=env, capture_output=True,
                                 text=True)
            if res.returncode != 0:
                say("unlock failed:\n" + (res.stdout + res.stderr)[-2000:])
    cmd = build_command(args)
    say(f"log file: {log_path}")
    say("command: " + " ".join(shlex.quote(c) for c in cmd))
    status()
    def child_signals():
        # a shell may have started us with SIGINT ignored; give Snakemake and its
        # jobs the default dispositions back
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_DFL)

    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            start_new_session=True, preexec_fn=child_signals)
    stop = threading.Event()

    def periodic():
        while not stop.wait(args.status_every):
            status()

    if args.status_every and args.status_every > 0 and not args.dry_run:
        threading.Thread(target=periodic, daemon=True).start()

    stopping = threading.Event()

    def shutdown(signum, _frame):
        # Ctrl-C, kill, logout or shutdown: stop Snakemake and its jobs cleanly.
        # Explicit handlers also work when the shell started us with SIGINT ignored.
        if stopping.is_set():
            return
        stopping.set()
        say(f"received {signal.Signals(signum).name}: stopping Snakemake and its jobs "
            "(tracking jobs resume from their last checkpoint, training from its last epoch)")
        try:
            os.killpg(proc.pid, signal.SIGTERM)  # Snakemake and every running job
        except ProcessLookupError:
            return

        def escalate():
            if proc.poll() is None:
                time.sleep(120)
            if proc.poll() is None:
                say("Snakemake did not stop within 120 s: killing it")
                os.killpg(proc.pid, signal.SIGKILL)

        threading.Thread(target=escalate, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, shutdown)
    t0 = time.time()
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
        rc = proc.wait()
    finally:
        stop.set()
    status()
    from henonda.progress import fmt_duration

    say(f"Snakemake exited with code {rc} after {fmt_duration(time.time() - t0)}")
    if rc != 0:
        say("to resume, run the same command again: " + " ".join(shlex.quote(a) for a in sys.argv))
    logf.close()
    return rc
