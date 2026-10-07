import json
import logging
import time

import numpy as np

from henonda.config import load_config, preset_path
from henonda.io import write_npz
from henonda.progress import Progress, fmt_duration, write_record
from henonda.status import format_status, pipeline_status


def test_fmt_duration():
    assert fmt_duration(5) == "5s" and fmt_duration(65) == "1m 05s"
    assert fmt_duration(3 * 86400 + 3600) == "3d 01h 00m" and fmt_duration(None) == "unknown"


def test_progress_logs_rate_and_eta(caplog):
    p = Progress("job", 100, unit="turns", every_s=0)
    p.t0 -= 10  # pretend 10 s elapsed
    with caplog.at_level(logging.INFO, logger="henonda.progress"):
        p.update(25)
    msg = caplog.records[-1].getMessage()
    assert "25/100 turns (25.0%)" in msg and "2.5 turns/s" in msg and "ETA 30s" in msg


def test_status_counts_records_and_checkpoints(tmp_path):
    cfg = load_config(preset_path("smoke"), overrides={"results_root": str(tmp_path)})
    root = cfg.results_dir
    from henonda.design import build_pairs

    pairs = list(build_pairs(cfg).pair_id)
    now = time.time()
    for p in pairs[:4]:  # four finished label jobs of 10 s
        (root / "labels").mkdir(parents=True, exist_ok=True)
        (root / "labels" / f"{p}.npz").write_bytes(b"x")
        write_record(root, "labels", p, now - 10, now, "cpu")
    # one interrupted label job at 50 % after 6 s
    st = {"state": np.ones(3, int), "at_turn": np.full(3, 5000)}
    write_npz(root / "ckpt" / "labels" / pairs[4] / "ckpt.npz",
              {**st, "target_turn": 10_000, "first_turn": 0, "elapsed_s": 6.0})
    s = pipeline_status(cfg, slots=2)
    lab = [x for x in s["stages"] if x.name == "labels"][0]
    assert lab.done == 4 and lab.total == len(pairs) and lab.mean_s == 10.0
    assert abs(lab.partial - 0.5) < 1e-9
    assert abs(lab.remaining_s - (len(pairs) - 4 - 0.5) * 10) < 1e-6
    assert lab.running[0][0] == pairs[4] and abs(lab.running[0][3] - 6.0) < 1e-9
    text = format_status(s)
    assert "labels" in text and "50.0%" in text and "parallel slots" in text
    # an estimate.json fills stages without finished jobs
    est = tmp_path / "estimate.json"
    est.write_text(json.dumps({"smoke": {"rows": [{"stage": "long", "hours": 1.0}]}}))
    s2 = pipeline_status(cfg, slots=2, estimate_path=est)
    lng = [x for x in s2["stages"] if x.name == "long"][0]
    assert lng.source == "estimate.json" and abs(lng.mean_s - 3600 / lng.total) < 1e-6


def test_run_command_is_resumable():
    import argparse

    from henonda.runner import build_command

    args = argparse.Namespace(targets=["generate"], config="configs/full.yaml", cores=24,
                              gpu_slots=4, context="cupy", dry_run=False, extra=["--", "-n"])
    cmd = build_command(args)
    for flag in ("--rerun-incomplete", "--keep-going", "--retries"):
        assert flag in cmd
    assert "gpu_slots=4" in cmd and "context=cupy" in cmd and cmd[-1] == "-n"
