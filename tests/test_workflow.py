"""Smoke generation DAG: completes, validates, is idempotent and reruns only
the jobs downstream of a deleted per-pair file (slow: about a minute)."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SNAKEMAKE = str(Path(sys.executable).with_name("snakemake"))


def _smk(root, *args):
    cmd = [SNAKEMAKE, "--configfile", "configs/smoke.yaml", "--config", f"results_root={root}",
           "--cores", "4", *args]
    # jobs call `henonda`: make the interpreter's bin directory visible even when
    # the venv is not activated (as in CI)
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=1200, env=env)


@pytest.mark.slow
def test_generation_dag(tmp_path):
    root = tmp_path / "results"
    run = _smk(root, "generate")
    assert run.returncode == 0, run.stderr[-3000:]
    assert (root / "smoke" / "generation_summary.json").exists()
    again = _smk(root, "generate", "-n")
    assert "Nothing to be done" in again.stdout + again.stderr
    (root / "smoke" / "labels" / "A0001_s0.npz").unlink()
    dry = _smk(root, "generate", "-n")
    out = dry.stdout + dry.stderr
    pairs = set(re.findall(r"wildcards: pair=(\S+)", out))
    assert pairs == {"A0001_s0"}
    jobs = set(re.findall(r"^rule (\w+):", out, flags=re.M))
    assert jobs == {"labels", "replicas", "generation_summary", "generate"}
