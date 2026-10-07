# Running the full study with Claude Code on the PC

This guide takes a fresh PC from clone to the final report with a local
Claude Code session. It has three parts: what to prepare by hand (once),
the standing instructions the session loads, and the prompts to send, in
order. Each prompt says what the session must do, how it checks the result
and when it must stop and ask you.

The pipeline itself is in this repository and was validated end to end at
smoke scale on CPU (`docs/smoke_report.md`). What has never run is the GPU
path, which is why Stage 0 comes first.

## Contents

1. [What happens, and how long it takes](#1-what-happens-and-how-long-it-takes)
2. [Prepare the PC (by hand, once)](#2-prepare-the-pc-by-hand-once)
3. [Start the session](#3-start-the-session)
4. [Prompts](#4-prompts), from P1 (environment) to P8 (wrap-up)
5. [Progress, ETA and resuming](#5-progress-eta-and-resuming)
6. [Troubleshooting](#6-troubleshooting)
7. [Command reference](#7-command-reference)

## 1. What happens, and how long it takes

| Step | Prompt | What runs | Typical duration |
| --- | --- | --- | --- |
| Environment | P1 | conda env, CuPy, CUDA PyTorch, xtrack, CPU tests | 30–60 min |
| Stage 0 | P2 | xtrack GPU tests, CPU-vs-GPU tests, throughput benchmark, cost estimate | 30–90 min |
| GPU smoke run | P3 | the whole DAG at toy scale on the GPU | 10–20 min |
| Generation | P4 → P5/P6 | stages 1–8 of `full` or `reduced` (tracking, labels, long and gold runs) | days; the estimate from P2 says how many |
| Training and report | P7 | dataset, 5 models, calibration, time head (Model 2 and Model 4), E1–E7, go/no-go | hours |
| Wrap-up | P8 | summaries committed, branch pushed, pull request | 15 min |

`max_days` = 3 is the budget in the presets. The estimator recommends `full`
or `reduced` against it after Stage 0; you confirm the choice.

## 2. Prepare the PC (by hand, once)

Requirements: Linux (Ubuntu 22.04/24.04 tested by xsuite), an NVIDIA driver
with CUDA 12 support (`nvidia-smi` works), ~50 GB free disk, git with access
to `carlidel/henon-da-ml`, conda or mamba, tmux, and Claude Code.

```bash
git clone git@github.com:carlidel/henon-da-ml.git
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack
cd henon-da-ml
cp docs/local_session/CLAUDE.local.md CLAUDE.local.md   # standing instructions (git-ignored)
nvidia-smi && df -h . && tmux -V
```

Then start Claude Code in `henon-da-ml/` with a permission mode that lets it
run shell commands; the session will ask you before anything outside the
rules of `CLAUDE.local.md`.

## 3. Start the session

`CLAUDE.local.md` (copied above) is loaded automatically. The repository's
`CLAUDE.md` describes the cloud session that built the pipeline; where they
differ, `CLAUDE.local.md` applies on the PC. Send the prompts below one at a
time and read each report before sending the next. Prompts P5 and P6 are
repeatable.

## 4. Prompts

### P1. Environment and verification

```text
Read CLAUDE.local.md, docs/claude_session_guide.md, README.md and docs/runbook.md.
Set up the environment on this PC:
1. Create the conda environment from environment.yml (name henonda) and activate it.
2. Install CuPy for CUDA 12 (pip install cupy-cuda12x) and the CUDA build of PyTorch
   (pip install torch --index-url https://download.pytorch.org/whl/cu128, or the index
   matching the installed driver), then `pip install -e .` and
   `pip install -e ../xtrack --no-deps`. Run `git -C ../xtrack pull`.
3. Verify: python -c "import cupy, torch, xtrack, xobjects as xo; print(cupy.cuda.runtime.getDeviceCount(),
   torch.cuda.is_available(), xtrack.__file__); xo.ContextCupy()"
4. Run `pytest -m "not gpu" -q` (about 3 minutes on this PC; the first run compiles
   xtrack kernels for ~40 s per element set and caches them).
5. Create the branch run-<YYYYMMDD> from main and push it.
Report: versions of python, cupy, torch, xtrack commit, GPU name and memory, free disk,
and the pytest summary. Stop and ask me if any step fails.
```

Acceptance: all CPU tests pass, `torch.cuda.is_available()` is True,
`xo.ContextCupy()` constructs.

### P2. Stage 0: GPU checks, throughput, cost estimate

```text
Run Stage 0 as described in docs/runbook.md, section 2, in tmux so it survives your turn:
  mkdir -p results && tmux new -d -s henonda "conda run -n henonda --live-stream env XTRACK_DIR=../xtrack \
      henonda run --config configs/stage0.yaml --targets stage0 --cores 8 --status-every 300 \
      2>&1 | tee -a results/stage0_tmux.log"
Poll every few minutes with `henonda status --config configs/stage0.yaml` and the tmux
log (never block for more than 10 minutes). When it finishes, report:
- results/stage0/xtrack_gpu_tests.txt and results/stage0/gpu_tests.txt (pass/fail lines);
- the throughput table of results/stage0/bench.json (best orbit-turns/s per mode and the
  process count that achieved it);
- the output of `henonda estimate --config configs/full.yaml --bench results/stage0/bench.json
  --out results/stage0/estimate.json` (hours per stage for full and reduced, the
  recommendation and gpu_slots).
Commit a short docs/stage0_report.md with these numbers (no data files) and push.
If any GPU test fails, stop: show me the failing assertion and its log, and do not
continue. Then ask me which preset to run.
```

Acceptance (from the plan; CPU and GPU differ in the last bit, so the
comparison is statistical, with the tolerances of the Stage 0 table in
`docs/runbook.md`): all orbits agree over 10 turns; over 10⁴ turns early loss
turns, lost fractions and loss-turn distributions agree and regular orbits
stay within round-off growth; FLI, Birkhoff FLI, SALI, GALI agree in their
quantiles and in the regular/chaotic split; REM within about one
order of magnitude; 10 chunks of 10³ turns equal one run of 10⁴ bit for bit.

### P3. GPU smoke run

```text
Run the smoke preset on the GPU end to end:
  mkdir -p results && tmux new -d -s henonda "conda run -n henonda --live-stream henonda run --config configs/smoke.yaml \
      --context cupy --targets all --cores 8 --gpu-slots 2 --status-every 120 2>&1 | tee -a results/smoke_gpu_tmux.log"
When it finishes, run `henonda check results/smoke`, confirm that
results/smoke/report/report.md has the sections E1 to E7 and the go/no-go table,
and that a second `henonda run` with the same arguments reports nothing to do.
Report the job count, the wall time and any warning in the logs. Do not commit
results. Stop and ask me if anything fails.
```

### P4. Launch the generation

Send after you have chosen the preset (`full` or `reduced`) from P2.

```text
Launch the generation of the <PRESET> preset on the GPU, in tmux:
  mkdir -p results && tmux new -d -s henonda "conda run -n henonda --live-stream henonda run --config configs/<PRESET>.yaml \
      --context cupy --targets generate --cores 24 --gpu-slots <GPU_SLOTS> --status-every 600 \
      2>&1 | tee -a results/<PRESET>_generate_tmux.log"
with GPU_SLOTS = gpu_slots_recommended from results/stage0/bench.json. Wait until the
first jobs of every early stage have finished (design, map_features, a few coarse, orbits
and labels jobs), then report `henonda status --config configs/<PRESET>.yaml --estimate
results/stage0/estimate.json`, compare the measured time per job with the estimate, and
tell me the expected completion date. Check that GPU utilisation (nvidia-smi) and disk
usage (du -sh results/<PRESET>) are sensible. Then end your turn; I will send check-in
prompts (P5).
```

### P5. Check-in (repeat as often as you like)

```text
Check on the <PRESET> run:
1. Is the tmux session henonda alive and is Snakemake running? (tmux ls; pgrep -af snakemake)
2. `henonda status --config configs/<PRESET>.yaml --estimate results/stage0/estimate.json`:
   report jobs done per stage, checkpointed jobs and their progress, the ETA, and
   whether the time per job drifted from the previous check-in.
3. Failed jobs: list results/<PRESET>/progress/*/*.json with "status": "failed" and the
   last 30 lines of their logs (results/<PRESET>/logs/<stage>/<id>.log). A job that failed
   once is retried automatically; one that failed twice with the same error is a stop
   condition: show me the error.
4. Resources: free disk (stop and tell me below 10 GB), GPU memory and utilisation,
   RAM, load average.
5. If the run stopped without finishing, follow P6.
Keep the report short: a table of stages, the ETA, and anything abnormal.
```

To have the session check in by itself, use Claude Code's `/loop`, e.g.
`/loop 60m <the P5 prompt>`.

### P6. Recovery after an interruption

Use after a crash, a reboot, a power cut, a closed terminal or a manual stop.

```text
The <PRESET> run was interrupted. Recover it:
1. Make sure no henonda or snakemake process is still running (pgrep -af "henonda|snakemake");
   if one is, tell me and stop.
2. Show `henonda status --config configs/<PRESET>.yaml`: which jobs have checkpoints
   (they resume from their last chunk) and which records say "interrupted" or "failed".
3. Check the GPU (nvidia-smi), the environment (python -c "import cupy, torch") and
   free disk.
4. Restart exactly the same `henonda run` command as before in a new tmux session henonda.
   It unlocks a stale Snakemake lock by itself, redoes half-written outputs, and tracking
   jobs log "resuming from checkpoint at turn ...".
5. After a few minutes, confirm in the job logs that interrupted jobs resumed from
   their checkpoints (not from turn 0) and report the new ETA.
```

### P7. Training, evaluation and report

Send when `henonda status` shows every generation stage complete
(`results/<PRESET>/generation_summary.json` exists).

```text
Run training, evaluation and the report for <PRESET>, in tmux:
  mkdir -p results && tmux new -d -s henonda "conda run -n henonda --live-stream henonda run --config configs/<PRESET>.yaml \
      --context cupy --targets train evaluate report --cores 24 --gpu-slots 1 --status-every 600 \
      2>&1 | tee -a results/<PRESET>_train_tmux.log"
Follow the survival-network logs (results/<PRESET>/logs/train/survnet.log: one line per
epoch with the ETA) and the time-head jobs (results/<PRESET>/logs/timehead/*.log). If
interrupted, rerun the same command: finished ensemble members are kept and the member
in training resumes from its last epoch. When done:
- run `henonda check results/<PRESET>`;
- summarise results/<PRESET>/report/report.md: the go/no-go table first, then for each
  of E1 to E7 the headline numbers on the test split and the out-of-distribution
  families, and for E7 both DA models (Model 2 and Model 4) against the comparator.
Do not interpret beyond the numbers; flag anything that looks like a pipeline problem
(NaN metrics, empty groups, divergent time-head fits) separately.
```

### P8. Wrap-up

```text
Wrap up the <PRESET> run:
1. Copy results/<PRESET>/report/report.md to docs/<PRESET>_report.md and add a header with
   the run dates, wall time per stage (from henonda status / the progress records), the
   preset, config hash, study and xtrack commits, the GPU, and the Stage 0 numbers.
2. Commit only Markdown (no data, weights, logs or checkpoints) on the run branch, push,
   and open a pull request to main summarising the verdict and listing anything unusual.
3. Report the disk usage of results/<PRESET> and ask me before deleting checkpoints
   (results/<PRESET>/ckpt is empty after a successful run) or anything else.
```

## 5. Progress, ETA and resuming

What the pipeline tells you, and where:

| Where | What |
| --- | --- |
| tmux / `results/<preset>/logs/run_<time>.log` | Snakemake's `n of N steps (x%) done`, every shell command, failed-job logs, and a `henonda status` table every `--status-every` seconds |
| `henonda status --config ...` | jobs done / partial / failed per stage, mean time per job, work left, checkpointed jobs with their progress and time left, pipeline ETA (rough: dependencies ignored) |
| `results/<preset>/logs/<stage>/<id>.log` | one job: START/DONE lines with durations; tracking prints one line per chunk with turn reached, surviving orbits, orbit-turns/s and ETA; training one line per epoch with the ETA |
| `results/<preset>/progress/<stage>/<id>.json` | one record per finished, failed or interrupted job (start, end, seconds, host, context) |
| `results/<preset>/ckpt/<stage>/<pair>/ckpt.npz` | the checkpoint of a tracking job in progress (removed when the job completes) |

Resuming: rerun the same `henonda run` command. Nothing else is needed:

- Snakemake keeps every finished file, redoes the half-written ones
  (`--rerun-incomplete`) and continues independent jobs when one fails
  (`--keep-going`, one retry).
- Tracking jobs (labels, replicas, long, gold) restart from the particles of
  their last chunk with `at_turn` intact; the result is bit-identical to an
  uninterrupted run. Chunk sizes: labels 10⁵ turns, long 10⁶, gold 10⁷.
- The survival network keeps finished ensemble members and resumes the
  member in training from its last epoch, bit for bit.
- A stale Snakemake lock is removed automatically when no other Snakemake is
  running.

Stopping on purpose: Ctrl-C in the tmux window, or `kill <pid of henonda run>`.
Both stop Snakemake and its jobs within about one chunk and leave the
checkpoints in place.

## 6. Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `LockException: Directory cannot be locked` | another Snakemake running, or a lock left by a hard kill | `pgrep -af snakemake`; if none, `henonda run` unlocks by itself; manually: `snakemake --unlock --configfile configs/<preset>.yaml --cores 1` |
| A job `FAILED`, then succeeded on retry | transient (GPU busy, I/O) | nothing |
| A job failed twice | real error | read `results/<preset>/logs/<stage>/<id>.log`; stop and ask |
| `CUDA out of memory` | too many concurrent GPU jobs | lower `--gpu-slots`; rerun |
| `cupy` / `ContextCupy` errors | driver or CUDA mismatch | check `nvidia-smi`, reinstall the matching `cupy-cuda12x`; rerun P1 step 3 |
| Very slow first jobs | kernel compilation (CPU, ~40 s once per element set; GPU compiles per process) | wait; later jobs reuse the CPU cache |
| `No space left on device` | results or checkpoints filled the disk | stop; ask before deleting anything |
| Job never finishes, no new log lines | a hung process | `henonda status` shows the checkpoint age; kill the job's process, `henonda run` again |
| Code changed but outputs not rebuilt | Snakemake ignores package code changes | add `-- --forcerun <rule>` to `henonda run` |

## 7. Command reference

```bash
henonda run --config configs/<preset>.yaml --targets <all|generate|train|evaluate|report|stage0> \
    [--context cupy] --cores N [--gpu-slots G] [--status-every SECONDS] [--dry-run] [-- <snakemake args>]
henonda status --config configs/<preset>.yaml [--estimate results/stage0/estimate.json] [--watch 300]
henonda estimate --config configs/full.yaml --bench results/stage0/bench.json [--out estimate.json]
henonda check results/<preset>            # validate every artifact against docs/data_schema.md
henonda stage <name> ...                  # one stage by hand (what the Snakemake rules call)
pytest -m "not gpu"                       # CPU tests
pytest -m gpu tests/test_gpu_*.py         # GPU tests (Stage 0)
```
