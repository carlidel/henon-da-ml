# Runbook: Stage 0 and the full run on the target PC

Target: 24 cores, RTX 5070 Laptop, 32 GB RAM, 50 GB free disk, `max_days` = 3.

## 0. Before anything

- [ ] Check `configs/modulation_gst1998.yaml` against Table 1 of Giovannozzi,
      Scandale, Todesco, PRE 57, 3432 (1998). Only Ω₁ and ε₁ were confirmed.
- [ ] Check `henonda.timehead.da_model` (constants `A_CONST = 6`,
      `B_CONST = 8/7`, λ = ½) against equation 1 of the 2025 EPJ Plus paper.
- [ ] Review the provisional E1–E7 definitions and go/no-go thresholds
      (`evaluate.*` in the presets, `src/henonda/evaluate.py`).

## 1. Environment

```bash
git clone git@github.com:carlidel/henon-da-ml.git && cd henon-da-ml
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack ../xtrack
conda env create -f environment.yml && conda activate henonda
pip install cupy-cuda12x
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e . && pip install -e ../xtrack --no-deps
pytest -m "not gpu" -q            # must pass before going on
```

## 2. Stage 0: GPU checks and throughput

```bash
XTRACK_DIR=../xtrack snakemake stage0 --configfile configs/stage0.yaml --cores 8
```

| Check | Rule / file | Pass criterion |
| --- | --- | --- |
| xtrack GPU tests | `stage0_xtrack_gpu_tests` → `results/stage0/xtrack_gpu_tests.txt` | all pass |
| Modulated tracking CPU vs GPU | `tests/test_gpu_tracking.py` | 10⁴ turns, regular orbits agree to 1e-12 relative; loss turns identical for ≥ 99.9 % |
| Indicators CPU vs GPU | `tests/test_gpu_indicators.py` | FLI, Birkhoff FLI, SALI, GALI on regular orbits within 1e-6 relative; REM within one order of magnitude |
| Resume | `tests/test_gpu_resume.py` | 10 chunks of 10³ turns = one run of 10⁴, bit for bit |
| Throughput | `stage0_bench` → `results/stage0/bench.json` | orbit-turns/s per mode (plain, fli, rem, fma, all) at 10³, 10⁴, 10⁵ particles with 1, 2, 4, 8 processes |
| Estimate | `stage0_estimate` → `results/stage0/estimate.json` | prints hours per stage of full and reduced and recommends one against `max_days` |

The three `tests/test_gpu_*.py` run together in `stage0_gpu_tests`. Their
logic was executed in the cloud session with `ContextCpu` standing in for
`ContextCupy`; the GPU itself has never been exercised.

## 3. Cost estimate and preset choice

```bash
henonda estimate --config configs/full.yaml --bench results/stage0/bench.json
```

The estimate prices each stage with the best throughput of the matching
benchmark mode; long and gold runs assume `bench.survival_fraction` = 0.6 of
the band orbits survive; training, time head and evaluation get a fixed
`bench.train_hours` allowance. Use the recommended preset in steps 4–5. If
neither fits, lower `long.fraction_ab`, `long.fraction_ood` or `gold.n_pairs`.

## 4. GPU smoke run (optional but cheap)

```bash
snakemake --configfile configs/smoke.yaml --config context=cupy --cores 8 --resources gpu_slots=2
```

It must complete with the same report sections as the CPU smoke run.

## 5. Generation

```bash
snakemake generate --configfile configs/full.yaml --config context=cupy \
    --cores 24 --resources gpu_slots=<gpu_slots_recommended>
```

Resumable: rerun the same command after an interruption; partially tracked
pairs resume from `results/full/ckpt/`. `results/full/generation_summary.json`
lists the validated artifacts.

## 6. Training, evaluation and report

```bash
snakemake train evaluate report --configfile configs/full.yaml --config context=cupy \
    --cores 24 --resources gpu_slots=1
```

The verdict is the go/no-go table at the top of `results/full/report/report.md`.
