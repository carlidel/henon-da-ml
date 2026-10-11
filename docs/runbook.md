# Runbook: Stage 0 and the full run on the target PC

For a run driven by Claude Code, follow `docs/claude_session_guide.md`
(prompts P1–P8). This file is the same procedure by hand. Every long command
below can be replaced by `henonda run --config <preset> --targets <targets>
[--context cupy] --cores N [--gpu-slots G]`, which resumes after any
interruption when rerun, and `henonda status --config <preset>` shows
progress and the ETA at any time.

Target: 24 cores, RTX 5070 Laptop, 32 GB RAM, 50 GB free disk, `max_days` = 3.

## 0. Before anything

- [x] `configs/modulation_gst1998.yaml` checked against Table I of GST 1998.
- [x] Time-head DA models checked against Eqs. (20) and (23) of PRAB 22, 104003.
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
XTRACK_DIR=../xtrack henonda run --config configs/stage0.yaml --targets stage0 --cores 8
```

| Check | Rule / file | Pass criterion |
| --- | --- | --- |
| xtrack GPU tests | `stage0_xtrack_gpu_tests` → `results/stage0/xtrack_gpu_tests.txt` | all pass (two tests that cannot pass on a GPU are deselected, see `workflow/rules/stage0.smk`) |
| Modulated tracking CPU vs GPU | `tests/test_gpu_tracking.py` | 10 turns: all orbits agree to 1e-10 relative. 10⁴ turns: loss turns identical for ≥ 99% of orbits lost before turn 100; lost fractions within 0.01; loss-turn distributions compatible (KS p ≥ 0.01); no regular orbit lost; coordinate differences of regular orbits with median ≤ 1e-11, 90% ≤ 1e-9, 99% ≤ 1e-6 |
| Indicators CPU vs GPU | `tests/test_gpu_indicators.py` | On regular orbits, relative difference of FLI, Birkhoff FLI, SALI and GALI with median ≤ 1e-5 and 99% ≤ 1e-2; same regular/chaotic split for ≥ 99% of surviving orbits; REM within one order of magnitude in the median and two for 99% |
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
henonda run --config configs/smoke.yaml --context cupy --cores 8 --gpu-slots 2
```

It must complete with the same report sections as the CPU smoke run.

## 5. Generation

```bash
henonda run --config configs/full.yaml --context cupy --targets generate \
    --cores 24 --gpu-slots <gpu_slots_recommended>
```

Resumable: rerun the same command after an interruption; partially tracked
pairs resume from `results/full/ckpt/`. `results/full/generation_summary.json`
lists the validated artifacts.

## 6. Training, evaluation and report

```bash
henonda run --config configs/full.yaml --context cupy --targets train evaluate report \
    --cores 24 --gpu-slots 1
```

The verdict is the go/no-go table at the top of `results/full/report/report.md`.

## 7. After the run: one HDF5 file instead of thousands

The generation writes five or six small files per pair (`coarse`, `orbits`,
`labels`, `replicas`, `long`, `gold`), plus a log and a job record each: about
23,000 files for the `reduced` preset. Once the generation is complete they
are packed into one file and removed.

```bash
python workflow/pack_hdf5.py pack   results/<preset> <out>      # <out>/<preset>.h5 and the side files
python workflow/pack_hdf5.py verify results/<preset> <out>/<preset>.h5   # every array against its file: 0 differences
```

`<out>` then holds `<preset>.h5`, `pairs.parquet`, `map_features.parquet`,
`config.resolved.yaml`, `modulation.json`, `generation_summary.json`,
`data_schema.md`, `logs.tar.gz`, `MANIFEST.json` (counts, sizes, SHA-256,
commits) and a `README.md` that describes the layout.

A results directory reduced to these files is all the analysis needs. With
`results/<preset>/<preset>.h5` in place:

- `henonda.io.read_npz` and `read_table` return a per-pair artifact from the
  archive when its file is not on disk (`henonda.archive`); `io.exists` and
  `io.stage_pairs` answer for both. What comes back is what the file held,
  provenance stamp included.
- The workflow rules (`dataset`, `timehead_config`, the experiments) take the
  archive as input instead of the per-pair files, and no generation rule is
  scheduled: `henonda run --config <preset> --targets train evaluate` works as
  before. `henonda status` counts the pairs of the archive.
- `report/tools/make_figures.py`, `report/tools/results_to_tex.py`,
  `workflow/tune_scan.py predict`, `workflow/feature_ablation.py` and
  `workflow/readout_study.py` read through the same functions.

To get the per-pair files back (all, or some pairs):

```bash
python workflow/pack_hdf5.py unpack results/<preset>/<preset>.h5 <dir> [--pairs A0001_s0 ...]
```

To continue a generation (more pairs, longer labels) unpack first: the
tracking stages write per-pair files and do not write into the archive.
