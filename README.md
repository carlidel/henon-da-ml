# henon-da-ml

Survival-model study of long-term stability on the modulated 4D Hénon map:
short-orbit chaos indicators and one-turn-map features predict stability times,
and a Nekhoroshev-form time head extrapolates dynamic aperture to 10^8–10^9 turns.

The plan is `docs/PLAN.md`; decisions taken while building the pipeline are in
`docs/assumptions.md`; the xtrack API it relies on is in `docs/xtrack_api.md`;
every file it writes is described in `docs/data_schema.md`; the full-run
procedure is `docs/runbook.md`; the last smoke run is summarised in
`docs/smoke_report.md`.

## Layout

```text
configs/   smoke, stage0, reduced, full presets + modulation_gst1998.yaml
workflow/  Snakefile and rules/ (design, maps, tracking, dataset, train, evaluate, stage0)
src/henonda/
  config.py design.py modulation.py lattice.py oracle.py mapfeat.py grid.py track.py
  indicators.py io.py dataset.py aggregate.py timehead.py evaluate.py bench.py
  stages.py (one entry point per pipeline stage) kernel_cache.py cli.py
  models/ baselines.py knob_regressor.py survival.py
tests/     CPU unit and oracle tests; GPU tests marked @pytest.mark.gpu (Stage 0)
```

## Install

```bash
# cloud container: the uv venv of cloud/setup.sh already holds the pinned stack
source /opt/venv/bin/activate
uv pip install --python /opt/venv/bin/python -e .
# elsewhere: conda env create -f environment.yml && conda activate henonda
#            pip install -e . && pip install -e ../xtrack --no-deps   (branch feature/chaos-indicators)
```

## Run

```bash
pytest -m "not gpu"                                        # unit tests (CPU), ~2 min
snakemake --configfile configs/smoke.yaml --cores 4        # whole DAG at toy scale, CPU
snakemake generate --configfile configs/<preset>.yaml ...  # stages 1-8 (data)
snakemake train evaluate report --configfile configs/<preset>.yaml ...
henonda --help                                             # stage entry points, validate, estimate
```

Results go to `results/<preset>/` (git-ignored): `pairs.parquet`,
`map_features.parquet`, `coarse/`, `orbits/`, `labels/`, `replicas/`, `long/`,
`gold/`, `dataset/`, `predictions/`, `aggregate/`, `timehead/`, `report/report.md`.
Tracking jobs checkpoint under `results/<preset>/ckpt/` and resume after an
interruption. Snakemake does not rerun on changes of the `henonda` package
code; use `--forcerun <rule>` after editing it.

Compiled xtrack kernels are cached in `~/.cache/henonda/kernels`
(`HENONDA_KERNEL_CACHE=off` disables, any other value moves it); the first job
of a session compiles for ~40 s per element-class set.

## Runbook for the full run on the target PC

Five commands take a fresh machine from clone to verdict (details and checks in
`docs/runbook.md`):

```bash
# 1. Environment (adds CuPy and CUDA PyTorch to the pinned stack)
git clone git@github.com:carlidel/henon-da-ml.git && cd henon-da-ml
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack ../xtrack
conda env create -f environment.yml && conda activate henonda
pip install cupy-cuda12x && pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e . && pip install -e ../xtrack --no-deps

# 2. Stage 0: GPU checks and throughput
snakemake stage0 --configfile configs/stage0.yaml --cores 8

# 3. Cost estimate and preset choice
henonda estimate --config configs/full.yaml --bench results/stage0/bench.json

# 4. Generation (resumable; gpu_slots = gpu_slots_recommended from bench.json)
snakemake generate --configfile configs/full.yaml --config context=cupy --cores 24 --resources gpu_slots=4

# 5. Training, evaluation and report
snakemake train evaluate report --configfile configs/full.yaml --config context=cupy --cores 24 --resources gpu_slots=1
```

The modulation spectrum (GST 1998, Table I) and the DA models of the time head
(Model 2 and Model 4 of PRAB 22, 104003 (2019)) were checked against the
papers. The E1–E7 definitions and go/no-go thresholds are provisional
(`docs/assumptions.md`).
