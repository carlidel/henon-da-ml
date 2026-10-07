# Hénon exploration plan

A cloud session builds, tests and commits the complete Hénon exploration workflow in a new repository. It runs only ultra-short smoke jobs, because the container has no GPU; full generation, training and evaluation run later on the target PC.

## Purpose and deliverables

The session delivers code and configuration, not data. At the end the repository contains:

- **A Python package, `henonda`.** Exploration design, lattice building, tracking and indicators, map features, dataset assembly, models, calibration, the time head and evaluation.
- **A Snakemake workflow.** YAML presets `smoke`, `stage0`, `reduced` and `full`, with resumable outputs.
- **Tests.** Unit tests against NumPy oracles that run on CPU in the container, plus GPU-marked tests reserved for Stage 0.
- **A validated smoke run.** Every rule executed end to end at toy scale, with its summary committed and its data discarded.
- **A runbook and a cost estimator.** The estimator turns the Stage 0 benchmark into wall-time predictions for each preset.

Out of scope: production-scale tracking or training, any GPU execution, and changes to xtrack itself; tune modulation is already in `xt.Henonmap`.

## Inputs and constraints

- **Tracking engine.** `xt.Henonmap` and `xtrack.chaos` from branch `feature/chaos-indicators` of carlidel/xtrack (draft PR #1), installed editable with `--no-deps`, as in the chaos-indicators tab.
- **Pinned dependencies.** xobjects 0.7.1, xdeps 0.10.21, xpart 0.23.22, nafflib, scipy, tqdm, requests, madng-tpsa ≥ 0.3.1, setuptools ≥ 77. Added by this plan: PyTorch, LightGBM, NumPyro and JAX, Snakemake, pyarrow, pydantic, pytest; CPU builds in the container, CuPy and CUDA PyTorch only on the target PC.
- **Tune modulation.** `xt.Henonmap` takes per-turn sin/cos tables of the linear tunes, built with `xt.Henonmap.modulation_arrays(ω_x(n), ω_y(n))`. The tables repeat with their length L, counted from `modulation_start_turn`. The modulated map costs the same as the static one, backtracking reads the same entry so REM stays exact, each element owns its tables as family B needs, and modulation requires `n_turns = 1`. The session still pulls the branch and re-reads its documentation first, records the API in `docs/xtrack_api.md`, and stops if it differs from this description.
- **Modulation definition.** ω\_{x,y}(n) = ω⁰\_{x,y} (1 + ε Σ\_k ε\_k cos(Ω\_k n)), as in [Giovannozzi, Scandale and Todesco (1998)](https://doi.org/10.1103/PhysRevE.57.3432). Because xtrack takes tables rather than coefficients, ε\_k and Ω\_k come only from `configs/modulation_gst1998.yaml`, committed before the session starts. Tables have L = 10^6 turns (32 MB per element), and each Ω\_k is rounded to the nearest 2π m\_k / L so the modulation is exactly periodic over long runs; the session logs the rounding error.
- **Limits of `xtrack.chaos` the code must respect.** REM needs a backtrackable, non-collective line. SALI and GALI have a finite-difference floor at eps = 1e-8, so thresholds sit above it. The Birkhoff tune fails when a plane is dominated by other frequencies, where NAFF is the fallback. On cheap maps per-call overhead dominates, so the plan uses `renorm_every = 10` and the in-line tune monitor. GPU contexts are untested, and new classes compile on first use.
- **Container.** Ubuntu 24.04 with about 4 vCPUs, 16 GB of RAM, 30 GB of disk and no GPU. Every GPU path is written against `xo.ContextCupy` and assumed correct, but executes only in Stage 0.

## Repository layout

One package, one workflow directory and one configuration directory; data and runs stay outside version control.

```text
henon-da-ml/
├── pyproject.toml, environment.yml, README.md
├── configs/
│   ├── smoke.yaml  stage0.yaml  reduced.yaml  full.yaml
│   └── modulation_gst1998.yaml      # eps_k, Omega_k if not provided by xtrack
├── workflow/
│   ├── Snakefile
│   └── rules/ design.smk maps.smk tracking.smk dataset.smk train.smk evaluate.smk stage0.smk
├── src/henonda/
│   ├── config.py       # pydantic schema, config hash
│   ├── design.py       # Sobol sampling, pairs table, splits, OOD families
│   ├── lattice.py      # families A and B, error multipoles, beam-beam, loss boundary
│   ├── oracle.py       # NumPy reference of the modulated map and its tangent map
│   ├── mapfeat.py      # tunes, resonance distances, detuning fit, first-order RDTs
│   ├── grid.py         # coarse scan, edge detection, radial band
│   ├── track.py        # chunked tracking, checkpoints, labels, replicas, long runs
│   ├── indicators.py   # xtrack.chaos wrappers, orbit statistics
│   ├── io.py           # Parquet/NPZ schemas, provenance stamps
│   ├── dataset.py      # bins, censoring, transforms, leakage checks
│   ├── models/         # baselines.py, knob_regressor.py, survival.py
│   ├── aggregate.py    # connected-region DA(alpha, N), conformal intervals
│   ├── timehead.py     # NumPyro hierarchical Nekhoroshev fit
│   ├── evaluate.py     # experiments E1 to E7, metrics, go/no-go table
│   └── bench.py        # Stage 0 benchmark and cost estimator
├── tests/              # unit and oracle tests; GPU tests marked @pytest.mark.gpu
└── docs/               # xtrack_api.md, data_schema.md, runbook.md
```

## Exploration space

The space is the one in the Hénon pilot tab, now pinned to concrete sampling rules so that a given config file always yields the same pairs. A pair is one configuration with one error realization.

| Parameter | Family A, single map | Family B, map chain | Rule |
| --- | --- | --- | --- |
| Tunes ν = ω⁰/2π | Scrambled Sobol in \[0.15, 0.35\]² | Same | Points in the held-out box \[0.30, 0.33\]² are rejected |
| Sextupole coefficient | 2.0 (`multipole_coeffs[0]`) | 2 s\_i / √M per element, s\_i uniform in \[0.5, 1.5\] | Keeps the overall strength comparable across M |
| Octupole μ | Uniform in \[−0.5, 0.5\], coefficient 6μ | μ\_i uniform in \[−0.5, 0.5\] / √M per element | Same scaling |
| Number of elements M | 1 | 2, 4 or 8, equally likely | Phase advances: Dirichlet(1, …, 1) split of ω⁰ in each plane |
| Modulation amplitude ε | 0 with probability 0.2, otherwise 2^u with u uniform in \[0, 6\] | Same, applied with the same relative modulation to every element | ε\_k and Ω\_k fixed to GST 1998 Table 1 |
| Errors | 4 seeds per configuration: thin `xt.Multipole` after the map with skew sextupole, skew octupole and normal decapole, each Gaussian with σ = 0.05 of the main sextupole | Same, one multipole after every element | Seeded from (global seed, configuration, seed index) |

Four out-of-distribution families, about 50 pairs each, are never used for training or calibration:

- **Tune box.** Configurations of family A with tunes inside \[0.30, 0.33\]².
- **Strong modulation.** Family A with ε between 64 and 128.
- **Fresh seeds.** 13 training configurations with 4 new error realizations each.
- **New element.** Family A plus a round-beam beam-beam kick with tune shift uniform in \[0.002, 0.01\].

| Set | Pairs | Orbits | Label horizon |
| --- | --- | --- | --- |
| Family A | 200 × 4 = 800 | 1.06 × 10^6 | 10^6 turns; 25% of pairs continue to 10^8 |
| Family B | 200 × 4 = 800 | 1.06 × 10^6 | Same |
| Out of distribution | 4 × 50 = 200 | 2.6 × 10^5 | All continue to 10^8 |
| Gold | 20 pairs from A and B, stratified by ε | 2.6 × 10^4 | 10^9 turns |

**Grid.** Initial conditions are (x, 0, y, 0) with x = r cos α and y = r sin α in the map's normalized coordinates. The 22 angles are α\_k = (k + ½)(π/2)/22.

- **Coarse scan.** 40 radii uniform in (0, 1.0\], tracked 10^3 turns. The edge r\_e(α) is the smallest radius lost before 10^3 turns.
- **Band.** 55 radii uniform in \[0.5, 1.05\] r\_e plus 5 deep radii uniform in \[0.1, 0.45\] r\_e: 60 orbits per angle, 1,320 per pair.
- **Loss.** An orbit is lost when |x| or |y| exceeds r\_c = 10^2, enforced with `xt.LimitRect`.

## Data-generation pipeline

Eight Snakemake stages turn the pairs table into features, censored labels and tracked DA(N) curves. Each pair is an independent job, so stages parallelize over pairs and resume from whatever is already on disk.

| Stage | Turns | Engine call | Output |
| --- | --- | --- | --- |
| 1. Design | none | `design.py` | `pairs.parquet`: knobs, family, split, seeds |
| 2. Map features | short probes | `mapfeat.py` on CPU | `map_features.parquet` |
| 3. Coarse scan | 10^3 | Plain tracking | `coarse/{pair}.npz`, edge r\_e per angle |
| 4. Features | 10^4 | `xt.chaos.compute_indicators` with all indicators, 4 ghosts, eps = 1e-8, `renorm_every=10`, samples at 10^3, 3 × 10^3 and 10^4, REM at 10^3 and 10^4, FMA window 4,999; plus an `xt.ParticlesMonitor` every 10 turns | `orbits/{pair}.parquet` |
| 5. Labels | 10^6 | Plain tracking in 10 chunks of 10^5, checkpointed | `labels/{pair}_1e6.npz` |
| 6. Replicas | 10^6 | 1% of orbits nearest the boundary, 8 copies displaced by 1e-12 relative in x | `replicas/{pair}.npz` |
| 7. Long labels | 10^8 | Survivors of stage 5 continue in chunks of 10^6 | `labels/{pair}_1e8.npz` |
| 8. Gold | 10^9 | Survivors of stage 7 continue in chunks of 10^7 | `labels/{pair}_1e9.npz` |

Tracking is chunked because a modulated map depends on the absolute turn: every chunk starts from the checkpointed particles with their `at_turn` intact, so a resumed run is bit-identical to an uninterrupted one. Stage 5 also writes the tracked DA(N) curve of each pair at the 12 survival horizons, and stages 7 and 8 extend it, giving the ground truth for the time head.

**Storage.** Features in Parquet, arrays in NPZ, about 1 GB in total for the full preset. Every file carries the config hash, the study and xtrack commits, the context and a timestamp; `docs/data_schema.md` lists every column with its unit.

**Determinism.** Each pair draws its random numbers from a generator seeded with (global seed, pair id), so any pair can be regenerated alone.

## ML apparatus

The apparatus implements the Classifier design tab on top of PyTorch, LightGBM and NumPyro. Training uses labels only up to 10^6 turns, mirroring what HL-LHC can afford; the 10^8 and 10^9 labels are kept for evaluation.

**Dataset.** Orbits lost before 10^4 turns are labeled by the short run and excluded. Survival targets use 12 log-spaced bins with edges 10^(4 + k/6), right-censored at 10^6. Heavy-tailed features enter as log10; NaN values become zero with a mask channel; standardization uses the training split only.

| Input | Source |
| --- | --- |
| Birkhoff FLI and FLI/n at 10^3, 3 × 10^3, 10^4 | `res.fli_birkhoff`, `res.lyapunov` |
| SALI, GALI₂, GALI₃, GALI₄ at the same turns | `res.sali`, `res.gali[k]`, floored above the finite-difference floor |
| Lyapunov slope between 10^3 and 10^4 | Fit to `res.log_growth` |
| REM at 10^3 and 10^4 | `res.rem` |
| Tunes and tune diffusion | `res.qx`, `res.qy`, `res.tune_diffusion`, `res.fma_valid` |
| Distance of the orbit tunes to the nearest resonance up to order 10, and its order | Computed from the tunes |
| Orbit statistics: max r/r₀, relative spread and max/min of the linear actions | `ParticlesMonitor` every 10 turns |
| Geometry: r, α, J\_x0, J\_y0 | Grid |
| Map features: tunes, resonance distances by order 3 to 10, fitted amplitude detuning, first-order driving terms of orders 3 to 5, ε | `map_features.parquet` |

Knob values, the seed index, the number of elements M, element-type flags and the beam-beam tune shift are excluded from the survival model, so a new element can reach it only through indicators and map-derived quantities.

| Model | Role | Specification |
| --- | --- | --- |
| FLI threshold | Baseline | One cut on Birkhoff FLI at 10^4 turns per horizon, tuned on training pairs |
| LightGBM | Baseline to beat | One binary classifier of P(T > t\_k) per horizon, up to 500 rounds with early stopping, made monotone in k by a cumulative minimum |
| Knob regressor | Test of the current approach | MLP from knobs, with and without the seed index, to angular DA at the 12 horizons |
| Survival network | Main model | Orbit encoder, map encoder with FiLM, 2-layer radial transformer, 12-hazard head; 5-member ensemble; AdamW at 3 × 10^-4, cosine schedule, 64 radial lines per batch, up to 40 epochs; loss L\_surv + 0.1 L\_DA |

**Calibration and aggregation.** Hazard logits are temperature-scaled per horizon on the calibration split. Angular DA is the connected-region product of survival along r, averaged over the 22 angles. Split conformal prediction gives 90% intervals for angular DA(10^6) and pair DA.

**Time head.** NumPyro NUTS fits the Lambert-W Nekhoroshev model with λ = ½ (equation 1 of the [2025 EPJ Plus paper](https://link.springer.com/article/10.1140/epjp/s13360-025-06552-1)) per configuration, with hierarchical priors over seeds on log ρ\* and log κ, using 2 chains of 500 warm-up and 500 draws. Its data are the predicted DA at the 12 horizons and the tracked DA at 10^3, 3 × 10^3 and 10^4 turns; it returns posteriors of DA at 10^7, 10^8 and 10^9. The comparator is the same fit on tracked DA up to 10^6.

## Validation and test protocol

Splits are by configuration and the go/no-go table is computed automatically, so the full run ends with a verdict rather than a pile of metrics.

- **Splits.** Within families A and B, configurations go 70% train, 10% validation, 10% calibration and 10% test, with all seeds of a configuration kept together. A test fails the build if any configuration appears in two splits.
- **Out of distribution.** The four held-out families are scored separately and never touch training or calibration.
- **Experiments.** E1 to E7 from the Hénon pilot tab, each a rule in `evaluate.smk` writing one section of the report.

| Metric | Level | Ground truth |
| --- | --- | --- |
| Integrated Brier score, 10^4 to 10^6 | Orbit | Labels to 10^6 |
| Time-dependent concordance | Orbit | Labels to 10^6 |
| Angular DA(10^6) MAE against the replica noise floor | Angle | Labels and replicas |
| Coverage of the 90% conformal intervals | Angle and pair | Labels to 10^6 |
| Spearman correlation of worst-seed DA | Configuration | Labels to 10^6 |
| False-accept rate at a DA threshold | Configuration | Labels to 10^6 |
| Time-head error at 10^7, 10^8 and 10^9 | Pair | Long and gold labels |

The report closes with the four go/no-go criteria of the pilot tab, each marked pass or fail.

## Stage 0: GPU check on the target machine

Stage 0 is written in the session but run first on the target PC. It confirms that the GPU path agrees with the CPU path and measures the throughput that every later estimate depends on.

| Check | Command | Pass criterion |
| --- | --- | --- |
| xtrack GPU tests | `XOBJECTS_TEST_CONTEXTS="ContextCupy" pytest -m context_dependent tests/test_henonmap.py tests/test_chaos_indicators.py`, in the xtrack checkout | All pass, except two deselected tests that cannot pass on a GPU (`serial_vs_openmp`: bit-identity across contexts; `dim6_fodo_cavity`: `Particles.sort` is CPU only) |
| Modulated tracking, CPU against GPU | `pytest -m gpu tests/test_gpu_tracking.py` | 10 turns: all orbits agree to 1e-10 relative. 10^4 turns: loss turns identical for at least 99% of orbits lost before turn 100; lost fractions within 0.01; loss-turn distributions compatible (KS p at least 0.01); no regular orbit lost; coordinate differences of regular orbits with median at most 1e-11, 90% at most 1e-9, 99% at most 1e-6 |
| Indicators, CPU against GPU | `pytest -m gpu tests/test_gpu_indicators.py` | On regular orbits, relative difference of FLI, Birkhoff FLI, SALI and GALI with median at most 1e-5 and 99% at most 1e-2; same regular/chaotic split for at least 99% of surviving orbits; REM within one order of magnitude in the median and two for 99% |
| Resume | `pytest -m gpu tests/test_gpu_resume.py` | 10 chunks of 10^3 turns equal one run of 10^4, bit for bit |
| Throughput | `snakemake stage0_bench --configfile configs/stage0.yaml` | Writes `bench.json`: orbit-turns per second for plain tracking and for each indicator, at 10^3, 10^4 and 10^5 particles, with 1, 2, 4 and 8 concurrent processes |
| Estimate | `henonda estimate --config configs/full.yaml --bench bench.json` | Prints wall time per stage and recommends `full` or `reduced` against the `max_days` budget in the config |
| GPU smoke | `snakemake --configfile configs/smoke.yaml --config context=cupy` | Completes with the same report sections as the CPU smoke run |

CPU and GPU arithmetic may differ by fused multiply-add, so chaotic orbits are compared only statistically; REM is compared by order of magnitude, as the chaos-indicators tab advises.

## Smoke runs in the cloud session

The smoke preset keeps every rule and every model but shrinks sizes until the whole DAG runs on CPU in about 20 minutes. Its numbers are meaningless; its purpose is to prove that every file is produced, validated and consumed.

| Item | Smoke | Full |
| --- | --- | --- |
| Pairs | 2 configurations × 2 seeds for A and B; 2 pairs per out-of-distribution family | 1,800 |
| Grid per pair | 4 angles; coarse 8 radii; band 8 radii + 2 deep | 22 angles; coarse 40; band 55 + 5 |
| Coarse, feature and label turns | 10^2, 10^3, 10^4 | 10^3, 10^4, 10^6 |
| Survival horizons | 6 bins from 10^3 to 10^4 | 12 bins from 10^4 to 10^6 |
| Replicas | 2 orbits × 2 copies | 1% × 8 |
| Long and gold | 2 pairs to 10^5; 1 pair to 3 × 10^5 | 10^8 and 10^9 as above |
| Training | LightGBM 20 rounds; network 2 epochs, ensemble of 2; NUTS 1 chain, 50 + 50 | As in the ML apparatus |

Acceptance for the session:

- `snakemake --configfile configs/smoke.yaml --cores 4` finishes on `ContextCpu` with no errors.
- Every output passes its schema check, and the report renders all experiment sections and the go/no-go table.
- A second invocation is a no-op, and deleting one pair's label file reruns only that pair's downstream jobs.
- `pytest -m "not gpu"` passes.

## Runbook for the full run on the target PC

Five commands take a fresh machine from clone to verdict; the estimator decides between `full` and `reduced` before any long job starts.

```bash
# 1. Environment (adds CuPy and CUDA PyTorch to the pinned stack)
git clone <study repo> && cd henon-da-ml
conda env create -f environment.yml && conda activate henonda
pip install cupy-cuda12x && pip install -e . && pip install -e ../xtrack --no-deps

# 2. Stage 0: GPU checks and throughput
snakemake stage0 --configfile configs/stage0.yaml --cores 8

# 3. Cost estimate and preset choice
henonda estimate --config configs/full.yaml --bench results/stage0/bench.json

# 4. Generation (resumable; gpu_slots = best concurrency from bench.json)
snakemake generate --configfile configs/full.yaml --cores 24 --resources gpu_slots=4

# 5. Training, evaluation and report
snakemake train evaluate report --configfile configs/full.yaml --cores 24 --resources gpu_slots=1
```

The one throughput measured so far is CPU only: plain tracking of the Hénon map runs at about 1.9 × 10^8 orbit-turns per second on 4 OpenMP threads (chaos-indicators tab). At that rate the full campaign of about 1.4 × 10^14 particle-turns would take roughly 9 days on 4 cores, mostly in the 10^8-turn labels. More cores or the GPU should cut this several-fold, but only `bench.json` can say by how much.

| Preset | Long labels to 10^8 | Gold to 10^9 | Relative cost |
| --- | --- | --- | --- |
| `full` | 25% of A and B pairs, all out-of-distribution pairs | 20 pairs | 1 |
| `reduced` | 10% of A and B pairs, half of each out-of-distribution family | 10 pairs | About 0.5 |

## Task list and commit plan for the session

The session works through 16 tasks in order, with one commit per task, and does not start a task until the previous one's acceptance check passes.

| # | Task | Acceptance |
| --- | --- | --- |
| 0 | Gate. `git -C /opt/xtrack pull`; re-read `xtrack/chaos`, `xt.Henonmap` and its modulation, `examples/chaos_indicators`; record the API in `docs/xtrack_api.md`; check `has_backtrack` of `BeamBeamBiGaussian2D`; check that `configs/modulation_gst1998.yaml` exists | All four confirmed; otherwise stop and report |
| 1 | Scaffold: `pyproject.toml`, `environment.yml`, package skeleton, pre-commit, CPU-only CI running pytest | `pip install -e .` and an empty pytest run succeed |
| 2 | Config schema and the four presets; config hashing | Presets validate; changing any field changes the hash |
| 3 | Exploration design: Sobol sampling, families, seeds, out-of-distribution sets, splits | Same config gives the same `pairs.parquet`; leakage test passes |
| 4 | Modulation tables (L = 10^6, rounded Ω\_k) and the NumPy oracle of the modulated map and its tangent map | Oracle matches the GST formula on hand-computed turns; rounding error logged |
| 5 | Lattice builders for A, B, errors, beam-beam and loss boundary | xtrack against oracle over 10^3 turns to 1e-13, including turns past L; multipole sign convention checked against the analytic kick; chains compose to the right linear tunes |
| 6 | Map features | First-order RDTs match tracking-based estimates at small amplitude; detuning fit recovers the analytic octupole term when ε = 0 |
| 7 | Grid and coarse scan | Edge detection correct on a synthetic loss map |
| 8 | Tracking stages with chunking, checkpoints and resume | Chunked equals unchunked bit for bit on CPU; censoring encoded correctly |
| 9 | Indicator stage and orbit statistics | Outputs match direct `xt.chaos` calls; REM stays at round-off on a regular orbit of the modulated map |
| 10 | I/O schemas, provenance stamps, `docs/data_schema.md` | Every artifact validates; stamps present |
| 11 | Snakemake generation rules | Smoke generation DAG completes and is idempotent |
| 12 | Dataset assembly | Bins, censoring and transforms tested on synthetic data |
| 13 | Baselines and survival network | Survival loss equals a hand-computed value; a tiny model overfits a tiny set |
| 14 | Aggregation, calibration, conformal intervals and NumPyro time head | Connected-region DA correct on synthetic survival; time head recovers known ρ\* and κ from synthetic DA(N) |
| 15 | Evaluation, report, Stage 0 rules, estimator, README runbook; full smoke run; pull request | All smoke acceptance points pass; smoke report summary committed; PR opened |

No data, checkpoints or model weights are committed. The final commit message lists anything left unfinished and every assumption taken in place of an open decision below.

## Decisions

All defaults were approved on 7 October 2026, and the session treats them as fixed.

1. **Repository.** carlidel/henon-da-ml, private; work on branch `pipeline-v1`, then a PR to `main`.
2. **ε\_k and Ω\_k.** Read from `configs/modulation_gst1998.yaml`, which you commit before the session; xtrack takes tables, not coefficients.
3. **Modulation of chains.** One table pair per element, all with the same relative factor; supported by the new API.
4. **Beam-beam element and REM.** Task 0 checks `has_backtrack` of `BeamBeamBiGaussian2D` and the session stops if it is False.
5. **Orbit statistics.** `ParticlesMonitor` every 10 turns for amplitude excursion and action fluctuation; no Lagrangian descriptor in this version.
6. **Loss criterion.** |x| or |y| > 10^2 with `xt.LimitRect`.
7. **Octupole range.** Uniform in \[−0.5, 0.5\].
8. **DA conventions.** Average over angles; false-accept threshold at the 20th percentile of test DA(10^6).
9. **Target PC.** 24 cores, RTX 5070 Laptop, 32 GB RAM, 50 GB free disk, `max_days` = 3.
10. **Modulation period.** Added with the new API: L = 10^6 turns with Ω\_k rounded to 2π m\_k / L, as the chaos-indicators tab advises for runs longer than the table.

## Setting up and starting the cloud session

Three things must exist before the session starts: the repository with four committed files, a cloud environment that installs the stack, and a kickoff prompt.

**1. Repository.** Create the private repository carlidel/henon-da-ml on GitHub with one initial commit, and install the Claude GitHub App on it; cloud sessions reach private repositories only through the App. Keep carlidel/xtrack public, or install the App there too, so the setup script can clone it.

**2. Files to commit before starting.**

- `docs/PLAN.md`: this tab exported as Markdown.
- `docs/xtrack_chaos.md`: the chaos-indicators tab exported as Markdown.
- `configs/modulation_gst1998.yaml`: ε\_k and Ω\_k from Table 1 of GST 1998, with the reference in a comment.
- `CLAUDE.md`: the standing instructions below.

```markdown
# henon-da-ml: standing instructions
- Activate the environment first: `source /opt/venv/bin/activate`.
- xtrack is checked out at /opt/xtrack (branch feature/chaos-indicators); run `git -C /opt/xtrack pull` at session start.
- The plan is docs/PLAN.md; xtrack.chaos usage is in docs/xtrack_chaos.md.
- Execute the plan's task list in order on branch pipeline-v1, one commit per task, push after each.
- Never commit data, checkpoints or model weights (data/, results/, runs/ are git-ignored).
- No GPU here: write GPU paths against xo.ContextCupy, run only on CPU, mark GPU tests @pytest.mark.gpu.
- Never type physics constants from memory: eps_k and Omega_k come only from configs/modulation_gst1998.yaml.
- If the xtrack API differs from the plan, or a choice is not covered by the plan, stop and ask.
- Keep commands under 10 minutes; run longer jobs in the background and poll them.
```

**3. Cloud environment.** At claude.ai/code open the environment selector, add an environment named `henonda`, and set:

- **Network access:** Custom, with the default list included plus `download.pytorch.org` for CPU PyTorch wheels.
- **Environment variables:** `BASH_DEFAULT_TIMEOUT_MS=600000` and `BASH_MAX_TIMEOUT_MS=1800000`.
- **Setup script:** the one below. It must exit zero and finish in about five minutes to be cached.

```bash
#!/bin/bash
set -e
uv venv /opt/venv --python 3.12
PIP="uv pip install --python /opt/venv/bin/python"
$PIP "xobjects==0.7.1" "xdeps==0.10.21" "xpart==0.23.22" nafflib matplotlib scipy tqdm requests "madng-tpsa>=0.3.1" "setuptools>=77"
$PIP torch --index-url https://download.pytorch.org/whl/cpu
$PIP "jax[cpu]" numpyro lightgbm snakemake pyarrow pandas pydantic pyyaml scikit-learn pytest
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack /opt/xtrack
$PIP -e /opt/xtrack --no-deps
exit 0
```

**4. Kickoff prompt.** Select the repository and the `henonda` environment, choose the model and the most autonomous permission mode you are comfortable with, and send:

```text
Set up the Hénon exploration study described in docs/PLAN.md, following CLAUDE.md.
Work through tasks 0 to 15 of the plan's task list in order on a new branch pipeline-v1,
with one commit per task pushed as you go, and check each task's acceptance criterion
before moving on. Run only the smoke preset; never start a production-scale run.
Task 0 is a gate: if the xtrack API, the beam-beam backtracking or the modulation file
differs from the plan, stop and tell me. When task 15 passes, open a pull request to main
whose description summarizes the smoke report, lists every assumption you made and
anything left unfinished.
```

**5. While it runs.** The session keeps going with the laptop closed and can be followed from the Claude app. Questions wait for your answer, and an idle session pauses and resumes on your next message. At the end, review the diff and the PR, then clone the branch on the target PC and start the runbook with Stage 0.
