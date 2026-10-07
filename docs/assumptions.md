# Assumptions and decisions taken in the session

Choices that `docs/PLAN.md` leaves open, recorded as they were made. Each entry
names the task that introduced it. The pull request lists them all.

## Owner decisions taken after the task-0 gate (7 October 2026)

- **Modulation spectrum.** `configs/modulation_gst1998.yaml` was filled by the
  session on the owner's instruction and then **verified against Table I of
  GST 1998** (paper supplied by the owner): Ω_k = h_k 2π/868.12,
  h = 1, 2, 3, 6, 7, 10, 12; 10^4 ε_k = 1.000, 0.218, 0.708, 0.254, 0.100,
  0.078, 0.218. ε is explored in [0, 64] as in the plan (0 with probability
  0.2, else 2^u, u ∈ [0, 6]); the paper uses 1–64.
- **Beam-beam element.** No xfields element is backtrackable, so the
  "new element" out-of-distribution family uses a surrogate long-range
  beam-beam kick: the multipole expansion of the field of a round beam at
  separation d, truncated, as one backtrackable `xt.Multipole`. Head-on effects
  are ignored.

## Task 0

- `xsuite` (prebuilt kernels) is not installed; all trackers are built with
  `use_prebuilt_kernels=False`.

## Task 3 (design)

- **Out-of-distribution sizes.** Each OOD family is 13 configurations × 4 seeds
  = 52 pairs (plan: "about 50"), so the full preset has 1,808 pairs instead of
  1,800; per-configuration metrics (worst-seed DA) work on every family.
  Smoke: 1 configuration × 2 seeds per family.
- **Strong modulation.** ε = 2^u with u uniform in [6, 7] (log-uniform in
  [64, 128], like the training ε).
- **Fresh seeds.** Configurations drawn at random from the training split;
  their new realizations use seed indices 4–7 (smoke 2–3).
- **Splits.** Configurations are shuffled within each family and interleaved
  A, B, A, B, … before cutting 70/10/10/10 by largest remainder, with at least
  one configuration per split (needed by the smoke preset, which has only 4
  A/B configurations).
- **Long and gold selection.** Long labels go to A/B pairs ranked test, cal,
  val, train (random within a split), so held-out pairs get them first
  (full: all 160 test pairs, all 160 cal pairs and 80 val pairs), plus
  `fraction_ood` of each OOD family. Gold pairs are long A/B test pairs (or all
  long A/B pairs if fewer than `gold.n_pairs`), sorted by ε, cut into
  `n_pairs` equal groups, one pair drawn per group.
- **Random streams.** Knobs from (global seed, family code × 10^6 + index);
  error multipoles from (global seed, configuration code, seed index); per-pair
  randomness from (global seed, pair index).

## Task 5 (lattice)

- **Line layout.** A: `Henonmap, Multipole(errors), [Multipole(beam-beam)],
  LimitRect`; B: `H_1, E_1, …, H_M, E_M, LimitRect`. One `LimitRect` at the end
  of the turn (it treats NaN as lost, so an orbit escaping inside a chain is
  still caught at the end of that turn).
- **Error multipoles.** Per element, σ = 0.05 |k₂ of that element|
  (A: 2.0; B: 2 s_i/√M), drawn in the fixed order skew sextupole `ksl[2]`,
  skew octupole `ksl[3]`, normal decapole `knl[4]`.
- **Beam-beam surrogate.** Long-range kick of a round beam at horizontal
  separation d, `dpx − i dpy = K/(d − z)`, expanded in multipoles
  `knl_n = −n! K / d^(n+1)` for n = 1…8; the dipole (closed-orbit offset) is
  dropped; `K = 4π d² ΔQ` so the quadrupole term gives ΔQx = −ΔQ, ΔQy = +ΔQ to
  first order, with ΔQ ∈ [0.002, 0.01] as in the plan. d is drawn uniformly in
  [1.5, 3.0] normalised units (beyond the coarse-scan radius 1.0). It is not
  modulated and is placed after the error multipole.
- **Unmodulated pairs.** ε = 0 pairs use the static `Henonmap` (no 32 MB tables).
- **Kernel cache.** `henonda.kernel_cache` caches compiled CPU kernels on disk
  (default `~/.cache/henonda/kernels`, `HENONDA_KERNEL_CACHE=off` disables),
  keyed by the full generated source, flags and the content of every C header
  of xobjects/xtrack/xpart. It wraps `xo.ContextCpu.build_kernels`; without it
  every job spends ~40 s compiling. GPU contexts compile as usual.

## Task 6 (map features)

- Map features are computed on the **unmodulated** map; ε enters as its own
  feature `mf_eps`. Linear tunes come from the one-turn matrix (they include
  the beam-beam surrogate's quadrupole term).
- **RDTs.** |f_jklm| of the first-order one-turn generating function for
  orders 3–5, one per conjugate pair (54 columns `mf_rdt_jklm`), with the
  convention in `henonda/mapfeat.py`; detuning terms are excluded.
- **Detuning.** Linear fit Q = Q0 + A·J on NAFF tunes of 9 orbits
  (r = 0.01, 0.02, 0.03 at angles 0.05, π/4, π/2 − 0.05 rad) tracked 2048 turns
  with the NumPy oracle; J is the turn-averaged action. With the sextupole
  present the fit includes its second-order detuning.
- **Resonance distances.** Euclidean distance in the tune plane to the nearest
  line m Qx + n Qy = p, per order |m| + |n| = 3…10 (map) and over orders 1…10
  (orbit tunes, with the order of the nearest line).

## Task 7 (grid)

- Band and deep radii are **evenly spaced** in [0.5, 1.05] r_e and
  [0.1, 0.45] r_e (the plan says "uniform in"; a deterministic grid keeps the
  radial transformer input regular).
- If no coarse radius is lost within the coarse turns, r_e = r_max (1.0) and
  `edge_found = False` is recorded.
- Loss turn = xtrack `at_turn` of the lost particle (the 0-based turn in which
  it was lost, i.e. the number of completed turns); an orbit survives N turns
  iff it is not lost or its loss turn is ≥ N.

## Task 8 (tracking)

- **Checkpoints.** One `ckpt.npz` per run (overwritten atomically after each
  chunk, removed on completion) under `results/<preset>/ckpt/<stage>/<pair>/`,
  with a run key (config hash + stage + pair) so a stale checkpoint is ignored.
- **Survival bin edges** are rounded to integer turns.
- **DA(N) horizons** reported by the label, long and gold stages: the
  indicator sample turns, the 13 bin edges, a 6-per-decade grid beyond the
  label horizon, the time-head targets and the stage horizon.
- **Replicas.** "Nearest the boundary" = smallest |r − b(α)| / r_e(α), where
  b(α) is the midpoint between the last orbit of the connected surviving region
  at the label horizon and the next radius; copy c (0-based) starts at
  x₀ (1 + (c + 1)·10⁻¹²). Replicas are tracked from turn 0 to the label horizon.
- **Long and gold** continue the stage-5 (resp. stage-7) survivors from their
  final state; orbits lost earlier keep their earlier loss turn.

## Task 9 (indicators)

- **Columns by sample index** (`fli_s0`, `rem_h1`, …) rather than turn number,
  so all presets share one schema; the turns are in the file metadata.
- **Lyapunov slope**: least-squares slope of the max-over-ghosts log growth
  against turn across the sample turns (10³, 3·10³, 10⁴ in full).
- **Orbit statistics** come from a separate plain-tracking pass with a
  `ParticlesMonitor` every 10 turns over the feature horizon (not inside the
  ghost run, which would also record ghosts and the REM backtracking):
  ρ = sqrt(x² + px² + y² + py²), `stat_rho_max_ratio` = max ρ / ρ₀,
  `stat_j{x,y}_relstd` = std/mean of J, `stat_j{x,y}_maxmin` = max J / min J,
  over records before the loss.
- **Finite-difference floors** applied in the dataset (not stored):
  SALI and GALI₂ ≥ 10⁻⁶, GALI₃ ≥ 10⁻¹², GALI₄ ≥ 10⁻¹⁸.

## Task 11 (generation workflow)

- File names drop the turn count (`labels/{pair}.npz`, `long/{pair}.npz`,
  `gold/{pair}.npz` instead of `_1e6`, `_1e8`, `_1e9`) because the horizons
  differ per preset; the horizon is stored in each file.
- Map features run as one job over all pairs (≈0.3 s per pair); every
  tracking stage is one job per pair.
- Replicas run for every pair (1 % of its orbits; smoke: 2 orbits × 2 copies).
- The resolved config is written to `results/<preset>/config.resolved.yaml`
  and passed to every job; `--config key=value` overrides (e.g.
  `context=cupy`) are validated by the same schema.
- The `generate` and `all` targets request every per-pair file explicitly so
  that deleting one regenerates it and only its downstream jobs.

## Task 12 (dataset)

- **No materialised feature matrix.** The full preset would need ~2 GB for
  2.4 M orbits × ~110 standardised features + masks, above the plan's ~1 GB
  budget; the dataset stage writes `dataset/targets.parquet` and
  `dataset/transforms.json`, and `henonda.dataset.load_lines` rebuilds the
  matrices from `orbits/*.parquet` and `map_features.parquet` when training.
- **log10 columns** (floors): SALI and GALI₂ (10⁻⁶), GALI₃ (10⁻¹²), GALI₄
  (10⁻¹⁸), REM (10⁻¹⁷), FLI/n, Birkhoff FLI and Lyapunov slope (10⁻⁸; their
  rare negative values are clipped), resonance distances (10⁻¹²), RDTs
  (10⁻¹⁶), ρ max ratio and J max/min (1), J relative spread (10⁻¹⁶); ε as
  log10(1 + ε). FLI, tunes, tune diffusion (already log10) and geometry stay
  linear.
- **Mask channels** are fixed by design: every orbit indicator column and the
  detuning-fit columns get one (geometry, map tunes, RDTs, resonance distances
  and ε never are NaN); an unexpected NaN raises.
- **Orbit tunes** (`qx`, `qy` from the in-line FMA) are model inputs; the
  design tunes of the pair are knobs and are not.
- `r_over_edge` is excluded from the inputs (geometry is r, α, J_x0, J_y0 as in
  the plan).
- **Robust standardisation** (added in task 13): a column whose training
  standard deviation is below 10⁻⁶ (1 + |mean|) is only centred, and
  standardised values are clipped to ±10. The smoke training split holds a
  single configuration, which made map features look constant (σ ≈ 10⁻¹²).

## Task 13 (models)

- **FLI threshold** uses the Birkhoff FLI at the last sample turn; the cut per
  horizon maximises balanced accuracy on training orbits; NaN (orbit or ghost
  lost) counts as chaotic. Predictions are 0/1, made monotone in k.
- **LightGBM**: learning rate 0.05, 31 leaves, min 5 rows per leaf, 0.9
  feature/bagging fractions, early stopping patience 25 (smoke 5) on the
  validation split; a horizon with one class in training is a constant.
- **Knob regressor** inputs: Qx, Qy, log10(1 + ε), M, Σ k₂, Σ μ, beam-beam ΔQ
  and d, the angle α, and (variant `knob_seed`) the seed index; target the
  tracked angular DA at the K horizons; 2 hidden layers of 64, full-batch AdamW
  (lr 3·10⁻³), best validation epoch kept.
- **Survival network**: d = 64 (smoke 32), 4 heads, feed-forward 2d, GELU,
  pre-norm transformer, a learned radial position embedding, FiLM as
  h·(1 + γ) + β; early-lost orbits are masked out of the attention keys;
  L_DA is the squared error of the connected angular DA normalised by the
  outermost radius; the best validation epoch of each member is kept; the
  ensemble averages hazard logits.

## Task 14 (aggregation, calibration, time head)

- **Temperature scaling** per horizon k on the calibration split: T_k
  minimises the Bernoulli NLL of the hazard at bin k over the orbits at risk
  (bin ≥ k), bounded to [0.05, 20]; a bin with one outcome keeps T = 1. The
  ensemble's averaged logits are scaled.
- **Conformal intervals**: split conformal on absolute residuals of the
  calibrated survival network at the label horizon, angular DA (calibration
  lines) and pair DA (calibration pairs); half-width = the ⌈(n+1)(1−α)⌉-th
  smallest residual, +∞ when n is too small (the smoke preset, n = 8 and 2).
- **Time-head models** (checked against PRAB 22, 104003 (2019), supplied by
  the owner, who asked for Model 2 and Model 4): Model 2, Eq. (20),
  D(N) = ρ*(κ/2e)^κ / ln^κ(N/N₀) with N₀ = 1 as in the paper's Hénon analysis;
  Model 4, Eq. (23), D(N) = ρ*/[−2eλ W₋₁(−(1/(2eλ))(ρ*/6)^(1/κ)(8N/7)^(−1/(λκ)))]^κ
  with λ = ½. Both are fitted for every configuration (`timehead.models`);
  Model 4 is the primary one for G4 (`timehead.primary`). The first version
  had the exponent −λ/κ instead of −1/(λκ); fixed after the check.
- **Time-head priors** (per configuration, non-centred over seeds):
  μ_logρ ~ N(median log DA + log 3, 1.5), σ_logρ ~ HalfNormal(0.3),
  μ_logκ ~ N(log 0.4, 0.8), σ_logκ ~ HalfNormal(0.3) (the paper's Hénon fits
  give κ ≈ 0.15–1 and ρ* of a few times D); likelihood Normal on log DA
  with σ ~ HalfNormal(0.1); DA ≤ 0 points are dropped. Fitted for every
  configuration with test or OOD pairs (fresh-seed OOD pairs are fitted
  separately from their training seeds), one Snakemake job each.
- **Time-head data**: model = tracked pair DA at the indicator sample turns +
  calibrated survival-network pair DA at the K horizons; comparator = tracked
  pair DA at every reported turn up to the label horizon.
- **Knob regressor scaling** got the same near-constant guard and ±10 clip as
  the dataset (the smoke training split has one configuration).

## Task 15 (evaluation, Stage 0, estimator)

- **E1–E7 and the go/no-go criteria.** The plan refers to "E1 to E7 from the
  Hénon pilot tab" and "the four go/no-go criteria of the pilot tab"; that tab
  is not in the repository. The experiments are mapped one to one onto the
  seven metrics of the plan's validation table (E1 IBS, E2 C-td, E3 angular DA
  MAE vs replica floor, E4 conformal coverage, E5 worst-seed Spearman, E6
  false-accept rate, E7 time-head error), each scored on the test split and on
  every OOD family. The provisional go/no-go criteria (thresholds in
  `evaluate.go_*`): G1 survival-network test IBS below LightGBM's; G2 test
  angular DA MAE at the label horizon ≤ 2 × max(replica floor, radial grid
  step); G3 test conformal coverage within 0.90 ± 0.05 at angle and pair level
  (n/a when the calibration set is too small); G4 time-head median relative
  error at the last target ≤ 1.5 × the tracked-DA comparator's. **These must be
  replaced by the pilot tab's definitions.**
- **IBS** integrates the Brier score over log t (trapezoid) between the first
  and last horizon; no IPCW is needed because censoring happens only at the
  label horizon. **C-td** is Antolini's concordance on up to 10⁶ random pairs.
- **Replica noise floor** of a line: mean |ΔDA| when one replicated orbit's
  outcome is replaced by each copy's (0 for lines without replicas).
- **E6 threshold**: 20th percentile of the tracked test pair DA at the label
  horizon (decision 8); configurations are judged on their worst seed.
- **Estimator**: stage cost = orbit-turns / best benchmark throughput of the
  matching mode (features: `all`, every tracking stage: `plain`); long and gold
  runs assume 60 % of the band orbits survive (`bench.survival_fraction`);
  training, time head and evaluation get a fixed 6 h allowance
  (`bench.train_hours`). `gpu_slots` = process count of the best plain-tracking
  throughput.
- **Bench line**: family A, ε = 8, Q = (0.168, 0.201), with an error multipole,
  initial conditions uniform in the disk r < 0.3.
- **GPU training**: with `context=cupy` the survival network trains on CUDA
  when PyTorch has it; LightGBM, the knob regressor and the NumPyro time head
  stay on the CPU.
- **Stage 0 CPU-vs-GPU criteria** (changed on the target PC, 2026-10-07): gcc
  and NVRTC kernels differ in the last bit after one turn, so chaotic orbits
  cannot agree orbit by orbit. The original criteria (loss turns identical for
  99.9 % of orbits, regular coordinates to 1e-12, indicators to 1e-6) were
  replaced by the statistical ones of the Stage 0 table in `docs/PLAN.md`,
  with tolerances about two orders of magnitude above the differences measured
  on the RTX 5070. A run must therefore stay on one context from start to
  finish: a tracking job checkpointed on the GPU is not resumed on the CPU.
- **xtrack GPU tests**: two tests of `tests/test_chaos_indicators.py` are
  deselected on `ContextCupy` (`serial_vs_openmp`, bit-identity across
  contexts; `dim6_fodo_cavity`, which calls the CPU-only `Particles.sort` on a
  6D ring). Neither path is used by the pipeline.
- **CUDA stack on the target PC**: CUDA 13 (`cupy-cuda13x`, PyTorch cu130)
  instead of the `cupy-cuda12x` / cu128 named in the plan, to match the
  driver and the PyTorch build that `environment.yml` installs.
