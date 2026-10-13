# HL-LHC lattice experiments with the chaos-indicators xtrack

What was run on 13 October 2026 on the laptop (Intel Core Ultra 9 275HX, 24
threads, RTX 5070 Laptop 8 GB), in the environment `~/.venvs/hllhc` (xtrack
0.115.5 from branch `feature/chaos-indicators`, xfields 0.27.4, xmask 0.5.5).
Scripts in `hllhc_study/scripts/`, raw outputs (JSON and logs) in
`hllhc_study/outputs/` (git-ignored; the numbers are reproduced here).

## 1. Which lattice

The colleagues' lattice (HL-LHC v1.9, `/afs/cern.ch/eng/acc-models/lhc/hl19/`)
is on AFS and was not reachable from outside CERN. The experiments use the
HL-LHC v1.5 collider that xtrack ships for its tests,
`../xtrack/test_data/hllhc15_collider/collider_00_from_mad.json`: an xsuite
`Environment` with `lhcb1`, `lhcb2` and the two closed-orbit reference lines,
built by xmask from MAD-X (round optics, beta* = 15 cm in IP1/5, 7 TeV). It
has 23,668 elements per beam (12,532 drifts, 8,918 thin multipoles, 2,194
markers, 16 crab cavities, 8 RF cavities) and no beam-beam lenses; every knob
is zero as loaded, including the RF voltage, so a 6D twiss fails until the
knobs are set. v1.9 has the same structure (thin sequence of about the same
length; the colleagues' configs show the same beam-beam layout), so the cost
per turn should transfer within tens of per cent; redo `02_configure_bb_time_fli.py`
on `lhc_thin.json` when AFS access is available.

## 2. Composition of a collision configuration (`02_configure_bb_time_fli.py`)

Steps, mirroring `DA_study_HL19`:

1. `xt.load` of the collider (5 s), knobs: `vrf400 = 16` MV, crossing
   `on_x1 = on_x5 = 250`, `on_x2 = -170`, `on_x8 = -250` murad, separations,
   `on_disp = 1`, crab cavities `on_crab1 = on_crab5 = -190` murad, experiment
   magnets on, octupoles `i_oct_b1 = i_oct_b2 = -235` A.
2. Trackers for both beams (first compilation of the CPU kernels: 25 s; later
   builds are cached). 6D twiss: Qx = 62.3071, Qy = 60.3160 (not rematched;
   the octupoles and the crossing bumps move the tunes from 62.31/60.32),
   Q'x = 3.06, Q'y = 1.75, Qs = 2.12e-3, beta* = 15.1 cm.
3. Beam-beam lenses with xfields through the environment accessor:
   `collider.xfields.install_beambeam_interactions(clockwise_line='lhcb1',
   anticlockwise_line='lhcb2', ip_names=[ip1, ip2, ip5, ip8],
   delay_at_ips_slots=[0, 891, 0, 2670], num_long_range_encounters_per_side=
   {ip1: 25, ip2: 20, ip5: 25, ip8: 20}, num_slices_head_on=11,
   harmonic_number=35640, bunch_spacing_buckets=10, sigmaz=0.076)` (4.8 s) and
   `configure_beambeam_interactions(num_particles=2.2e11, nemitt_x=nemitt_y=2.5e-6)`
   (79 s, twiss of both beams inside). Result per beam: 180
   `BeamBeamBiGaussian2D` long-range lenses and 44 `BeamBeamBiGaussian3D`
   head-on slices (4 IPs x 11); tune shift with beam-beam dQx = -0.0045,
   dQy = -0.0046.
4. The configured collider is saved (`hllhc_study/outputs/hllhc15_collision_bb.json`)
   for the later scripts.

## 3. Cost of a particle-turn (128 particles at 4–8 sigma, delta = 2.7e-4, 20 turns)

| Line | Elements | Context | us per particle-turn |
| --- | --- | --- | --- |
| as loaded, no beam-beam | 23,668 | 1 thread | 526 |
| `optimize_for_tracking`, no beam-beam | 11,089 | 1 thread | 126 |
| `optimize_for_tracking`, no beam-beam | 11,089 | OpenMP 4 threads | 96 |
| `optimize_for_tracking`, beam-beam on | 11,537 | 1 thread | 158 (145 in a second run) |
| `optimize_for_tracking`, beam-beam on | 11,537 | OpenMP 4 threads | 124 |

So one particle-turn of the collision lattice costs about 0.15 ms on one
laptop core: a 1e6-turn label of one particle is 150 s, of the 440 band
orbits of one configuration about 18 core-hours before accounting for the
particles lost on the way. `optimize_for_tracking` is worth a factor 4 and
must be applied in every job (after `build_particles`, which needs a twiss).
OpenMP on 128 particles gives only 1.3x with 4 threads: batch jobs should be
single-core, with the orbits of a configuration split over several jobs,
rather than 4-core jobs as in the colleagues' setup.

GPU: not timed, on the owner's instruction (the laptop GPU is a gaming card with
poor double-precision throughput and would not represent the batch GPUs). The
Hénon Stage 0 showed that a GPU needs 1e4–1e5 particles per line to be
efficient; each HL-LHC configuration is a different lattice with 440
particles, so GPUs are not planned for the tracking, only for training.
`03_gpu_timing.py` stays in the folder for a batch GPU test if ever wanted.

## 4. Chaos indicators on the beam-beam lattice (64 particles, 20 turns, OpenMP 4)

| Call | Result |
| --- | --- |
| `compute_tangent_indicators(..., n_ghosts=2, displacement=1e-8, renorm_every=5, metric=metric_from_twiss(tw, dim=6), dim=6)` | runs; FLI(20) median 0.39, range [-0.09, 1.04]; SALI ~ 1; all 64 valid; 4.0 s incl. compilation |
| same with `dim=4` (transverse metric, upper-left 4x4 block of W^-1) | identical FLI/SALI to 3 digits; 0.4 s |
| `compute_fma(line, p, window=10, metric=metric4, closed_orbit=co4)` (standalone BirkhoffTuneMonitor between one-turn calls) | Qx median 0.3104, Qy median 0.3085 (amplitude-detuned orbit tunes), diffusion median 10^-1.9 (20 turns only); 4.1 s |
| `compute_indicators(..., indicators=('fli','sali','fma'), n_ghosts=2, dim=4, fma_window=10, closed_orbit=co4)` | one pass, 0.6 s = 192 particles x 20 turns x 0.15 ms |

Conclusions for the pipeline:

- The chaos module works unchanged on a 6D collider line with beam-beam
  lenses, crab cavities and RF; the metric from the twiss `W_matrix` and the
  closed orbit at the start of the line are all it needs. 6D ghosts (with
  `zeta`, `pzeta` displaced) work; the 4D metric gives the same FLI here and
  is what the HL-LHC pipeline uses, with the frequency analysis always 4D.
- REM is not available (beam-beam elements are not backtrackable), which the
  Hénon ablation says costs nothing for the DA.
- The cost of the indicators is the cost of the extra particles: FLI with one
  ghost doubles the feature pass, FLI + SALI with two ghosts triples it.
  Everything else (renormalisation kernels, tune monitor) is negligible at
  0.15 ms per particle-turn.
- A BirkhoffTuneMonitor and a ParticlesMonitor can be inserted at the start
  of the line, so the frequency analysis and the orbit statistics come out of
  the same single pass as the plain tracking (`hllhcml.features`).

## 5. What a configuration costs in the colleagues' setup (for comparison)

Their tracking job: 128 particles x 1e6 turns on 4 cores
(`xo.ContextCpu(omp_num_threads=4)`), `testmatch` flavour. With the numbers
above (124 us per particle-turn with 4 threads on the laptop, batch nodes
assumed 1.5x slower, 25 % of the particle-turns saved by losses) that is
about 5.0 h per job, 5 jobs per working point, 1,155 jobs for a 231-point
tune scan: 1.1e11 particle-turns, about 7.3e3 core-hours (the 4 threads
are only 1.3x faster than one), 1–2 weeks of wall time at the group's usual
share. This is the "already a big effort" the owner mentioned, and the scale
every number in `hllhc_compute_estimate.md` is compared with.

## 6. Local smoke run of the `hl-lhc-ml` pipeline (same lattice, 13 Oct 2026)

`configs/smoke.yaml` of `../../hl-lhc-ml` (3 angles x 6 band radii, features
at 1e3 turns with FLI/SALI, labels at 1e4 turns in two orbit chunks), run
with `hllhcml job --local`:

| Job | Wall time on the laptop | Notes |
| --- | --- | --- |
| `base hllhc15_round_150` | 74 s | load, knobs, beam-beam lenses installed, two trackers built, saved as zip (17 MB) |
| `configure H00000` | about 5 min | 120 s of matching + beam-beam configuration, 83 s detuning fit, 1 s coarse scan (24 orbits x 100 turns), 76 s features (18 orbits + 2 ghosts each, 1e3 turns, incl. kernel compilations) |
| `labels H00000 0` | about 1.5 min | 9 orbits + 6 replicas to 1e4 turns: 4 s of tracking, the rest is loading the line and compiling |
| `collect` | seconds | labels (loss turns, DA(N) per angle and pair, smallest lost amplitude), replicas and map features in the Hénon schema; `generation_summary.json` |

Lessons that went into the code:

- `XSUITE_ALLOW_KERNEL_COMPILATION=1` is required (no prebuilt kernels for
  the chaos branch); each job compiles once (25–60 s). xdeps logs every
  expression update at INFO level: silence it or the logs explode.
- The tune monitor and the statistics monitor must sit where the
  longitudinal coordinates do not leak into the transverse normalisation.
  The monitor uses the 4x4 block of W^-1 on (x, px, y, py); with
  delta = 2.7e-4 the dispersive offset at the line start (D of order metres)
  is 2–3 sigma, and at IP1/IP5 the crab cavities turn the synchrotron
  oscillation (zeta up to about 20 cm) into an x offset of about 2 sigma.
  Either way the Birkhoff rotation number of the inner orbits is meaningless
  (small-amplitude tune 0.41 at the line start, 0.38 at IP1, for a lattice
  tune of 0.3007). `hllhcml.features.observation_point` now minimises the
  normalised leakage of (0, delta) and (delta x bets0, 0) through the
  zeta/delta columns of W^-1 over the ring; on the smoke lattice it picks a
  drift in a straight section and the small-amplitude tunes come out at
  0.311 / 0.319 with a fit residual of 0.007 (the rest is the nonlinear
  head-on beam-beam detuning at 1–3 sigma, which the linear fit absorbs: the
  detuning coefficients are descriptors, not octupole constants). The
  amplitude statistics of regular band orbits also became plausible
  (rho_max / rho_0 1.03–1.13 instead of 1.4).
- The detuning fit costs about 80 s because it tracks on a copy of the line
  (own monitor, own kernel compilation); acceptable inside the 0.6 h job.
- Matching is done without beam-beam, as in the colleagues' framework; the
  configured beam-beam then shifts the tunes by about −0.005 and the
  chromaticity by about +1; both twiss values are recorded as map features.
- `optimize_for_tracking` must come after `build_particles` (which needs a
  twiss) and after the monitors are inserted; it keeps the monitors.

## 7. The real HL-LHC v1.9 lattice (14 Oct 2026, AFS over sshfs)

Files copied to `~/.cache/hllhc/acc-models-hl19/` (`xsuite/lhc_thin.json`,
md5 `9354a64c…`, 25 MB; `strengths/cycle_round_v0/`, 149 files). The
official pp cycle (`scenarios/cycle/pp/*/readme.yaml`) runs at 6.8 TeV with
collapse at beta* = 1.0 m (crab 0, I_MO -300 A, Q' 20), a luminosity ramp to
0.62 m (crab 0 -> 190 murad, I_MO -300 -> -60 A, Q' 20 -> 5) and 15 levelling
steps to 0.15 m (crab 190, I_MO -60, Q' 5); knobs `i_mo.b1/b2`, `on_dx1hs`,
`on_x2v = on_x8v = 200`, `on_sep8h = 0.043`, no `on_disp`. The colleagues'
error tables are in a private AFS area (permission denied).

`hllhcml` on v1.9 (`hl-lhc-ml/configs/hllhc_v19_laptop.yaml`, levelling step
11 at 19 cm, the colleagues' optics; official knobs
`configs/collider_hl19_official.yaml`): `base` 176 s (45,627 elements per
beam, 224 beam-beam lenses, closed-orbit reference model); `configure`
7.5 min (closed-orbit correction, tune/chroma/coupling matching, IP2/8
levelling, beam-beam with the worst bunch 150 of the 2760-bunch scheme),
detuning fit 2.5 min, features 2.3 min (18 orbits, 2 ghosts, 1e3 turns);
labels and collect as on v1.5. Two fixes were needed: the v1.9 model has no
`on_disp` (the colleagues' knob expressions and their orbit-correction
reference used it), so the official knob description sets `on_dx1hs/5vs`
directly and the reference knobs are mapped to the knobs that exist. The
observation point of the monitors fell on a beam-beam lens next to IP8
(Dx = 1 mm, no crab coupling); the detuning fit became clean
(q0x = 0.3043 for a matched tune of 0.30522 and a beam-beam shift of -0.007;
residual 0.001; a_xx = 3.8e-4 per sigma^2 at +291 A).

Unit cost on v1.9 (`04_time_hl19.py`, 128 particles at 4-8 sigma, 20 turns,
beam-beam configured):

| Line | Elements | Context | us per particle-turn |
| --- | --- | --- | --- |
| as loaded | 45,627 | 1 thread | 727 |
| `optimize_for_tracking` | 17,061 | 1 thread | 270-273 |
| `optimize_for_tracking` | 17,061 | OpenMP 4 threads | 206 |

So **0.27 ms per particle-turn** on v1.9 against 0.15 ms on v1.5 (1.7x more
elements after optimisation). A second run while the GPU was training gave
0.32 ms (the laptop is power-limited, so concurrent load slows the cores by
up to 20 %); the batch-node slowdown factor of 1.5 in the estimates absorbs
this. Switching the lenses off with `scale_strength = 0` does not remove
their cost (0.320 against 0.325 ms), so the beam-beam-off case was not
separated on v1.9; on v1.5, where the lenses were removed from the line,
they cost 25 %. Every estimate (`hllhc_compute_estimate.md`,
`hl-lhc-ml/docs/resources_and_time.md`, `hl-lhc-ml/docs/cost_estimate_hllhc_v19.md`)
uses 273 us.
