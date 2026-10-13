# How much computing a full HL-LHC lattice simulation takes

Numbers measured on 13 October 2026 on the HL-LHC v1.5 collider of the xtrack
test data with beam-beam lenses installed and configured (details and caveats
in `hllhc_tracking_experiments.md`). The v1.9 lattice should be within tens
of per cent. Batch nodes are assumed 1.5 times slower than the laptop core
(the CERN pool spans about a factor 2 in HEPSPEC per core); losses reduce
the particle-turns of a 1e6-turn band by about 25 % (Hénon experience, band
from 0.5 to 1.1 of the 1e3-turn edge).

## The unit cost

| Quantity | Value |
| --- | --- |
| one particle-turn, collision lattice with beam-beam, one core, `optimize_for_tracking` | 0.15 ms (laptop), about 0.23 ms (batch node) |
| the same without `optimize_for_tracking` | 0.53 ms: always optimise |
| 4 OpenMP threads on 128 particles | 1.3x faster only: use single-core jobs |
| one particle to 1e6 turns | 150 s (laptop), 230 s (batch) |
| one 1e6-turn label of 440 band orbits (one configuration, 25 % saved by losses) | 14 core-hours (laptop), 21 (batch) |
| configuring one configuration (matching, levelling, beam-beam, closed orbit) | 2–8 min, dominated by the matching |
| features of one configuration: 1e4 turns of 440 orbits with in-line FMA and statistics | 0.3 core-hours; x3 with FLI + SALI (two ghosts) |
| chaos-indicator overhead beyond the extra particles | negligible (< 5 %) |

## What a configuration costs end to end

With the grid of the parameter-space proposal (11 angles x 40 band radii =
440 orbits, 16 replica orbits, FLI on 20 % of the configurations):

| Stage | Particle-turns | Batch core-hours | Jobs |
| --- | --- | --- | --- |
| configure + coarse (352 orbits x 1e3) + detuning + features (1e4 turns) | 6.5e6 | 0.6 | 1 |
| labels to 1e6 turns | 3.4e8 | 22.5 | 4 single-core jobs of about 6 h |
| total | 3.5e8 | 23 | 5 |

## The campaign of the proposal (`hl-lhc-ml`, preset `hllhc_v19`)

| Set | Configurations | Particle-turns | Core-hours |
| --- | --- | --- | --- |
| training set (train / val / cal / test, 280 / 40 / 40 / 40) | 400 | 1.4e11 | 9,300 |
| four OOD families | 96 | 3.4e10 | 2,200 |
| tune scan, collapse end (25 x 25 grid, upper triangle, 231 points) | 231 | 8.1e10 | 5,400 |
| tune scan, levelling end | 231 | 8.1e10 | 5,400 |
| octupole scan along the diagonal (16 x 25) | 400 | 1.4e11 | 9,300 |
| **total** | **1,358** | **4.7e11** | **31,700** |

6,790 HTCondor jobs. Wall time at a sustained share of the pool (15 % added
for the DAG tail and retries): 6 days at 250 cores, 3 days at 500, 1.5 days
at 1,000, 0.8 days at 2,000. The ATS accounting group routinely runs several
hundred to a few thousand cores; a week of calendar time is the realistic
figure for the whole campaign, two to three days for the training set alone.

The minimal variant (200 training configurations, two OOD families of 16,
one tune scan): 463 configurations, 1.1e4 core-hours, about 2 days at 250
cores.

## For comparison: what the physics group already pays

One IPAC'24-style tune scan as `DA_study_HL19` runs it (231 points x 640
particles x 1e6 turns, 5 jobs of 128 particles on 4 cores per point):
1.1e11 particle-turns, about 7,300 core-hours (the 4 threads are only 1.3
times faster than one), 1,155 jobs of about 5 h. The training set of the
proposal costs 1.3 such scans; the whole campaign 4.3. Once the model is
trained, predicting a new scan costs the features stage only: 231 x 0.6 =
140 core-hours, 50 times less than tracking it.

## Where the gain is and where it is not

- **Prediction vs tracking.** A predicted scan needs the configure + features
  job per point (0.6 core-hours) against 23 for the tracked one: the gain of
  100 in turns becomes about 40 in cost because matching and the coarse scan
  do not shrink. If the matching is done once per working point and shared
  (it is today repeated for every one of the 5 chunks in the colleagues'
  framework), their own scans would also get cheaper by 10–20 %.
- **Break-even.** The training set and OOD families cost 11,500 core-hours
  = 1.6 tracked scans; the method pays for itself from the second predicted
  scan on, provided one model serves several scans (optics, filling
  schemes), which is exactly what the OOD families test.
- **GPUs.** Not useful for the tracking: each configuration is a different
  lattice with 440 particles, far below the 1e4–1e5 particles a GPU needs
  (Hénon Stage 0: 15 times slower than estimated at 1,320 particles). The
  GPU timing script (`03_gpu_timing.py`) is in place for when CuPy sees the
  CUDA libraries in the `hllhc` environment; training uses a GPU (one
  HTCondor GPU job or the laptop) for a few hours.
- **Storage.** Per configuration: configured line 2–4 MB zipped, orbit table
  about 0.5 MB, labels 0.2 MB, checkpoints 0.1 MB per label job; 1,358
  configurations: about 10 GB on EOS, 1 GB once collected into HDF5 without
  the lines.
- **What would change the numbers.** The v1.9 lattice (same structure, to be
  measured); denser angular sampling (cost linear in orbits); labels beyond
  1e6 turns (linear in turns: 1e7 would be 10 scans' worth per set, which is
  why the campaign stops at 1e6).
