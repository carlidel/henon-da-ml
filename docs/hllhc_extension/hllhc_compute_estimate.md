# How much computing a full HL-LHC lattice simulation takes

Numbers measured on 13-14 October 2026 on the HL-LHC v1.5 collider of the
xtrack test data and, after AFS became reachable, on the real **HL-LHC v1.9
thin lattice** (`acc-models hl19`, levelling optics at beta* = 19 cm) with
beam-beam lenses installed and configured (details and caveats in
`hllhc_tracking_experiments.md`). The v1.9 numbers are the ones to use: the
thin v1.9 line has 45,627 elements per beam (17,061 after
`optimize_for_tracking`) against 23,668 (11,537) for v1.5, and costs 1.7
times more per particle-turn. Batch nodes are assumed 1.5 times slower than the laptop core
(the CERN pool spans about a factor 2 in HEPSPEC per core); losses reduce
the particle-turns of a 1e6-turn band by about 25 % (Hénon experience, band
from 0.5 to 1.1 of the 1e3-turn edge).

## The unit cost

| Quantity | Value |
| --- | --- |
| one particle-turn, **v1.9** collision lattice with beam-beam, one core, `optimize_for_tracking` | **0.27 ms** (laptop), about 0.41 ms (batch node); v1.5: 0.15 ms |
| the same without `optimize_for_tracking` | 0.73 ms (v1.9), 0.53 ms (v1.5): always optimise |
| 4 OpenMP threads on 128 particles | 1.3x faster only (0.21 ms on v1.9): use single-core jobs |
| one particle to 1e6 turns | 270 s (laptop), 410 s (batch) |
| one 1e6-turn label of 440 band orbits (one configuration, 25 % saved by losses) | 25 core-hours (laptop), 37 (batch) |
| configuring one configuration on v1.9 (matching with closed-orbit correction, IP2/8 levelling, coupling, beam-beam) | 7.5 min measured (2 min on v1.5 without orbit correction and levelling) |
| features of one configuration: 1e4 turns of 440 orbits with in-line FMA and statistics | 0.5 core-hours; x3 with FLI + SALI (two ghosts); detuning fit 2.5 min |
| chaos-indicator overhead beyond the extra particles | negligible (< 5 %) |

## What a configuration costs end to end

With the grid of the parameter-space proposal (11 angles x 40 band radii =
440 orbits, 16 replica orbits, FLI on 20 % of the configurations):

| Stage | Particle-turns | Batch core-hours | Jobs |
| --- | --- | --- | --- |
| configure + coarse (352 orbits x 1e3) + detuning + features (1e4 turns) | 6.5e6 | 0.9 | 1 |
| labels to 1e6 turns | 3.4e8 | 39 | 4 single-core jobs of about 10 h |
| total | 3.5e8 | 40 | 5 |

## The campaign of the proposal (`hl-lhc-ml`, preset `hllhc_v19`)

| Set | Configurations | Particle-turns | Core-hours |
| --- | --- | --- | --- |
| training set (train / val / cal / test, 280 / 40 / 40 / 40) | 400 | 1.4e11 | 16,000 |
| four OOD families | 96 | 3.4e10 | 3,800 |
| tune scan, collapse (25 x 25 grid, upper triangle, 231 points) | 231 | 8.1e10 | 9,300 |
| tune scan, levelling end | 231 | 8.1e10 | 9,300 |
| octupole scan along the diagonal (16 x 25) | 400 | 1.4e11 | 16,000 |
| **total** | **1,358** | **4.7e11** | **54,400** |

6,790 HTCondor jobs. Wall time at a sustained share of the pool (15 % added
for the DAG tail and retries): 10 days at 250 cores, 5 days at 500, 2.6 days
at 1,000, 1.3 days at 2,000. The ATS accounting group routinely runs several
hundred to a few thousand cores; two weeks of calendar time is the realistic
figure for the whole campaign, four to five days for the training set alone.

The minimal variant (200 training configurations, two OOD families of 16,
one tune scan): 463 configurations, 1.9e4 core-hours, about 3.5 days at 250
cores. The learning curve measured on the Hénon data
(`learning_curve.md`) is what decides between 200 and 400.

## For comparison: what the physics group already pays

One IPAC'24-style tune scan as `DA_study_HL19` runs it (231 points x 640
particles x 1e6 turns, 5 jobs of 128 particles on 4 cores per point):
1.1e11 particle-turns, about 12,600 core-hours on v1.9 (the 4 threads are
only 1.3 times faster than one), 1,155 jobs of about 8 h. The training set of
the proposal costs 1.3 such scans; the whole campaign 4.3. Once the model is
trained, predicting a new scan costs the features stage only: 231 x 0.9 =
210 core-hours, 45 times less than tracking it.

## Where the gain is and where it is not

- **Prediction vs tracking.** A predicted scan needs the configure + features
  job per point (0.9 core-hours) against 40 for the tracked one: the gain of
  100 in turns becomes about 45 in cost because matching and the coarse scan
  do not shrink. If the matching is done once per working point and shared
  (it is today repeated for every one of the 5 chunks in the colleagues'
  framework), their own scans would also get cheaper by 10–20 %.
- **Break-even.** The training set and OOD families cost 19,800 core-hours
  = 1.6 tracked scans; the method pays for itself from the second predicted
  scan on, provided one model serves several scans (optics, filling
  schemes), which is exactly what the OOD families test.
- **GPUs.** Not useful for the tracking: each configuration is a different
  lattice with 440 particles, far below the 1e4–1e5 particles a GPU needs
  (Hénon Stage 0: 15 times slower than estimated at 1,320 particles). No GPU
  timing was made here (owner's decision: the laptop card is not
  representative for double precision); training uses a GPU (one HTCondor
  GPU job or the laptop) for a few hours.
- **Storage.** Per configuration: configured line 2–4 MB zipped, orbit table
  about 0.5 MB, labels 0.2 MB, checkpoints 0.1 MB per label job; 1,358
  configurations: about 10 GB on EOS, 1 GB once collected into HDF5 without
  the lines.
- **What would change the numbers.** Denser angular sampling (cost linear in orbits); labels beyond
  1e6 turns (linear in turns: 1e7 would be 10 scans' worth per set, which is
  why the campaign stops at 1e6).
