# Resources and time of the initial HL-LHC campaign

Answer of 14 Oct 2026 to the open question: what does a *first* HL-LHC
campaign cost, before the full proposal (1,358 configurations, 54,400
core-hours) is committed? All numbers come from the `hllhcml estimate` cost
model (`hl-lhc-ml/src/hllhcml/estimate.py`): 0.27 ms per particle-turn
measured on the v1.9 lattice with beam-beam (laptop core), x1.5 for a batch
core, 75 % of the band particle-turns tracked (losses), 8 min matching per
configuration, 3 min overhead per job, 15 % for DAG tail and retries. Grid
per configuration: 11 angles, 440 band orbits + 16 replicas, features to
1e4 turns, labels to 1e6 turns. One configuration = 40 batch core-hours,
5 single-core jobs (one ~1 h configure + features job, four ~10 h label
jobs).

## The initial campaign, in three steps

| Step | Content | Configurations | Jobs | Core-hours | Compute time at 250 cores | Realistic calendar |
| --- | --- | --- | --- | --- | --- | --- |
| 0. HTCondor smoke | `configs/smoke.yaml`, v1.5 offline collider, toy grid | 9 | 28 | < 5 | minutes | half a day on lxplus (tarball, EOS, first submit, debugging) |
| 1. Pilot | `configs/hllhc_v19_pilot.yaml`: 50 training-distribution configurations (35/5/5/5) + a coarse tune scan at the end of levelling (13 x 13 at step 0.002, upper triangle, 66 points) | 116 | 580 | **4,640** | 0.9 days | **2-3 days** (critical path ~11 h: one configure job, then 10 h label jobs) |
| 2. Minimal variant | 200 training + 2 OOD families of 16 + one full tune scan (231 points) | 463 | 2,315 | **18,500** | 3.5 days | **1-1.5 weeks** |
| **Initial campaign (1 + 2)** | | **579** | **2,895** | **~23,000** | 4.4 days | **about 2 weeks**, plus the gap to read the pilot |

For scale: one IPAC'24-style tune scan as `DA_study_HL19` runs it is
1.1e11 particle-turns, 12,600 core-hours of CPU work (and about 39,000
core-hours *allocated*, since each of its 1,155 jobs reserves 4 cores for a
1.3x OpenMP gain). The pilot costs about 0.4 of that scan; the whole initial
campaign about 1.8.

Step 2 is the same as the full proposal minus the second tune scan, the
octupole scan and two OOD families. Extending later to the full proposal
adds 31,000 core-hours (another 1-2 weeks).

## What the pilot is for, and the go/no-go

The pilot decides whether step 2 is worth running. It does **not** measure
the final DA accuracy: 35 training configurations are below the 80 where the
Hénon learning curve became draw-dependent (`learning_curve.md`). It checks:

1. the HTCondor chain on the real v1.9 lattice (matching success rate on
   random working points, job wall times against the 24 h `tomorrow` limit,
   real batch-node speed, real loss fraction);
2. that 1e4-turn features carry the 1e6-turn signal on a 6D lattice with
   beam-beam (E1/E2 against the baselines, angular-mean DA only);
3. the equal-cost comparison on a small IPAC-like map.

After the pilot, re-run `hllhcml estimate` with the measured unit cost,
slowdown and loss fraction before submitting step 2.

## Other resources

| Resource | Pilot | Initial campaign |
| --- | --- | --- |
| EOS | ~0.5 GB (configured lines dominate) | ~4 GB; < 0.5 GB collected to HDF5 without the lines |
| AFS submit dir | ~1,200 out/err files | ~6,000 files, batches of 100 configurations |
| Memory per job | < 3 GB (`request_memory = 3000` for configure jobs) | same |
| GPU | none for tracking; training on the laptop GPU, < 1 h | a few hours |
| People | one check per day, the pilot read-out (1 day) | same |

## How uncertain these numbers are

- **Batch-core speed** (assumed 1.5x slower than the laptop core, not
  measured): range 1.0-2.0 moves every figure by -33 % / +33 %. The pilot
  measures it.
- **Loss fraction** (75 % of band particle-turns tracked, taken from the
  Hénon study): plausible range 0.6-0.9, i.e. -20 % / +20 % on the labels.
- **Matching failures** on random working points lose configurations, not
  time; unknown rate on v1.9 (the laptop run matched one working point).
- **Fair share**: calendar time scales inversely with the cores the ATS
  group actually gets; at 150 cores the initial campaign is about 3 weeks.
- **Multipolar errors**: the WISE tables are not readable yet; the errors
  change element strengths, not the element count, so the cost per turn
  should not change appreciably (not measured).

Combined: the initial campaign is **15,000-32,000 core-hours**, central value
23,000; the pilot alone 3,000-6,500.

## What has to happen before step 0

The physics decisions are taken and the quotas approved (owner, 14 Oct 2026;
`parameter_space_proposal.md`, end). Presets: `hl-lhc-ml/configs/hllhc_v19_pilot.yaml`
(step 1), `hllhc_v19_minimal.yaml` (step 2), `hllhc_v19.yaml` (full). The
decisions do not change the cost (the intensity and the crab sign do not change
the work per turn; 11 angles as estimated). Only open: who submits. That is one
file, `hl-lhc-ml/configs/sites/<name>.yaml` (copy of `example.yaml`: CERN
user, accounting group; EOS and AFS paths follow from the user), selected with
`HLLHCML_SITE=<name>`; then the HTCondor steps of `hl-lhc-ml/htcondor/README.md`
from lxplus.
