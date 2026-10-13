# Where the Hénon study stands, in one page

**What we have.** A complete, resumable pipeline, 1,808 Hénon configurations
tracked to 1e6 turns (264 to 1e8, 10 to 1e9), five models, calibrated
intervals, seven experiments, a report. Everything is archived in two HDF5
files and reproducible.

**What it shows.** From 1e4 turns of plain tracking the survival network
predicts survival and DA at 1e6 turns better than every baseline (Brier 0.050
vs 0.068 for LightGBM, concordance 0.935 vs 0.899) and with 4–5 times smaller
DA error than tracking of the same cost, on held-out pairs and on a 2,500-point
tune scan it never saw. It ranks configurations like tracking does (Spearman
0.987). The chaos indicators that need extra tracking are not needed for the
DA: frequency analysis plus orbit statistics is enough, so a prediction costs
exactly one short tracking run. Two read-out mistakes were found and fixed
(product of probabilities, inputs outside the training range); both apply to
any such model.

**What it does not show.** That any of this holds on a real 6D lattice with
beam-beam. The absolute accuracy (3.9 radial grid steps, 1–6 % of the DA) is
borderline against the 0.5 sigma resolution of the HL-LHC maps, and 4 of 10
bad configurations pass the acceptance test. The extrapolation to 1e7–1e9
turns is within 4–6 %, but its intervals are wrong and the fits are fragile;
you said this is a stretch goal, and the data agree.

**What I would do next, in order.**

1. Keep the angular-mean DA (and other constructs that average over the
   angular sampling) as the figure of merit, never the minimum over angles,
   which is an unstable observable of a chaotic phase space; add an
   acceptance margin from the conformal interval (hours on the existing data).
2. Measure the learning curve (25 to 280 training configurations): it sets the
   size of the HL-LHC training set, which is the whole cost question.
3. Try the edge-position formulation as the DA head: it was the best on
   validation and removes the read-out problem by construction.
4. Then the HL-LHC pilot: 50 configurations of `hl-lhc-ml` before the rest.

**The HL-LHC campaign in numbers** (details in `hllhc_compute_estimate.md`
and `../../hl-lhc-ml/docs/resources_and_time.md`): a particle-turn of the
real v1.9 collision lattice with beam-beam costs 0.27 ms on one core; a
configuration with 440 orbits to 1e6 turns is 40 core-hours; the proposed
campaign (400 training + 96 OOD configurations and three benchmark scans) is
54,000 core-hours, about 4 of the tune scans the group already runs, two to
four weeks of calendar time on HTCondor. The training set alone is 1.3 scans;
a predicted scan then costs 45 times less than a tracked one. The pipeline
has run end to end on the v1.9 lattice on the laptop; nothing is submitted.

**Decisions I need from you** are listed at the end of
`parameter_space_proposal.md` (energy, optics files, intensity knob vs
levelling, error tables, number of angles) and in the TODO lines of
`hl-lhc-ml/configs/hllhc_v19.yaml` (EOS and AFS paths).
