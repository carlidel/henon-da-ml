# Parameter space for the HL-LHC data set: proposal

Decisions for the first HL-LHC campaign of the chaos-indicator / survival-network
method validated on the Hénon map. Short by design; the reasoning is one line
per row. The benchmark the campaign must reproduce is the IPAC'24 beam-beam
scan family (C. Droin et al., THPC77): minimum DA over 10^6 turns on a
(Qx, Qy) grid at step 0.001 in the upper tune triangle, per optics step of the
collision cycle, repeated over octupole current, emittance and filling scheme,
read against a 6 sigma target with 0.5 sigma colour steps and a quoted
0.2 sigma statistical noise.

## Fixed (not varied in the first campaign)

| Item | Value | Reason |
| --- | --- | --- |
| Lattice | HL-LHC v1.9 thin, acc-models `hl19/xsuite/lhc_thin.json` | what the colleagues use; v1.5 offline copy only for development |
| Energy | 6.8 TeV | the official acc-models `hl19` pp cycle (`scenarios/cycle/pp`) runs collapse, luminosity ramp and levelling at p0c = 6.8 TeV; IPAC'24 (v1.6) used 7 TeV |
| Beam | Beam 1 | halves the cost; beam 2 is an out-of-distribution (OOD) family |
| Momentum offset | delta = 2.7e-4 | DA convention of every HL-LHC study |
| Bunch length | 7.61 cm | baseline |
| Linear coupling | &#124;C-&#124; = 1e-3 after matching | baseline of the framework |
| IP2 / IP8 | separation levelling to 5 sigma and 2e33 cm^-2 s^-1, angles as in `config_collider.yaml` | not a design knob of the scans |
| Half crossing angle IP1/5 | 250 murad | fixed in IPAC'24 Table 1; the normalised separation still varies through beta*, emittance and intensity |
| Multipolar errors | WISE tables on (arc, IR1/5 triplets and D2), one realisation | the framework ships exactly one table; no random seeds exist in it |
| Filling scheme and bunch | worst bunch of the 2760-bunch 25 ns scheme (`get_worst_bunch`) | IPAC'24 choice; other schemes are OOD families |

## Varied (training distribution, Sobol sampling in the box)

| Knob | Range or set | Why this range |
| --- | --- | --- |
| Fractional Qx | [0.300, 0.335] | scans cover 0.305–0.329; margin so the scan is interpolation |
| Fractional Qy | [0.300, 0.335] with Qy >= Qx + 0.004 | upper triangle only (tune split >= 5e-3 against coupling-driven instabilities, as in the scans); lower triangle is an OOD family |
| Octupole current I_MO | [-600, +600] A (knob `i_mo.b1/b2` of the model) | the octupole scan of the repository; the official cycle uses -300 A at collapse, ramping to -60 A for levelling |
| Chromaticity Q'x = Q'y | [5, 20] | the official cycle: 20 at collapse, ramping to 5 for levelling; 15 in IPAC'24 |
| Bunch intensity N_b | [1.0, 2.3] x 10^11 p/b, set directly (IP1/5 intensity levelling off) | levelling end to collapse start (IPAC'24 Table 2); setting it directly keeps the knob independent of the optics |
| Normalised emittance (x = y) | [2.0, 3.0] mum | 2.3–2.7 mum in IPAC'24 |
| Optics step (beta* IP1/5) | 4 files of `hl19/strengths/cycle_round_v0` taken from the official pp cycle: `collapse/collapse_A100cmC100cmA10mL150cm_0.madx` (1.0 m, collapse), `lumiramp/lumiramp_A62cmC62cmA10mL150cm_6.madx` (0.62 m, end of the luminosity ramp = start of levelling), `levelling/levelling_A29cmC29cmA10mL150cm_7.madx` (0.29 m, mid levelling), `levelling/levelling_A15cmC15cmA10mL150cm_14.madx` (0.15 m, end of levelling); round optics only | categorical, chosen equally; `levelling_A41cmC41cmA10mL150cm_5.madx` (0.41 m) and the flat optics are OOD families |
| Crab-cavity angle | [0, 190] murad in the sign convention of the `hl19` knobs `on_crab1/5` | the official cycle ramps the crab angle from 0 (collapse) to 190 murad during the luminosity ramp and keeps 190 through levelling; IPAC'24 quotes -190 in the v1.6 convention; continuous so the model is not tied to the cycle values |
| Beam-beam | on for 90 % of the configurations, lenses off (`beambeam_scale = 0`) for 10 % | anchors the pure-lattice DA and gives the "new element" axis of the Hénon study |

Eight knobs (7 continuous, 1 categorical). The knob values are *not* inputs of
the survival network, as in the Hénon study; the configuration reaches the
network only through map-level features (matched tunes, chromaticity, &#124;C-&#124;,
linear and beam-beam tune shifts, normalised beam-beam separations per IP,
octupole detuning coefficients from a short amplitude scan, resonance
distances) and through the orbit features of the 10^4-turn tracking. A knob
regressor on the raw knobs stays as the baseline it was.

## Out-of-distribution families (never used for training or calibration)

| Family | Content | Size |
| --- | --- | --- |
| Lower tune triangle | Qy <= Qx - 0.004 | 24 configurations |
| New optics | one cycle step not in training (e.g. beta* 0.41 m) or the flat optics | 24 |
| New filling scheme | worst bunch of the 2464-bunch hybrid 8b4e scheme | 24 |
| Beam 2 | same knobs, beam 2 tracked | 24 |

## Grid scans (the benchmark, labels to 10^6 turns for every point)

| Scan | Points | Note |
| --- | --- | --- |
| Tune scan, collapse end, round | 25 x 25 grid, upper triangle with split >= 0.004: 231 points | the IPAC'24 Fig. 1A geometry |
| Tune scan, levelling end, round | 231 | the IPAC'24 Fig. 3B geometry |
| Octupole scan along the diagonal, collapse end | 16 Qx x 25 currents = 400 (half the repository's 50 currents) | IPAC'24 Fig. 2A geometry |

The scans are predicted from 10^4-turn tracking and compared with the
10^6-turn tracking point by point, as the Hénon tune scan was; they are not
used for training. If the budget forces a cut, drop the octupole scan first,
then the second tune scan.

## Initial conditions per configuration

| Item | Choice | Why |
| --- | --- | --- |
| Coordinates | normalised amplitudes (x_n, y_n) in sigma at zeta = 0, delta = 2.7e-4, px_n = py_n = 0, polar grid | the framework's convention |
| Angles | 11 angles in (0, 90 deg), 7.5 deg apart from 7.5 to 82.5 | the scans use 5; our figure of merit is the angular mean (the minimum over angles is unstable and is not used), whose noise falls with the number of angles; the Hénon study used 22; 11 is the compromise |
| Coarse scan | 32 radii in [2, 10] sigma, 10^3 turns, 352 orbits | finds the edge r_e(alpha); no label value |
| Band | 40 radii in [0.5 r_e, 1.1 r_e] (floor at 2 sigma, cap at 12 sigma), 440 orbits | survival profile along each radial line, as in the Hénon design |
| Feature horizon | 10^4 turns, plain tracking + in-line frequency analysis; FLI with one ghost optional (cost x 1.9) | the Hénon result: FMA alone suffices for the DA; keep FLI on a 20 % subsample to re-check on a real lattice |
| Label horizon | 10^6 turns, loss turn of every orbit, survival at 12 log-spaced horizons from 10^4 | the HL-LHC ceiling named by the owner |
| Replicas | 1 % of band orbits x 4 copies displaced by 1e-12 relative, 10^6 turns | noise floor for the angular DA, as before |
| Long / gold | none | not affordable; the extrapolation beyond 10^6 is not a goal here |

## Sizes

| Set | Configurations | Orbits to 10^6 turns |
| --- | --- | --- |
| Training 70 % / validation 10 % / calibration 10 % / test 10 % | 400 (280 / 40 / 40 / 40) | 176,000 |
| OOD families | 96 | 42,000 |
| Grid scans | 862 | 379,000 |
| **Total** | **1,358** | **597,000 (6.0 x 10^11 particle-turns before losses)** |

A minimal variant (if the estimate in `hllhc_compute_estimate.md` says the
full one does not fit the budget): 200 training configurations, two OOD
families of 16, one tune scan of 231 points: 463 configurations,
2.0 x 10^11 particle-turns. The scan alone is what the physics group already
pays for one IPAC figure, so the training set costs about one extra figure.

## Open points for the owner

1. Settled from AFS on 13 Oct (evening): the official `hl19` pp cycle is at
   6.8 TeV and its optics files are listed above (the colleagues'
   `levelling_A19cmC19cmA10mL150cm_11.madx` is levelling step 11 of 14).
   Still to confirm: the sign of the crab knob (official cycle +190, the
   colleagues' config -190) and whether to use `cycle_round_v0` or the newer
   `cycle_round_v3` strengths (only injection/150 cm files there).
2. Whether to keep intensity levelling in IP1/5 (then N_b is derived, not a
   knob) or to set N_b directly as proposed.
3. The WISE error tables: the paths in the configs
   (`/afs/cern.ch/work/t/toppmugg/private/...`) are not readable by us
   (permission denied on 13 Oct); ask the colleague for a copy or run
   without multipolar errors (the pipeline supports both).
4. Whether 11 angles are enough for the angular-mean DA, or whether the
   scans should keep the group's 5 angles for comparability with their maps
   (the pipeline records the group's smallest-lost-amplitude read-out too,
   for comparison only).
