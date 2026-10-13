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
| Energy | 7 TeV (config files say 6.8 TeV: ask the owner which one the physics group wants) | IPAC'24 and HL-LHC baseline |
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
| Octupole current I_MO | [-600, +600] A | the octupole scan of the repository; negative polarity is the baseline, positive is scanned too |
| Chromaticity Q'x = Q'y | [5, 20] | 5 in the repository configs, 15 in IPAC'24, margin |
| Bunch intensity N_b | [1.0, 2.3] x 10^11 p/b, set directly (IP1/5 intensity levelling off) | levelling end to collapse start (IPAC'24 Table 2); setting it directly keeps the knob independent of the optics |
| Normalised emittance (x = y) | [2.0, 3.0] mum | 2.3–2.7 mum in IPAC'24 |
| Optics step (beta* IP1/5) | 4 files of `hl19/strengths/cycle_round_v0`: collapse start (~1.1 m), collapse end, mid levelling (~0.3 m), levelling end (~0.15 m); round optics only | categorical, chosen equally; the flat optics and a fifth step are OOD families |
| Crab-cavity angle | [-190, 0] murad | 0 at collapse, -96.6 at levelling start, -190 at the end (IPAC'24); continuous so the model is not tied to the three values |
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
| Angles | 11 angles in (0, 90 deg), 7.5 deg apart from 7.5 to 82.5 | the scans use 5; the min over angles needs more than 5 and the Hénon study used 22; 11 is the compromise |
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

1. 7 TeV or 6.8 TeV; which optics files of `cycle_round_v0` are the agreed
   collapse/levelling steps for v1.9 (the config comments name
   `levelling_A19cmC19cmA10mL150cm_11.madx`).
2. Whether to keep intensity levelling in IP1/5 (then N_b is derived, not a
   knob) or to set N_b directly as proposed.
3. Whether the WISE error tables are available to us (they sit in a
   colleague's private AFS area in the configs).
4. Whether 11 angles are enough for the minimum-over-angles DA the group
   quotes, or whether the scans should keep the group's 5 angles for
   comparability (the pipeline can report both).
