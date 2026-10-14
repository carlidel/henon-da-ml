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
| Multipolar errors | none | owner, 14 Oct 2026: beam-beam dominates the DA; the WISE tables are not readable anyway |
| Filling scheme and bunch | worst bunch of the 2760-bunch 25 ns scheme (`get_worst_bunch`) | IPAC'24 choice; other schemes are OOD families |

## Varied (training distribution, Sobol sampling in the box)

| Knob | Range or set | Why this range |
| --- | --- | --- |
| Fractional Qx | [0.300, 0.335] | scans cover 0.305–0.329; margin so the scan is interpolation |
| Fractional Qy | [0.300, 0.335] with Qy >= Qx + 0.004 | upper triangle only (tune split >= 5e-3 against coupling-driven instabilities, as in the scans); lower triangle is an OOD family |
| Octupole current I_MO | [-600, +600] A (knob `i_mo.b1/b2` of the model) | the octupole scan of the repository; the official cycle uses -300 A at collapse, ramping to -60 A for levelling |
| Chromaticity Q'x = Q'y | [5, 20] | the official cycle: 20 at collapse, ramping to 5 for levelling; 15 in IPAC'24 |
| Bunch intensity N_b | fixed at 2.2 x 10^11 p/b, IP1/5 intensity levelling off | owner, 14 Oct 2026 ("fixed for now"); 2.2e11 is the DA_study_HL19 value. Above the real intensity at the end of levelling, so the beam-beam there is pessimistic; to revisit |
| Normalised emittance (x = y) | [2.0, 3.0] mum | 2.3–2.7 mum in IPAC'24 |
| Optics step (beta* IP1/5) | 4 files of `hl19/strengths/cycle_round_v0` taken from the official pp cycle: `collapse/collapse_A100cmC100cmA10mL150cm_0.madx` (1.0 m, collapse), `lumiramp/lumiramp_A62cmC62cmA10mL150cm_6.madx` (0.62 m, end of the luminosity ramp = start of levelling), `levelling/levelling_A29cmC29cmA10mL150cm_7.madx` (0.29 m, mid levelling), `levelling/levelling_A15cmC15cmA10mL150cm_14.madx` (0.15 m, end of levelling); round optics only | categorical, chosen equally; `levelling_A41cmC41cmA10mL150cm_5.madx` (0.41 m) and the flat optics are OOD families |
| Crab-cavity angle | [-190, 0] murad, value of the `hl19` knobs `on_crab1/5` | DA_study_HL19 conventions are authoritative (owner, 14 Oct 2026): -190. Checked on the v1.9 xsuite lattice: dx_zeta(IP1) = on_crab1 and the +250 murad crossing is compensated only for negative values (the acc-models cycle readme lists +190, which would add to the tilt here). Continuous from 0 (collapse) to -190 (luminosity ramp and levelling) |
| Beam-beam | on for 90 % of the configurations, lenses off (`beambeam_scale = 0`) for 10 % | anchors the pure-lattice DA and gives the "new element" axis of the Hénon study |

Eight knobs (7 continuous, 1 categorical), of which the intensity is fixed for now. The knob values are *not* inputs of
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
| Angles | 11 angles, 7.5 to 82.5 deg in steps of 7.5, built as DA_study_HL19 builds its 5 (`linspace(0, 90, n + 2)[1:-1]`) | owner, 14 Oct 2026: the colleagues' 5 angles (15, 30, 45, 60, 75 deg) are a subset (indices 1, 3, 5, 7, 9), so their read-outs are reproduced by dropping the other 6; the figure of merit is the angular mean (the minimum over angles is unstable and is not used) |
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

## Decisions of the owner (14 Oct 2026)

1. Physics conventions and signs: in case of doubt the DA_study_HL19
   repository is authoritative (IPAC'24 is old): crab knob -190, see the table.
2. `cycle_round_v0` strengths (the four files above), 6.8 TeV.
3. Intensity fixed (2.2e11), no IP1/5 levelling.
4. No multipolar error tables: beam-beam dominates.
5. 11 angles containing the colleagues' 5.
6. Quotas approved (`initial_campaign_estimate.md`): pilot, then the minimal
   variant. Still open: who submits (CERN user, accounting group, EOS/AFS):
   a site profile `hl-lhc-ml/configs/sites/<name>.yaml`, outside the presets.
