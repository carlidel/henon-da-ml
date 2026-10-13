# Learning curve of the survival network on the Hénon data

Study requested by the owner on 14 October 2026: how does the error of the
final-report model fall with the number of training configurations? No data
were generated; the model and the data are those of the `reduced` preset and
its final analysis (study loss, FMA + orbit-statistics features, inputs
clipped to the training range, running-minimum read-out, 5-member
ensembles). Script: `workflow/learning_curve.py`; raw outputs
`~/.cache/henonda/learning-curve/` (outside CERNBox); table
`learning_curve_table.md`; figure `figures/learning-curve.pdf`.

## Protocol

- The 280 training configurations (4 error seeds each, 1,120 pairs, 24,640
  radial lines) are subsampled by configuration (all seeds of a chosen
  configuration are kept) to 20, 40, 80, 140, 200 and all 280.
- Random draws of the subset: 3 for 20 and 40, 2 for 80 and 140, 1 for 200
  and 280. Validation, calibration, test and OOD splits are the full ones of
  the study; the 2,500-point tune scan is evaluated too.
- Every size is trained exactly as in the study (40 epochs, same seeds,
  5 members), so the member scatter is also measured.
- Metrics: pair DA (mean of the angular DA over the 22 angles at 10^6 turns)
  error on validation, test, OOD and scan; angular (per-line) DA error on
  test; integrated Brier score and concordance of the per-orbit survival on
  test (temperature-scaled on the calibration split).

## Result

| configurations | pairs | draws | pair-DA MAE test | pair-DA MAE OOD | pair-DA MAE scan | angular-DA MAE test | test IBS | test concordance | scan points accepted although below the threshold (of 443) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 80 | 3 | 0.0195 ± 0.0028 | 0.0192 ± 0.0050 | 0.043 ± 0.039 | 0.0249 ± 0.0023 | 0.0735 ± 0.0067 | 0.883 ± 0.013 | 29 ± 25 |
| 40 | 160 | 3 | 0.0121 ± 0.0009 | 0.0183 ± 0.0031 | 0.0210 ± 0.0027 | 0.0181 ± 0.0005 | 0.0609 ± 0.0002 | 0.909 ± 0.001 | 28 ± 11 |
| 80 | 320 | 2 | 0.0112 ± 0.0007 | 0.0154 ± 0.0004 | 0.0151 ± 0.0003 | 0.0168 ± 0.0005 | 0.0544 ± 0.0016 | 0.924 ± 0.003 | 30 ± 11 |
| 140 | 560 | 2 | 0.0099 ± 0.0007 | 0.0140 ± 0.0015 | 0.0129 ± 0.0021 | 0.0156 ± 0.0007 | 0.0513 ± 0.0008 | 0.931 ± 0.004 | 26 ± 6 |
| 200 | 800 | 1 | 0.0094 | 0.0130 | 0.0122 | 0.0152 | 0.0491 | 0.934 | 21 |
| 280 | 1,120 | 1 | 0.0091 | 0.0124 | 0.0105 | 0.0145 | 0.0502 | 0.935 | 18 |

(± is the standard deviation over the random draws of the subset; the
scatter between the five members of one ensemble is 0.0004 to 0.0008 on the
test error, 0.0020 at 20 configurations.) The full table with validation,
bias, Spearman and per-family values is in `learning_curve_table.md` and in
the per-draw `metrics.json` files.

Fitted log-log slopes of the error against the number of configurations:
**−0.26** on the test split, **−0.49** on the tune scan; between 140 and
280 configurations the test error falls by 8 %, the scan error by 19 %.

## What the curve says (Hénon map only)

1. **The error is still falling at 280 configurations.** There is no
   plateau: doubling the training set gains about 17 % in distribution
   (slope −0.26) and about 30 % on the scan (slope −0.49). The scan, a
   regular grid without octupole that the training never covers densely,
   profits most from more configurations; so do the OOD families. The
   in-distribution test error is the one closest to saturating.
2. **Below about 80 configurations the model degrades fast and becomes
   luck-dependent.** At 40 the test error is 1.3 times that at 280; at 20
   it is 2.1 times, the OOD error is irregular across draws (strong
   modulation 0.028 to 0.039) and one draw out of three gave a scan error
   four times larger than the others (0.077 to 0.10 against 0.014 to 0.019):
   with 20 configurations, which ones are chosen matters more than anything
   else.
3. **The orbit-level quality saturates earlier than the DA.** The
   integrated Brier score reaches 0.049 to 0.050 at 200 configurations and
   does not improve at 280; the concordance is flat from 200 on. Learning
   which orbits are lost needs fewer configurations than placing the edge
   to within a grid step: the DA error is the quantity that keeps gaining.
4. **The false-accept count hardly moves** (8 to 9 of 10 test configurations
   below the threshold accepted at every size; 18 to 30 of 443 on the scan,
   with a weak downward trend). The acceptance problem is one of bias and
   margin, not of training-set size (see `edge_head.md`).
5. **Cost of the training set against the gain.** In the Hénon study the
   labels of 140 instead of 280 configurations would have saved half the
   generation for a 8 % (test) to 19 % (scan) larger DA error; 80 instead of
   280 saves 71 % of it for 23 % and 44 %.

## What it does and does not say for the HL-LHC

The HL-LHC campaign samples 8 knobs (tunes, octupoles, chromaticity,
intensity, emittance, crab angle, optics step, beam-beam on/off) against the
Hénon map's 4 to 5, with a 6D lattice, synchrotron motion and beam-beam, no
error seeds, and 440 orbits per configuration instead of 1,320. None of the
numbers above transfers; the shape of the curve is the only guidance, and it
is read as follows.

- Returns diminish slowly: there is no cheap plateau to aim for, and a
  training set of a few hundred configurations is the right order of
  magnitude when the cost per configuration (40 batch core-hours on v1.9)
  allows it. The proposal's 400 configurations (280 for training) is
  consistent with this; 200 (140 for training) is the smallest size at which
  the Hénon curve has settled, with a 10 to 20 % penalty on the DA error.
  Below 100 the Hénon curve says the result is dominated by which
  configurations were drawn.
- The scans and the OOD families are where more training data pay most;
  if the budget is cut, cut the scans before the training set, and keep the
  pilot of 50 configurations as a pilot, not as a model.
- Since the orbit-level metrics saturate first, a pilot can check the
  10^4 -> 10^6 signal (E1, E2) long before the DA accuracy is final.
- A learning curve should be re-measured on the HL-LHC data themselves once
  about 200 configurations exist (the script needs only the collected tree):
  the slope there, not the Hénon one, decides whether to go beyond 400.
