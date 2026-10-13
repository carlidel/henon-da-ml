# Hénon study: state of the research and what to improve (for AI agents)

Schematic assessment written on 13 October 2026 for an agent that will
continue the work. Facts come from the final report
`report/iterations/reduced-2026-10-11` (tables `results/*.tex`,
`figures/figures.json`), `docs/PLAN.md`, `docs/assumptions.md` and the memory
notes. Numbers are quoted with their source table; opinions are marked as such.

## 1. What exists

| Component | Where | State |
| --- | --- | --- |
| Data: 1,808 pairs of the modulated 4D Hénon map (families A single map, B chains; 4 OOD families), features at 1e4 turns, labels at 1e6, 264 long labels to 1e8, 10 gold to 1e9, replicas | `results/reduced/reduced.h5` (613 MB) + tune scan `results/tunescan/tunescan.h5` | complete, archived, read by the pipeline (`henonda.archive`) |
| Pipeline `henonda` (Snakemake, 16 stages, CPU/GPU, resumable, schema-validated) | `src/henonda`, `workflow/` | complete; tests pass (143 CPU) |
| Models: FLI threshold, LightGBM, two knob regressors, survival network (orbit encoder + FiLM map encoder + radial transformer + 12 hazard heads, ensemble of 5), calibration, conformal intervals, NumPyro time head | `src/henonda/models`, `aggregate.py`, `timehead.py` | complete |
| Evaluation E1–E7 and go/no-go | `evaluate.py`, report sections 10.x | complete for the `reduced` preset |
| Report (LaTeX template + iteration) | `report/` | complete; `\fillblock` placeholders remain in the discussion and background; citation slots empty |

## 2. Headline results (test split unless stated; `results/E*.tex`)

| Metric | Survival net | LightGBM | FLI threshold | Knob regressor |
| --- | --- | --- | --- | --- |
| E1 integrated Brier score (lower is better) | 0.050 | 0.068 | 0.217 | – |
| E2 time-dependent concordance | 0.935 | 0.899 | 0.816 | – |
| E3 angular DA MAE at 1e6 turns (grid step 0.0037) | 0.0145 (3.9 steps) | 0.022 | 0.045 | 0.072 |
| E4 90 % conformal coverage, angle / pair | 0.89 / 0.88 | – | – | – |
| E5 Spearman of worst-seed DA | 0.987 | 0.982 | 0.974 | 0.76 |
| E6 bad configurations accepted (of 10) | 4 | 2 | 1 | 6 |
| E7 median relative error of DA at 1e9 (10 gold pairs), Model 4 | 6.0 % (comparator 3.6 %) | – | – | – |

Other established facts:

- Equal-cost comparison: the pair DA predicted from 1e4 turns has 4–5 times
  smaller error than the DA tracked for 1e4 turns, on test pairs (0.009 vs
  0.043) and on a 2,500-point tune scan (0.011 vs 0.048) (`tab:ablation`,
  `tab:tune-scan`).
- Indicator ablation (12 subsets retrained): every subset containing FMA,
  FLI or REM gives the same DA error within the between-training scatter
  (0.0003–0.0009); only "statistics only" is worse. Chosen: FMA + statistics,
  cost 1.0 (no ghosts, no backtracking). Caveat: chosen by hand; the
  pre-registered 5 % rule gave FLI.
- Two general read-out findings: (1) the product of per-orbit survival
  probabilities biases the DA low (nested orbits are not independent); the
  running minimum fixes it; (2) inputs outside the training range (octupole
  RDTs at zero) cause a systematic offset; clipping to the training range
  fixes it. (2) was found on the scan used to check it.
- OOD: order of models preserved on all four families; strong modulation
  (eps outside training) degrades everything (concordance 0.878, coverage
  0.62–0.67); the new element (beam-beam surrogate) degrades the knob
  regressors most, the network less (0.025 vs 0.0145).
- Time head: posteriors far too narrow (coverage ~0.1), 3 % of fits with
  runaway parameters, divergent transitions; median error 4–6 % at 1e7–1e9
  against 3–4.5 % for the same models fitted to tracked data. Owner's stance
  (memory): 1e6 prediction is the win; extrapolation is a stretch.
- Go/no-go: G1 pass, G2 fail (3.9 > 2 grid steps), G3 pass, G4 fail (ratio
  1.7 > 1.5). The thresholds were provisional.

## 3. Weaknesses, ranked by how much they matter for the HL-LHC transfer

1. **No evidence of transfer to a realistic lattice.** Everything is a 4D
   map with cheap turns. Six dimensions, synchrotron motion, beam-beam,
   crab cavities are untested for the 1e4 → 1e6 signal. This is what
   `hl-lhc-ml` addresses; the first 50 configurations of its training set
   should be looked at as a pilot before the rest is submitted.
2. **The HL-LHC group quotes the minimum DA over angles; we must not adopt
   it.** Owner's instruction (14 Oct 2026): the minimum is an unstable
   observable of a chaotic phase space; always use the angular mean or other
   constructs that average over the angular sampling (E3 is the per-angle
   error, the pair DA is the mean over 22 angles). When comparing with the
   group's maps, convert their read-out to a mean or state the difference;
   do not optimise for the minimum.
3. **Resolution.** 3.9 grid steps of error with 55 radii in the band; the
   HL-LHC maps resolve 0.5 sigma around 6 sigma, which is 2–7 % relative.
   The Hénon relative error was 1–6 % on the scan. Borderline; the hybrid
   scheme (predict the grid, track only the points near the target) is the
   realistic use, and the interval coverage decides whether it works.
4. **False accepts** rose to 4/10 configurations (8/32 pairs) with the
   unbiased read-out. The conformal-margin rule tested on 14 Oct
   (`edge_head.md`) brings them to 1/32 and should be the decision rule.
5. **Hand choices after seeing the test**: feature subset (FMA over FLI),
   clipping found on the scan, edge formulation not adopted although best
   on validation. Re-validate on fresh configurations (the HL-LHC campaign
   is one; a cheap Hénon re-run with machines without octupole is another).
6. **Time head.** Intervals meaningless; priors/parametrisation untested;
   10 gold pairs. Low priority for HL-LHC (no labels beyond 1e6 there), but
   the Hénon data allow a proper study of what DA(N) models fit.
7. **Random-seed sensitivity** of the network never measured (only the
   ensemble scatter); validation loss plateaus early (checkpoint choice
   untested).

## 4. Improvements worth trying, cheapest first

| Idea | Why | Cost | Where |
| --- | --- | --- | --- |
| Report the angular-mean DA with its per-angle error distribution (and alternatives that average over angles, e.g. a trimmed mean or the DA of the angle-averaged survival); never the minimum over angles | figure of merit that is stable in a chaotic phase space (owner) | hours; `aggregate.py`, `evaluate.py`, figures | Hénon data |
| Explicit acceptance margin: accept if lower conformal bound > threshold | **done 14 Oct** (`edge_head.md`): false accepts 8 -> 1 of 32 test pairs, 18 -> 5 of 443 scan points, 7-10 % of good test pairs rejected; adopt it | – | Hénon data |
| Edge-position formulation as the DA head | **done 14 Oct** (`edge_head.md`, `workflow/edge_head_study.py`): hybrid two-head network best in distribution (test 0.0085 vs 0.0091, IBS 0.0483 vs 0.0505, own calibrated 5-95 % intervals) but less robust on the scan (0.0119 vs 0.0107, coverage 0.74 vs 0.86); keep survival read-out as default, edge head as auxiliary task and second read-out | – | Hénon, then HL-LHC |
| Flag for vanishing driving terms instead of clipping; add octupole-free machines to training | removes the ad-hoc clipping | hours + a short generation | Hénon |
| Seed sensitivity: 5 trainings with different seeds, checkpoint by validation loss | scatter of the headline numbers | GPU hours | Hénon |
| Hybrid scheme simulation on the tune scan: predict all, track only points whose interval straddles the threshold; count tracked points and remaining errors | the practical use case, quantifies the saving | hours; data exist | Hénon tune scan |
| Learning curve: train on 20 / 40 / 80 / 140 / 200 / 280 configurations | **done 14 Oct** (`learning_curve.md`, `workflow/learning_curve.py`): no plateau at 280 (slopes −0.26 test, −0.49 scan), unstable below 80, orbit-level metrics saturate at 200 | 35 GPU minutes | Hénon data |
| Transfer test inside Hénon: train on family A, test on B (and vice versa); train on eps <= 16, test on 16–64 | proxy for "new optics" transfer | GPU hours | Hénon data |
| Indicator horizons: features at 3e3 instead of 1e4 turns (cheaper), or 3e4 (more signal) | cost–accuracy curve of the feature horizon; the HL-LHC cost is linear in it | needs a short generation (3e3 is in the sample turns already: free for FLI/FMA at 3e3) | Hénon |
| Time head: fit Model 2/4 to the tracked DA(N) of the 264 long pairs with the misfit modelled (Student-t noise, or a GP residual) | makes the intervals honest; separates model misfit from parameter uncertainty | days | Hénon long labels |
| Chaos indicators as inputs of a *classifier of the DA model* (which of Model 2/4/none fits a configuration) | uses the indicators for what they are good at: orbit-level diagnostics | days | Hénon |

## 5. What to do for the HL-LHC (links to `hl-lhc-ml`)

- Pilot first: 50 configurations, then the learning curve above decides the
  training-set size (200 or 400).
- Keep FLI on 20 % of configurations only to re-check the ablation on a real
  lattice; REM is impossible (beam-beam not backtrackable).
- Evaluate on the angular-mean DA (as in the Hénon study); the colleagues'
  read-out (smallest lost amplitude over all angles), which
  `hllhcml.track.tracked_da_curve` also records, is kept only to compare
  with their maps, not as a target.
- The knob regressor baseline needs an HL-LHC knob mapping (`hllhcml.ml`
  does a crude one); the real baseline for the group is "DA after 1e4
  turns", which the pipeline records (coarse + feature pass).

## 6. Pointers

- Memory notes: `success-bar-is-1e6-prediction`, `final-analysis-choices`,
  `error-plots-magnitude-not-sign`, `hdf5-archive-after-generation`.
- Analysis variants kept on the laptop: `~/.cache/henonda/{ablation,ablation-v2,readout*,train-final-v1-analysis}`.
- Stage costs on the Hénon map (`results/compute.tex`): labels 2 min 25 s
  per pair on one core, orbits 21 s, long 2 h 42 min, gold 16 h; the whole
  reduced generation 40 core-days.
