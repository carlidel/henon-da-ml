# Smoke run summary

Preset `smoke` on `ContextCpu`, cloud container (4 vCPU, no GPU), 7 October 2026,
run with `henonda run --config configs/smoke.yaml --cores 4`. Data, checkpoints
and model weights were discarded; this file is the committed summary. **The
numbers carry no physics or ML meaning**: 16 pairs, 4 angles, 10 orbits per
angle, labels to 10^4 turns, 2 training epochs. They only prove that every
file is produced, validated and consumed.

## Acceptance

| Check | Result |
| --- | --- |
| `snakemake --configfile configs/smoke.yaml --cores 4` (through `henonda run`) on `ContextCpu` | 93 of 93 jobs, no errors, 2 min 18 s with a warm kernel cache (a cold cache adds ~40 s of compilation per element-class set, ~5 min in total) |
| Every output passes its schema check | `henonda check results/smoke`: 95 files valid |
| Report renders every experiment section and the go/no-go table | E1-E7 and go/no-go present (below); E7 has both DA models |
| Second invocation | `Nothing to be done` |
| Deleting `labels/A0001_s0.npz` | reruns `labels` and `replicas` of A0001_s0 only (no other pair's per-pair job), then the global jobs that consume every label: dataset, 5 models, aggregate, 5 time-head configurations, E1-E7, report (25 jobs, 1 min 30 s); the next invocation is a no-op |
| `pytest -m "not gpu"` | 143 passed (3 GPU tests deselected; their bodies were executed once with `ContextCpu` standing in for `ContextCupy`) |
| Interruption and resume | a copy of the smoke preset with a 3e7-turn gold stage was stopped with SIGTERM at 27.6 % of the gold job: Snakemake and the job stopped within 5 s (the job logged `INTERRUPTED` and wrote its record), the checkpoint was kept, no lock remained; rerunning the same `henonda run` resumed at turn 9e6 ("resuming from checkpoint ... 48s already spent") and completed |

## CPU throughput and estimate (not representative)

`snakemake results/smoke/estimate.json` ran the Stage 0 benchmark at smoke
size (100 and 1,000 particles, 1-2 serial processes, 200 turns) and priced the
full and reduced presets with it. Small serial workers are dominated by
per-call overhead (plain tracking 9.3e6 orbit-turns/s here versus 1.9e8 on 4
OpenMP threads in the chaos-indicators tab), so only the target PC's
`bench.json` can decide between `full` and `reduced`.

```text
Preset full:
  stage                                      mode    orbit-turns     hours
  coarse                                     plain      1.59e+09      0.05
  features                                   all        2.39e+10      3.25
  orbit_stats                                plain      2.39e+10      0.71
  labels                                     plain      1.43e+12     42.67
  replicas                                   plain      1.88e+11      5.60
  long                                       plain      4.77e+13   1420.54
  gold                                       plain      1.43e+13    424.80
  train + time head + evaluate (allowance)   -                 0      6.00
  total 1903.6 h = 79.32 days (max_days 3.0) -> does not fit
Preset reduced:
  stage                                      mode    orbit-turns     hours
  coarse                                     plain      1.59e+09      0.05
  features                                   all        2.39e+10      3.25
  orbit_stats                                plain      2.39e+10      0.71
  labels                                     plain      1.43e+12     42.67
  replicas                                   plain      1.88e+11      5.60
  long                                       plain      2.07e+13    616.82
  gold                                       plain      7.13e+12    212.40
  train + time head + evaluate (allowance)   -                 0      6.00
  total 887.5 h = 36.98 days (max_days 3.0) -> does not fit
Recommendation: neither fits max_days: reduce long/gold fractions further or extend the budget  (gpu_slots = 2)
```

## Report (smoke)
## Go / no-go

| criterion | value | threshold | status |
| --- | --- | --- | --- |
| G1 survival network beats LightGBM (test IBS) | 0.558 vs 0.0402 | lower by > 0.0 | FAIL |
| G2 angular DA MAE at the label horizon near the noise floor (test) | 7.08 x floor | <= 2.0 x max(replica floor, grid step) | FAIL |
| G3 conformal coverage, angle and pair (test) | angle 1, pair 1 | 0.9 +- 0.05 (n/a if the calibration set is too small: infinite intervals) | n/a |
| G4 time-head error at the last target vs tracked-DA comparator (test) | model4: 0.967 vs comparator 0.0617 at 300000 | <= 1.5 x comparator | FAIL |

Criteria are provisional (docs/assumptions.md, task 15).

## E1. Integrated Brier score, feature to label horizon (orbit)

| group | model | n_orbits | ibs |
| --- | --- | --- | --- |
| test | fli_threshold | 43 | 0.13 |
| test | lightgbm | 43 | 0.0402 |
| test | survnet_raw | 43 | 0.673 |
| test | survnet | 43 | 0.558 |
| ood:tune_box | fli_threshold | 19 | 0.226 |
| ood:tune_box | lightgbm | 19 | 0.22 |
| ood:tune_box | survnet_raw | 19 | 0.606 |
| ood:tune_box | survnet | 19 | 0.59 |
| ood:strong_mod | fli_threshold | 6 | 0.9 |
| ood:strong_mod | lightgbm | 6 | 0.879 |
| ood:strong_mod | survnet_raw | 6 | 0.0783 |
| ood:strong_mod | survnet | 6 | 0.0999 |
| ood:fresh_seeds | fli_threshold | 54 | 0.0352 |
| ood:fresh_seeds | lightgbm | 54 | 0.0382 |
| ood:fresh_seeds | survnet_raw | 54 | 0.673 |
| ood:fresh_seeds | survnet | 54 | 0.567 |
| ood:new_element | fli_threshold | 46 | 0.204 |
| ood:new_element | lightgbm | 46 | 0.0679 |
| ood:new_element | survnet_raw | 46 | 0.592 |
| ood:new_element | survnet | 46 | 0.505 |

## E2. Time-dependent concordance (orbit)

| group | model | n_orbits | c_td |
| --- | --- | --- | --- |
| test | fli_threshold | 43 | 0.859 |
| test | lightgbm | 43 | 0.97 |
| test | survnet_raw | 43 | 0.278 |
| test | survnet | 43 | 0.361 |
| ood:tune_box | fli_threshold | 19 | 0.5 |
| ood:tune_box | lightgbm | 19 | 0.538 |
| ood:tune_box | survnet_raw | 19 | 0.429 |
| ood:tune_box | survnet | 19 | 0.429 |
| ood:strong_mod | fli_threshold | 6 | 0.5 |
| ood:strong_mod | lightgbm | 6 | 0.417 |
| ood:strong_mod | survnet_raw | 6 | 0.417 |
| ood:strong_mod | survnet | 6 | 0.417 |
| ood:fresh_seeds | fli_threshold | 54 | 0.612 |
| ood:fresh_seeds | lightgbm | 54 | 0.869 |
| ood:fresh_seeds | survnet_raw | 54 | 0.518 |
| ood:fresh_seeds | survnet | 54 | 0.43 |
| ood:new_element | fli_threshold | 46 | 0.855 |
| ood:new_element | lightgbm | 46 | 0.916 |
| ood:new_element | survnet_raw | 46 | 0.553 |
| ood:new_element | survnet | 46 | 0.569 |

## E3. Angular DA at the label horizon: MAE against the replica noise floor

| group | model | n_lines | mae | replica_floor | grid_step | mae_over_floor |
| --- | --- | --- | --- | --- | --- | --- |
| test | fli_threshold | 8 | 0.0288 | 0.00246 | 0.0342 | 0.841 |
| test | lightgbm | 8 | 0.018 | 0.00246 | 0.0342 | 0.525 |
| test | knob | 8 | 0.218 | 0.00246 | 0.0342 | 6.37 |
| test | knob_seed | 8 | 0.184 | 0.00246 | 0.0342 | 5.38 |
| test | survnet | 8 | 0.242 | 0.00246 | 0.0342 | 7.08 |
| ood:tune_box | fli_threshold | 8 | 0.0687 | 0 | 0.0342 | 2.01 |
| ood:tune_box | lightgbm | 8 | 0.066 | 0 | 0.0342 | 1.93 |
| ood:tune_box | knob | 8 | 0.429 | 0 | 0.0342 | 12.5 |
| ood:tune_box | knob_seed | 8 | 0.419 | 0 | 0.0342 | 12.2 |
| ood:tune_box | survnet | 8 | 0.0465 | 0 | 0.0342 | 1.36 |
| ood:strong_mod | fli_threshold | 8 | 0.00938 | 0 | 0.0342 | 0.274 |
| ood:strong_mod | lightgbm | 8 | 0.00925 | 0 | 0.0342 | 0.27 |
| ood:strong_mod | knob | 8 | 0.476 | 0 | 0.0342 | 13.9 |
| ood:strong_mod | knob_seed | 8 | 0.467 | 0 | 0.0342 | 13.7 |
| ood:strong_mod | survnet | 8 | 5.04e-07 | 0 | 0.0342 | 1.47e-05 |
| ood:fresh_seeds | fli_threshold | 8 | 0.0258 | 0 | 0.0342 | 0.753 |
| ood:fresh_seeds | lightgbm | 8 | 0.0281 | 0 | 0.0342 | 0.82 |
| ood:fresh_seeds | knob | 8 | 0.0333 | 0 | 0.0342 | 0.973 |
| ood:fresh_seeds | knob_seed | 8 | 0.0384 | 0 | 0.0342 | 1.12 |
| ood:fresh_seeds | survnet | 8 | 0.43 | 0 | 0.0342 | 12.6 |
| ood:new_element | fli_threshold | 8 | 0.0437 | 0.00338 | 0.0342 | 1.28 |
| ood:new_element | lightgbm | 8 | 0.0267 | 0.00338 | 0.0342 | 0.779 |
| ood:new_element | knob | 8 | 0.103 | 0.00338 | 0.0342 | 3.02 |
| ood:new_element | knob_seed | 8 | 0.101 | 0.00338 | 0.0342 | 2.95 |
| ood:new_element | survnet | 8 | 0.403 | 0.00338 | 0.0342 | 11.8 |

## E4. Coverage of the 90 % conformal intervals (angle and pair)

| group | level | n | coverage | mean_width |
| --- | --- | --- | --- | --- |
| test | angle | 8 | 1 | inf |
| ood:tune_box | angle | 8 | 1 | inf |
| ood:strong_mod | angle | 8 | 1 | inf |
| ood:fresh_seeds | angle | 8 | 1 | inf |
| ood:new_element | angle | 8 | 1 | inf |
| test | pair | 2 | 1 | inf |
| ood:tune_box | pair | 2 | 1 | inf |
| ood:strong_mod | pair | 2 | 1 | inf |
| ood:fresh_seeds | pair | 2 | 1 | inf |
| ood:new_element | pair | 2 | 1 | inf |

## E5. Spearman correlation of worst-seed DA (configuration)

| group | model | n_configs | spearman |
| --- | --- | --- | --- |
| test | fli_threshold | 1 | n/a |
| test | lightgbm | 1 | n/a |
| test | knob | 1 | n/a |
| test | knob_seed | 1 | n/a |
| test | survnet | 1 | n/a |
| ood:tune_box | fli_threshold | 1 | n/a |
| ood:tune_box | lightgbm | 1 | n/a |
| ood:tune_box | knob | 1 | n/a |
| ood:tune_box | knob_seed | 1 | n/a |
| ood:tune_box | survnet | 1 | n/a |
| ood:strong_mod | fli_threshold | 1 | n/a |
| ood:strong_mod | lightgbm | 1 | n/a |
| ood:strong_mod | knob | 1 | n/a |
| ood:strong_mod | knob_seed | 1 | n/a |
| ood:strong_mod | survnet | 1 | n/a |
| ood:fresh_seeds | fli_threshold | 1 | n/a |
| ood:fresh_seeds | lightgbm | 1 | n/a |
| ood:fresh_seeds | knob | 1 | n/a |
| ood:fresh_seeds | knob_seed | 1 | n/a |
| ood:fresh_seeds | survnet | 1 | n/a |
| ood:new_element | fli_threshold | 1 | n/a |
| ood:new_element | lightgbm | 1 | n/a |
| ood:new_element | knob | 1 | n/a |
| ood:new_element | knob_seed | 1 | n/a |
| ood:new_element | survnet | 1 | n/a |

## E6. False-accept rate at the DA threshold (configuration)

| group | model | threshold | n_bad | false_accepts | false_accept_rate |
| --- | --- | --- | --- | --- | --- |
| test | fli_threshold | 0.241 | 1 | 0 | 0 |
| test | lightgbm | 0.241 | 1 | 0 | 0 |
| test | knob | 0.241 | 1 | 1 | 1 |
| test | knob_seed | 0.241 | 1 | 1 | 1 |
| test | survnet | 0.241 | 1 | 0 | 0 |
| ood:tune_box | fli_threshold | 0.241 | 1 | 0 | 0 |
| ood:tune_box | lightgbm | 0.241 | 1 | 0 | 0 |
| ood:tune_box | knob | 0.241 | 1 | 1 | 1 |
| ood:tune_box | knob_seed | 0.241 | 1 | 1 | 1 |
| ood:tune_box | survnet | 0.241 | 1 | 0 | 0 |
| ood:strong_mod | fli_threshold | 0.241 | 1 | 0 | 0 |
| ood:strong_mod | lightgbm | 0.241 | 1 | 0 | 0 |
| ood:strong_mod | knob | 0.241 | 1 | 1 | 1 |
| ood:strong_mod | knob_seed | 0.241 | 1 | 1 | 1 |
| ood:strong_mod | survnet | 0.241 | 1 | 0 | 0 |
| ood:fresh_seeds | fli_threshold | 0.241 | 0 | 0 | n/a |
| ood:fresh_seeds | lightgbm | 0.241 | 0 | 0 | n/a |
| ood:fresh_seeds | knob | 0.241 | 0 | 0 | n/a |
| ood:fresh_seeds | knob_seed | 0.241 | 0 | 0 | n/a |
| ood:fresh_seeds | survnet | 0.241 | 0 | 0 | n/a |
| ood:new_element | fli_threshold | 0.241 | 0 | 0 | n/a |
| ood:new_element | lightgbm | 0.241 | 0 | 0 | n/a |
| ood:new_element | knob | 0.241 | 0 | 0 | n/a |
| ood:new_element | knob_seed | 0.241 | 0 | 0 | n/a |
| ood:new_element | survnet | 0.241 | 0 | 0 | n/a |

## E7. Time-head error at the target turns (pair)

| group | da_model | method | target_turn | n_pairs | median_rel_error | coverage_90 |
| --- | --- | --- | --- | --- | --- | --- |
| test | model2 | model | 100000 | 2 | 0.984 | 0 |
| test | model2 | model | 300000 | 1 | 0.991 | 0 |
| test | model2 | comparator | 100000 | 2 | 0.0148 | 1 |
| test | model2 | comparator | 300000 | 1 | 0.0489 | 0 |
| test | model4 | model | 100000 | 2 | 0.958 | 0 |
| test | model4 | model | 300000 | 1 | 0.967 | 0 |
| test | model4 | comparator | 100000 | 2 | 0.0153 | 0.5 |
| test | model4 | comparator | 300000 | 1 | 0.0617 | 0 |
| ood:tune_box | model2 | model | 100000 | 0 | n/a | n/a |
| ood:tune_box | model2 | model | 300000 | 0 | n/a | n/a |
| ood:tune_box | model2 | comparator | 100000 | 0 | n/a | n/a |
| ood:tune_box | model2 | comparator | 300000 | 0 | n/a | n/a |
| ood:tune_box | model4 | model | 100000 | 0 | n/a | n/a |
| ood:tune_box | model4 | model | 300000 | 0 | n/a | n/a |
| ood:tune_box | model4 | comparator | 100000 | 0 | n/a | n/a |
| ood:tune_box | model4 | comparator | 300000 | 0 | n/a | n/a |
| ood:strong_mod | model2 | model | 100000 | 0 | n/a | n/a |
| ood:strong_mod | model2 | model | 300000 | 0 | n/a | n/a |
| ood:strong_mod | model2 | comparator | 100000 | 0 | n/a | n/a |
| ood:strong_mod | model2 | comparator | 300000 | 0 | n/a | n/a |
| ood:strong_mod | model4 | model | 100000 | 0 | n/a | n/a |
| ood:strong_mod | model4 | model | 300000 | 0 | n/a | n/a |
| ood:strong_mod | model4 | comparator | 100000 | 0 | n/a | n/a |
| ood:strong_mod | model4 | comparator | 300000 | 0 | n/a | n/a |
| ood:fresh_seeds | model2 | model | 100000 | 0 | n/a | n/a |
| ood:fresh_seeds | model2 | model | 300000 | 0 | n/a | n/a |
| ood:fresh_seeds | model2 | comparator | 100000 | 0 | n/a | n/a |
| ood:fresh_seeds | model2 | comparator | 300000 | 0 | n/a | n/a |
| ood:fresh_seeds | model4 | model | 100000 | 0 | n/a | n/a |
| ood:fresh_seeds | model4 | model | 300000 | 0 | n/a | n/a |
| ood:fresh_seeds | model4 | comparator | 100000 | 0 | n/a | n/a |
| ood:fresh_seeds | model4 | comparator | 300000 | 0 | n/a | n/a |
| ood:new_element | model2 | model | 100000 | 0 | n/a | n/a |
| ood:new_element | model2 | model | 300000 | 0 | n/a | n/a |
| ood:new_element | model2 | comparator | 100000 | 0 | n/a | n/a |
| ood:new_element | model2 | comparator | 300000 | 0 | n/a | n/a |
| ood:new_element | model4 | model | 100000 | 0 | n/a | n/a |
| ood:new_element | model4 | model | 300000 | 0 | n/a | n/a |
| ood:new_element | model4 | comparator | 100000 | 0 | n/a | n/a |
| ood:new_element | model4 | comparator | 300000 | 0 | n/a | n/a |
