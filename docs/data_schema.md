# Data schema

Generated from `henonda.io.SCHEMAS` (`henonda schema-doc > docs/data_schema.md`);
a test fails if this file and the code disagree. Paths are relative to
`results/<preset>/`. Names with regex characters are column families
(e.g. `fli_s\d+` is `fli_s0`, `fli_s1`, ... at `tracking.sample_turns`).
Lengths are in normalised coordinates (`norm.`), times in turns.

Every file carries a provenance stamp with `kind`, `config_hash`, `preset`, `study_commit`, `xtrack_commit`, `context`, `henonda_version`, `timestamp`: in the Parquet schema
metadata (key `henonda`), in the NPZ array `_provenance`, or under the JSON
key `_provenance`.

## `pairs.parquet` (pairs, parquet)

Stage 1, design: one row per pair.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | configuration id + '_s' + seed index |
| `pair_index` | int | 1 | row index; seeds the per-pair random stream |
| `config_id` | str | - | configuration id (A, B, T, S, N prefix) |
| `config_code` | int | 1 | integer configuration code (family code x 1e6 + index) |
| `seed_index` | int | 1 | error realization index |
| `family` | str | - | A (single map) or B (chain); OOD families are A-like |
| `ood_family` | str | - | '' or tune_box, strong_mod, fresh_seeds, new_element |
| `split` | str | - | train, val, cal, test or ood |
| `qx` | float | 1 | horizontal tune nu_x = omega0_x / 2 pi |
| `qy` | float | 1 | vertical tune |
| `eps` | float | 1 | modulation amplitude epsilon |
| `n_elements` | int | 1 | number of Henon elements M |
| `sextupole` | list[float] | norm. | k2 per element (Henon convention) |
| `octupole_mu` | list[float] | 1 | mu per element (k3 = 6 mu) |
| `phase_frac_x` | list[float] | 1 | fraction of omega0_x per element |
| `phase_frac_y` | list[float] | 1 | fraction of omega0_y per element |
| `bb_tune_shift` | float | 1 | beam-beam surrogate tune shift dQ (0 if absent) |
| `bb_separation` | float | norm. | beam-beam surrogate separation d (0 if absent) |
| `long` | bool | 1 | labels continue to long.turns |
| `gold` | bool | 1 | labels continue to gold.turns |

## `map_features.parquet` (map_features, parquet)

Stage 2, map features of the unmodulated one-turn map; one row per pair.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `mf_qx` | float | 1 | linear tune of the one-turn matrix (incl. beam-beam quadrupole) |
| `mf_qy` | float | 1 | linear vertical tune |
| `mf_eps` | float | 1 | modulation amplitude epsilon |
| `mf_res_dist_(10\|[3-9])` | float | 1 | tune-plane distance to the nearest resonance of that order |
| `mf_detune_q0x` | float | 1 | fitted Qx at zero amplitude |
| `mf_detune_q0y` | float | 1 | fitted Qy at zero amplitude |
| `mf_detune_a(xx\|xy\|yx\|yy)` | float | 1/norm.^2 | fitted dQ_i/dJ_j |
| `mf_detune_resid` | float | 1 | RMS residual of the detuning fit |
| `mf_rdt_\d{4}` | float | norm.^(1-p/2) | /f_jklm/ first-order RDT, orders 3-5 |

## `coarse/{pair}.npz` (coarse, npz)

Stage 3, coarse scan and edge.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `alpha` | float | rad | angles (n_angles,) |
| `radii` | float | norm. | coarse radii (n_radii,) |
| `lost_turn` | int | turn | loss turn per (angle, radius), -1 if alive |
| `r_edge` | float | norm. | edge r_e(alpha): smallest radius lost before n_turns |
| `edge_found` | bool | 1 | a coarse radius was lost at this angle |
| `n_turns` | int | turn | coarse horizon |
| `_provenance` | str | - | JSON provenance stamp |

## `orbits/{pair}.parquet` (orbits, parquet)

Stage 4, indicators and orbit statistics; one row per band orbit.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `orbit_index` | int | 1 | index into the band grid |
| `angle_index` | int | 1 | angle index k, alpha_k = (k + 1/2)(pi/2)/n_angles |
| `radius_index` | int | 1 | radius index along the radial line (ascending r) |
| `alpha` | float | rad | angle in the (x, y) plane |
| `r` | float | norm. | initial radius sqrt(x0^2 + y0^2) (normalised coordinates) |
| `r_over_edge` | float | 1 | r / r_e(alpha) |
| `is_deep` | bool | 1 | deep orbit (0.1-0.45 r_e) rather than band |
| `x0` | float | norm. | initial x (px0 = py0 = 0) |
| `y0` | float | norm. | initial y |
| `jx0` | float | norm.^2 | initial action x0^2 / 2 |
| `jy0` | float | norm.^2 | initial action y0^2 / 2 |
| `valid_s\d+` | bool | 1 | orbit and ghosts alive at sample turn i |
| `fli_s\d+` | float | 1 | FLI at sample turn i (NaN if lost) |
| `fli_n_s\d+` | float | 1/turn | FLI / n |
| `fli_birkhoff_s\d+` | float | 1/turn | Birkhoff-weighted FLI |
| `sali_s\d+` | float | 1 | SALI |
| `gali[2-9]_s\d+` | float | 1 | GALI_k |
| `lyap_slope` | float | 1/turn | slope of max-ghost log growth across sample turns |
| `rem_h\d+` | float | norm. | reversibility error at REM horizon i |
| `ind_lost_turn` | int | turn | earliest loss turn of orbit or ghosts in the indicator run, -1 if none |
| `qx` | float | 1 | Birkhoff tune, first FMA window |
| `qy` | float | 1 | Birkhoff tune, first FMA window |
| `qx2` | float | 1 | tune, second FMA window |
| `qy2` | float | 1 | tune, second FMA window |
| `tune_diffusion` | float | log10 | log10 of the tune change between windows |
| `fma_valid` | bool | 1 | complete FMA measurement |
| `res_dist` | float | 1 | distance of (qx, qy) to the nearest resonance of order <= 10 |
| `res_order` | int | 1 | order of that resonance (0 if no tunes) |
| `stat_rho_max_ratio` | float | 1 | max rho / rho0 over monitor records, rho^2 = 2(Jx + Jy) |
| `stat_jx_relstd` | float | 1 | std / mean of Jx |
| `stat_jy_relstd` | float | 1 | std / mean of Jy |
| `stat_jx_maxmin` | float | 1 | max Jx / min Jx |
| `stat_jy_maxmin` | float | 1 | max Jy / min Jy |
| `stat_n_records` | int | 1 | monitor records before the loss |

## `labels/{pair}.npz` (labels, npz)

Stage 5, labels to tracking.label_turns.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `grid_angle_index` | int | 1 | angle index k, alpha_k = (k + 1/2)(pi/2)/n_angles |
| `grid_radius_index` | int | 1 | radius index along the radial line (ascending r) |
| `grid_alpha` | float | rad | angle in the (x, y) plane |
| `grid_r` | float | norm. | initial radius sqrt(x0^2 + y0^2) (normalised coordinates) |
| `grid_r_over_edge` | float | 1 | r / r_e(alpha) |
| `grid_is_deep` | bool | 1 | deep orbit (0.1-0.45 r_e) rather than band |
| `grid_x0` | float | norm. | initial x (px0 = py0 = 0) |
| `grid_y0` | float | norm. | initial y |
| `lost_turn` | int | turn | turn in which the orbit was lost (xtrack at_turn), -1 if alive at the horizon |
| `time` | int | turn | right-censored survival time: lost_turn if event else horizon |
| `event` | bool | 1 | lost before the horizon |
| `horizon` | int | turn | stage horizon (censoring time) |
| `da_turns` | int | turn | turns N of the tracked DA(N) curve |
| `da_angle` | float | norm. | tracked connected-region DA per angle, shape (n_turns, n_angles) |
| `da_pair` | float | norm. | tracked pair DA = mean over angles, shape (n_turns,) |
| `final_particle_id` | int | 1 | state after the stage horizon: particle id = orbit index |
| `final_x` | float | norm. | state after the stage horizon: x |
| `final_px` | float | norm. | state after the stage horizon: px |
| `final_y` | float | norm. | state after the stage horizon: y |
| `final_py` | float | norm. | state after the stage horizon: py |
| `final_zeta` | float | m | state after the stage horizon: zeta (unused, 0) |
| `final_delta` | float | 1 | state after the stage horizon: delta (unused, 0) |
| `final_state` | int | 1 | state after the stage horizon: xtrack state (> 0 alive) |
| `final_at_turn` | int | turn | state after the stage horizon: turn reached (loss turn if lost) |
| `_provenance` | str | - | JSON provenance stamp |

## `replicas/{pair}.npz` (replicas, npz)

Stage 6, replicas near the boundary.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `orbit_index` | int | 1 | replicated band orbits |
| `copy_rel_displacement` | float | 1 | relative x displacement of each copy |
| `lost_turn` | int | turn | loss turn per (orbit, copy), -1 if alive at the horizon |
| `original_lost_turn` | int | turn | loss turn of the original orbit |
| `horizon` | int | turn | label horizon |
| `boundary_distance` | float | 1 | /r - b(alpha)/ / r_e |
| `_provenance` | str | - | JSON provenance stamp |

## `long/{pair}.npz` (long, npz)

Stage 7, survivors continued to long.turns.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `lost_turn` | int | turn | turn in which the orbit was lost (xtrack at_turn), -1 if alive at the horizon |
| `time` | int | turn | right-censored survival time: lost_turn if event else horizon |
| `event` | bool | 1 | lost before the horizon |
| `horizon` | int | turn | stage horizon (censoring time) |
| `da_turns` | int | turn | turns N of the tracked DA(N) curve |
| `da_angle` | float | norm. | tracked connected-region DA per angle, shape (n_turns, n_angles) |
| `da_pair` | float | norm. | tracked pair DA = mean over angles, shape (n_turns,) |
| `final_particle_id` | int | 1 | state after the stage horizon: particle id = orbit index |
| `final_x` | float | norm. | state after the stage horizon: x |
| `final_px` | float | norm. | state after the stage horizon: px |
| `final_y` | float | norm. | state after the stage horizon: y |
| `final_py` | float | norm. | state after the stage horizon: py |
| `final_zeta` | float | m | state after the stage horizon: zeta (unused, 0) |
| `final_delta` | float | 1 | state after the stage horizon: delta (unused, 0) |
| `final_state` | int | 1 | state after the stage horizon: xtrack state (> 0 alive) |
| `final_at_turn` | int | turn | state after the stage horizon: turn reached (loss turn if lost) |
| `_provenance` | str | - | JSON provenance stamp |

## `gold/{pair}.npz` (gold, npz)

Stage 8, survivors continued to gold.turns.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `lost_turn` | int | turn | turn in which the orbit was lost (xtrack at_turn), -1 if alive at the horizon |
| `time` | int | turn | right-censored survival time: lost_turn if event else horizon |
| `event` | bool | 1 | lost before the horizon |
| `horizon` | int | turn | stage horizon (censoring time) |
| `da_turns` | int | turn | turns N of the tracked DA(N) curve |
| `da_angle` | float | norm. | tracked connected-region DA per angle, shape (n_turns, n_angles) |
| `da_pair` | float | norm. | tracked pair DA = mean over angles, shape (n_turns,) |
| `final_particle_id` | int | 1 | state after the stage horizon: particle id = orbit index |
| `final_x` | float | norm. | state after the stage horizon: x |
| `final_px` | float | norm. | state after the stage horizon: px |
| `final_y` | float | norm. | state after the stage horizon: y |
| `final_py` | float | norm. | state after the stage horizon: py |
| `final_zeta` | float | m | state after the stage horizon: zeta (unused, 0) |
| `final_delta` | float | 1 | state after the stage horizon: delta (unused, 0) |
| `final_state` | int | 1 | state after the stage horizon: xtrack state (> 0 alive) |
| `final_at_turn` | int | turn | state after the stage horizon: turn reached (loss turn if lost) |
| `_provenance` | str | - | JSON provenance stamp |

## `modulation.json` (modulation, json)

Omega_k rounding log.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `period_turns` | int | turn | table length L |
| `m_k` | any | 1 | integers m_k of Omega_k = 2 pi m_k / L |
| `Omega_k` | any | rad/turn | frequencies from the modulation file |
| `Omega_k_rounded` | any | rad/turn | rounded frequencies |
| `abs_error` | any | rad/turn | rounded - given |
| `rel_error` | any | 1 | relative rounding error |
| `max_abs_error` | float | rad/turn | max /abs_error/ |
| `max_rel_error` | float | 1 | max /rel_error/ |
| `eps_k` | any | 1 | line amplitudes |
| `reference` | str | - | source of the spectrum |
| `_provenance` | any | - | provenance stamp |

## `generation_summary.json` (generation_summary, json)

Every generated artifact validated; counts per kind.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `validated` | any | - | number of validated files per artifact kind |
| `config_hash` | str | - | config hash |
| `_provenance` | any | - | provenance stamp |

## `dataset/targets.parquet` (targets, parquet)

Dataset: one row per band orbit with its survival targets.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `orbit_index` | int | 1 | band orbit index |
| `angle_index` | int | 1 | angle index |
| `radius_index` | int | 1 | radius index |
| `r` | float | norm. | initial radius |
| `config_id` | str | - | configuration id |
| `split` | str | - | train, val, cal, test or ood |
| `ood_family` | str | - | OOD family or '' |
| `family` | str | - | A or B |
| `seed_index` | int | 1 | error realization |
| `lost_turn` | int | turn | loss turn, -1 if alive at the label horizon |
| `time` | int | turn | censored survival time |
| `event` | bool | 1 | lost before the label horizon |
| `early_lost` | bool | 1 | lost before feature_turns: excluded from training |
| `bin_index` | int | 1 | survival bin k (n_bins = censored, -1 = early lost) |
| `surv_\d+` | int | 1 | 1[time >= t_k] at horizon k |

## `dataset/transforms.json` (transforms, json)

Feature lists, log floors and training-split statistics.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `orbit` | any | - | orbit feature columns, mean, std, mask columns, log floors |
| `map` | any | - | map feature columns, mean, std, mask columns, log floors |
| `edges` | any | turn | survival bin edges e_0..e_K |
| `horizons` | any | turn | horizons t_k = e_(k+1) |
| `feature_turns` | int | turn | indicator horizon |
| `label_turns` | int | turn | label horizon |
| `n_train_orbits` | int | 1 | training rows used for the statistics |
| `n_train_pairs` | int | 1 | training pairs |
| `_provenance` | any | - | provenance stamp |

## `predictions/{model}.parquet` (predictions, parquet)

Per-orbit survival predictions of a model (every split).

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `angle_index` | int | 1 | angle index |
| `radius_index` | int | 1 | radius index |
| `s_\d+` | float | 1 | predicted P(T >= t_k) |
| `logit_\d+` | float | 1 | hazard logit of bin k (survival network only) |

## `predictions/{model}.parquet` (da_predictions, parquet)

Per-line angular DA predictions of the knob regressors.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `angle_index` | int | 1 | angle index |
| `da_\d+` | float | norm. | predicted angular DA(t_k) |

## `aggregate/angular_da.parquet` (angular_da, parquet)

Connected angular DA(t_k) per (pair, angle) and model.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `config_id` | str | - | configuration id |
| `split` | str | - | split |
| `ood_family` | str | - | OOD family or '' |
| `seed_index` | int | 1 | error realization |
| `model` | str | - | tracked, fli_threshold, lightgbm, knob, knob_seed, survnet_raw, survnet |
| `da_\d+` | float | norm. | DA at horizon t_k |
| `lo_last` | float | norm. | conformal lower bound at the label horizon (survnet only) |
| `hi_last` | float | norm. | conformal upper bound at the label horizon (survnet only) |
| `angle_index` | int | 1 | angle index |

## `aggregate/pair_da.parquet` (pair_da, parquet)

Pair DA(t_k) = mean of angular DA, per pair and model.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `config_id` | str | - | configuration id |
| `split` | str | - | split |
| `ood_family` | str | - | OOD family or '' |
| `seed_index` | int | 1 | error realization |
| `model` | str | - | tracked, fli_threshold, lightgbm, knob, knob_seed, survnet_raw, survnet |
| `da_\d+` | float | norm. | DA at horizon t_k |
| `lo_last` | float | norm. | conformal lower bound at the label horizon (survnet only) |
| `hi_last` | float | norm. | conformal upper bound at the label horizon (survnet only) |

## `aggregate/calibration.json` (calibration, json)

Temperatures and conformal quantiles fitted on the calibration split.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `temperatures` | any | 1 | hazard temperature per horizon |
| `q_angle` | float | norm. | conformal half-width, angular DA at the label horizon |
| `q_pair` | float | norm. | conformal half-width, pair DA at the label horizon |
| `alpha` | float | 1 | miscoverage level |
| `horizons` | any | turn | horizons t_k |
| `n_cal_lines` | int | 1 | calibration radial lines |
| `n_cal_pairs` | int | 1 | calibration pairs |
| `_provenance` | any | - | provenance stamp |

## `timehead/fits.parquet` (timehead, parquet)

Time-head posteriors per pair (model and comparator).

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `pair_id` | str | - | pair id |
| `config_id` | str | - | configuration id |
| `ood_family` | str | - | OOD family or '' |
| `split` | str | - | test or ood |
| `da_model` | str | - | model2 (Eq. 20) or model4 (Eq. 23) of PRAB 22, 104003 (2019) |
| `method` | str | - | model (predicted DA) or comparator (tracked DA to the label horizon) |
| `rho_median` | float | norm. | posterior median of rho* |
| `kappa_median` | float | 1 | posterior median of kappa |
| `n_divergent` | int | 1 | divergent NUTS transitions of the fit |
| `target_turn_\d+` | int | turn | target turn j |
| `da_q(05\|50\|95)_\d+` | float | norm. | posterior DA quantiles at target turn j |

## `report/E{i}.json` (experiment, json)

One experiment table (records).

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `experiment` | str | - | E1 ... E7 |
| `records` | any | - | rows of the experiment table |
| `_provenance` | any | - | provenance stamp |

## `report/metrics.json` (report, json)

Go/no-go table and every experiment.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `go_no_go` | any | - | criteria with value, threshold and PASS/FAIL/n/a |
| `experiments` | any | - | E1-E7 tables |
| `_provenance` | any | - | provenance stamp |

## `bench.json` (bench, json)

Stage 0 throughput benchmark.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `context` | str | - | cpu or cupy |
| `rows` | any | orbit-turns/s | mode, particles, processes, turns, max elapsed, throughput |
| `best` | any | orbit-turns/s | best throughput per mode with its concurrency |
| `gpu_slots_recommended` | int | 1 | processes of the best plain-tracking throughput |
| `_provenance` | any | - | provenance stamp |

## `estimate.json` (estimate, json)

Wall-time estimate of full and reduced.

| Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `full` | any | h | per-stage hours of the full preset |
| `reduced` | any | h | per-stage hours of the reduced preset |
| `recommendation` | str | - | full, reduced or neither |
| `_provenance` | any | - | provenance stamp |
