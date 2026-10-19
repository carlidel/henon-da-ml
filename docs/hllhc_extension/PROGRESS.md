# HL-LHC extension: progress tracker

Read this first if you are an agent resuming the work. It records the owner's
request of 13 October 2026, the plan derived from it, what is done, where each
deliverable lives, and what to do next. Update it after every milestone.

## The request (owner, 13 Oct 2026, verbatim essentials)

1. **Study the colleagues' HL-LHC repository**
   (<https://github.com/maxtopp-mugglestone/DA_study_HL19/>) in a dedicated
   folder; compose example HL-LHC lattices and do *very few* turns plus FLI
   tracking with our chaos-indicators xtrack; do not spend time on xtrack
   tests. Document for humans and agents how the repository works, and write
   an overall estimate of the computing cost of a full HL-LHC lattice
   simulation.
2. **Parameter space proposal** for the training / validation / test data set
   of the HL-LHC study: educated guesses from the repository and the
   literature, as a *very short, pragmatic report with a table*. Reference
   benchmark: `/home/camontan/Downloads/document.pdf` = C. Droin et al.,
   "Status of beam-beam studies for the HL-LHC", IPAC'24 THPC77 (minimum DA
   over 10^6 turns on tune grids, per optics / octupole / emittance / filling
   scheme). Those plots are the final benchmark to reproduce.
3. **HTCondor-ready pipeline** in `../hl-lhc-ml/` (sibling of this repo),
   shaped like the Hénon study but written for the CERN batch system
   (`/home/camontan/Things/newbatchdocs/docs/tutorial`). Do **not** launch
   anything (not on the CERN network). Provide a complete overview of the
   computational resources and time, for training/validation/test data sets
   **and** final visualisable grid scans. HL-LHC can reasonably go only up to
   10^6 turns, and that is already a big effort.
4. **Hénon research wrap-up**: (a) review and assessment of the current state
   and of improvements for the extrapolation potential of chaos indicators, as
   a schematic `.md` for AI agents and a very short, essential `.md` for the
   owner; (b) a very short beamer presentation with the essential concepts,
   plots and main results so far, plus the next steps with the HL-LHC model.
5. Keep this tracker up to date so another model can finish the work.

Owner messages during the session:
- AFS is mounted by sshfs at `/afs` (unstable): the v1.9 lattice and the
  `cycle_round_v0` strengths were copied to `~/.cache/hllhc/acc-models-hl19/`
  on 14 Oct 00:00 (checksum verified). The colleagues' WISE error tables
  (`/afs/cern.ch/work/t/toppmugg/private/...`) are not readable.
- Do not time the laptop GPU (gaming card, poor double precision).
- 14 Oct 00:05, on `review_for_owner.md`: (1) the minimum DA over angles is
  an unstable observable of a chaotic space; never rely on it, always use the
  angular mean and similar angle-averaging constructs; (2) run the learning
  curve study on the Hénon data and draw (cautious) conclusions; (3) work on
  the edge-position formulation as the DA head, without generating data.

## Conventions

- Branch of this repo: `hllhc-planning-20261013` (from `run-20261007`).
  Commit code and Markdown only; never data, logs, lattices, weights.
- The clone of the colleagues' repository lives at
  `hllhc_study/DA_study_HL19/` (git-ignored, nested git repo). Re-clone with
  `git clone https://github.com/maxtopp-mugglestone/DA_study_HL19.git hllhc_study/DA_study_HL19`.
- Python environment for the HL-LHC work: uv venv `~/.venvs/hllhc`
  (outside CERNBox), Python 3.12, xobjects 0.7.1, xdeps 0.10.21,
  xpart 0.23.22, xfields 0.27.4, xcoll 0.12.5, xmask 0.5.5, cpymad, tree_maker,
  pytest, plus `../xtrack` (branch `feature/chaos-indicators`, editable,
  `--no-deps`) and `../hl-lhc-ml` (editable). These are the pins of
  `xsuite 0.63.5`, which pins `xtrack==0.115.5`, the version the chaos branch
  is based on. Activate with `. ~/.venvs/hllhc/bin/activate`; set
  `XTRACK_DIR=$PWD/../xtrack`. The `henonda` conda env stays untouched.
  CuPy is installed but xobjects does not see it (missing `libcublasLt.so.13`
  in the venv; the libraries exist in the henonda conda env under
  `site-packages/nvidia/cu13/lib`): irrelevant since GPU timing was dropped.
- Offline HL-LHC lattices: `../xtrack/test_data/hllhc15_collider/collider_00_from_mad.json`
  (xmask-built v1.5 collider, no beam-beam lenses, knobs at zero),
  `../xtrack/test_data/hllhc15_thick/*.json`, `../xtrack/test_data/hllhc15_noerrors_nobb/*.json`.
  The v1.9 lattice used by the colleagues is on AFS
  (`/afs/cern.ch/eng/acc-models/lhc/hl19/xsuite/lhc_thin.json`).
- Experiment outputs go to `hllhc_study/outputs/` (git-ignored); the configured
  v1.5 collider with beam-beam is `hllhc_study/outputs/hllhc15_collision_bb.json`.
- Beamer: `report/beamer/` (build with `conda run -n tex tectonic -X compile henon_da_ml_status.tex`).
- `hl-lhc-ml` is its own git repository (branch `main`, no remote yet).

## Deliverables and status

| # | Deliverable | Path | Status |
| --- | --- | --- | --- |
| 1a | Notes on the DA_study_HL19 repository | `docs/hllhc_extension/hl19_repository_notes.md` | done |
| 1b | HL-LHC lattice composition + few-turn tracking + FLI/SALI/FMA with chaos xtrack | `hllhc_study/scripts/01_*.py`, `02_*.py`; `docs/hllhc_extension/hllhc_tracking_experiments.md` | done on v1.5 offline; redo on v1.9 when AFS files arrive |
| 1c | Computing-cost estimate of a full HL-LHC simulation | `docs/hllhc_extension/hllhc_compute_estimate.md` | done |
| 2 | Parameter-space proposal (short report + table) | `docs/hllhc_extension/parameter_space_proposal.md` | done; open points for the owner listed at its end |
| 3a | HTCondor-ready pipeline | `../hl-lhc-ml/` (package `hllhcml`, configs, htcondor/README.md, docs/PLAN.md, docs/runbook.md) | code written, unit tests pass, local smoke validated end to end on the offline collider (design, base, configure, labels x2, collect); HTCondor submission untested (needs the CERN network) |
| 3b | Resource and time overview | `../hl-lhc-ml/docs/resources_and_time.md` (+ `docs/cost_estimate_hllhc_v19.md` generated) | done |
| 4a | Review for AI agents | `docs/hllhc_extension/review_for_agents.md` | done |
| 4b | Review for the owner (very short) | `docs/hllhc_extension/review_for_owner.md` | done; updated 14 Oct with the learning-curve and edge-head results |
| 6 | Learning curve on the Hénon data (owner, 14 Oct) | `docs/hllhc_extension/learning_curve.md`, `learning_curve_table.md`, `figures/learning-curve.pdf`, `workflow/learning_curve.py`, raw `~/.cache/henonda/learning-curve/` | done |
| 7 | Edge-position head study (owner's point 3, 14 Oct) | `docs/hllhc_extension/edge_head.md`, `edge_head_table.md`, `figures/edge-head.pdf`, `workflow/edge_head_study.py`, raw `~/.cache/henonda/edge-head/` | done |
| 8 | v1.9 lattice: pipeline run end to end + unit cost | `hl-lhc-ml/configs/hllhc_v19_laptop.yaml`, `hllhc_study/scripts/04_time_hl19.py`, experiments doc section 7 | done (0.27 ms per particle-turn; all estimates updated) |
| 4c | Beamer presentation | `report/beamer/henon_da_ml_status.tex` + `henon_da_ml_status.pdf` (14 slides incl. learning curve and edge head, built with tectonic) | done |
| 9 | Resources and time of the initial campaign (pilot + minimal variant) | `docs/hllhc_extension/initial_campaign_estimate.md`, `hl-lhc-ml/configs/hllhc_v19_pilot.yaml` | done (14 Oct): pilot 116 configurations, 4,640 core-hours, 2-3 days; with the minimal variant ~23,000 core-hours, about 2 weeks |
| 5 | This tracker | `docs/hllhc_extension/PROGRESS.md` | kept current |

## Log (continued on 14 Oct)

- 14 Oct 00:00 AFS via sshfs: `hl19` model read. Official pp cycle
  (`scenarios/cycle/pp`): 6.8 TeV; collapse at beta* 1.0 m (crab 0, I_MO
  -300 A, Q' 20, separation 0.5 -> 0 mm); luminosity ramp 1.0 -> 0.62 m with
  crab 0 -> 190 murad, I_MO -300 -> -60 A, Q' 20 -> 5; levelling 0.62 -> 0.15 m
  in 15 steps (crab 190, I_MO -60, Q' 5). Knobs `i_mo.b1/b2`, `on_dx1hs`,
  `on_x2v = on_x8v = 200`, `on_sep8h = 0.043`, no `on_disp`. Proposal,
  `configs/hllhc_v19.yaml` and the config defaults updated accordingly;
  `configs/collider_hl19_official.yaml` added (default).
- 14 Oct 00:10 `hllhcml` on the real v1.9 lattice (`configs/hllhc_v19_laptop.yaml`,
  levelling step 11 at 19 cm): `base` OK in 176 s (45,211 elements per beam);
  `configure` failed twice on `on_disp` (colleagues' knob expressions, then
  the orbit-correction reference knobs) and was fixed (official knobs;
  `_adapt_ref_knobs`); third run in progress.
- 14 Oct 00:20 Minimum-over-angles wording replaced by the angular mean in
  every document and in the slides (rebuilt). `workflow/learning_curve.py`
  and `workflow/edge_head_study.py` written and smoke-tested.
- 14 Oct 00:25 v1.9 chain complete (configure 7.5 min, labels, collect);
  `04_time_hl19.py`: 0.27 ms per particle-turn (BB on, optimised), 0.73 as
  loaded, OpenMP 4 x1.3. Estimates redone with 273 us: 40 core-hours per
  configuration, 5.4e4 core-hours for the campaign (2.6 days at 1,000
  cores), one colleagues' scan 1.26e4 core-hours.
- 14 Oct 00:45 Learning curve done (35 GPU minutes): see `learning_curve.md`.
- 14 Oct 00:55 Edge-head study done (12 GPU minutes): see `edge_head.md`.
  Reviews, slides (14 pages) and this tracker updated.

- 14 Oct (later) Initial-campaign estimate written (`initial_campaign_estimate.md`) from the pilot preset left uncommitted at 08:20 (now committed in hl-lhc-ml); stale v1.5 figures for the colleagues' scan fixed in `resources_and_time.md`.

- 14 Oct (evening) Owner decisions: DA_study_HL19 conventions authoritative
  over IPAC'24; `cycle_round_v0`; intensity fixed; no error tables; 11 angles
  containing the colleagues' 5; quotas approved; submitter still open.
  Done in hl-lhc-ml `1c4b9fb`: crab range [-190, 0] (checked on the v1.9
  lattice: dx_zeta(IP1) = on_crab1, negative compensates the +250 crossing;
  the earlier switch to +190 from the acc-models readme was wrong for this
  lattice), intensity 2.2e11, angles via `linspace(0, 90, n + 2)[1:-1]` (the
  old midpoint formula did not give the proposal's 7.5-deg grid),
  `grid.comparison_angle_indices`, site profiles `configs/sites/` + `--site` /
  `HLLHCML_SITE` (outside the hash; `prepare` ships the resolved
  `study.yaml`), preset `hllhc_v19_minimal.yaml`. Tests pass (8).

## Log

- 2026-10-13 22:40 Started. Read the final report, `docs/PLAN.md`, the IPAC'24
  paper, the HTCondor docs (tutorial + concepts), the DA_study_HL19 scripts
  and configs. Cloned the repository. Created branch and folders.
- 23:00 Environment `~/.venvs/hllhc` built. Script 01: the offline v1.5
  collider loads (23,668 elements, no beam-beam, RF off). Script 02: knobs
  set, beam-beam installed (180 LR + 44 HO lenses) and configured, timings
  (526 / 126 / 158 us per particle-turn: as loaded / optimised / optimised
  with beam-beam), FLI/SALI/FMA smoke OK. Written: repository notes,
  parameter-space proposal, experiments doc, compute estimate.
- 23:15 `hl-lhc-ml` written: config, design, grid, io, track, features,
  collider, bunch_schedule, orbit_correction (copied from the colleagues),
  jobs, htcondor, estimate, ml, cli; configs (hllhc_v19, smoke, two collider
  YAMLs); htcondor/README, docs/PLAN, runbook, resources_and_time; tests
  (5 pass). `hllhcml design` + `estimate` for hllhc_v19: 1,358
  configurations, 4.7e11 particle-turns, 3.2e4 core-hours. Fix: xtrack
  needs `XSUITE_ALLOW_KERNEL_COMPILATION=1` (set in `hllhcml/__init__.py`
  and `run_job.sh`); xdeps INFO logging silenced in the CLI.
- 23:25 Smoke `base` job OK (74 s). Reviews for agents and owner written.
  Commits: henon-da-ml `f566dc1`, hl-lhc-ml `a885a5c`. GPU timing dropped
  on the owner's instruction.
- 23:45 Beamer built (12 slides) and committed (`8fedd87`). Smoke
  `configure`, `labels 0/1`, `collect` run; three fixes: GALI read only when
  requested, monitors placed at the point of minimal longitudinal leakage
  (dispersion at the line start and crab crossing at IP1 both corrupted the
  small-amplitude tunes), local store tolerates same-file copies. Final
  smoke tree in `hl-lhc-ml/results/smoke/` (labels: DA 9.0 to 5.2 sigma from
  100 to 1e4 turns; replicas show the noise floor). Branch pushed.

## Next steps (in order)

1. Done 19 Oct 2026: the submitter is the CERN account maaquili (owner's
   decision); outputs on maaquili's EOS/CERNBox, camontan's area read only
   (shared as Viewer, cloned once). Profile `hl-lhc-ml/configs/sites/maaquili.yaml`,
   exact lxplus commands in `hl-lhc-ml/htcondor/lxplus_maaquili.md` (commit
   a72bcb9). The batch env is now a relocatable standalone Python 3.12.13
   (`htcondor/requirements-batch.txt`; setuptools was missing), tested locally.
2. maaquili runs `lxplus_maaquili.md` for the standard campaign `hllhc_v19`
   (1,358 configurations, 6,795 jobs, hash 10e7b2b4944f528f). The pilot and
   minimal presets remain available as smaller first steps.
3. Read the pilot (matching success, wall times, loss fraction, batch speed,
   E1/E2 on the angular-mean DA); re-run `hllhcml estimate` with the measured
   numbers; submit `hllhc_v19_minimal.yaml` (18,500 core-hours).
4. Run `hllhcml ml` locally on the smoke tree with `henonda` in the hllhc venv
   to debug the bridge before real data exist.
5. Hénon-side improvements left in `review_for_agents.md`: seed sensitivity,
   hybrid scheme simulation on the scan, feature-horizon cost curve, honest
   time-head intervals. Never use the minimum over angles (owner, 14 Oct).
6. For the HL-LHC model: two heads (survival + edge) and both read-outs, the
   conformal-margin acceptance rule, a learning curve re-measured on the
   HL-LHC data at about 200 configurations; comparisons with the colleagues'
   maps on their 5 angles only (`grid.comparison_angle_indices`).
