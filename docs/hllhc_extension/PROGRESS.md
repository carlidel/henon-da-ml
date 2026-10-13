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

Owner messages during the session: AFS access can be arranged on request
(asked for `hl19/xsuite/lhc_thin.json`, `hl19/strengths/`, the WISE error
tables; not yet provided); do not time the laptop GPU (gaming card, poor
double precision).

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
| 3a | HTCondor-ready pipeline | `../hl-lhc-ml/` (package `hllhcml`, configs, htcondor/README.md, docs/PLAN.md, docs/runbook.md) | code written, unit tests pass, local smoke: `design` and `base` done, `configure` running, `labels`/`collect` pending |
| 3b | Resource and time overview | `../hl-lhc-ml/docs/resources_and_time.md` (+ `docs/cost_estimate_hllhc_v19.md` generated) | done |
| 4a | Review for AI agents | `docs/hllhc_extension/review_for_agents.md` | done |
| 4b | Review for the owner (very short) | `docs/hllhc_extension/review_for_owner.md` | done |
| 4c | Beamer presentation | `report/beamer/henon_da_ml_status.tex` + PDF | in progress |
| 5 | This tracker | `docs/hllhc_extension/PROGRESS.md` | kept current |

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

## Next steps (in order)

1. Finish the local smoke: `configure H00000` (running), then
   `labels H00000 0`, `labels H00000 1`, `collect`, `status --local`; fix
   whatever breaks (expected rough edges: `insert_element` API, monitor record
   shapes, `to_json` of a configured line, `optimize_for_tracking` keeping the
   monitors). Record the per-stage times of the smoke in
   `hllhc_study/outputs` and the experiments doc.
2. Beamer: write `report/beamer/henon_da_ml_status.tex`, build with
   tectonic, check the PDF, commit.
3. Commit the remaining docs (reviews, GPU note), push `hllhc-planning-20261013`.
4. If AFS files arrive: run `02_configure_bb_time_fli.py` logic on
   `lhc_thin.json` (adapt knob names to v1.9: `on_x1hs`, `on_x5vs`, …; use
   `configs/collider_base.yaml`), update the unit cost in both estimate
   documents, fill the TODO optics files in `hl-lhc-ml/configs/hllhc_v19.yaml`.
5. Optional: `hllhcml ml` on the smoke tree with `henonda` installed in the
   hllhc venv (needs torch, lightgbm) to debug the bridge.
