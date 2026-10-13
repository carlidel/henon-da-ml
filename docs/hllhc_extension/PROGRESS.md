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

## Conventions

- Branch of this repo: `hllhc-planning-20261013` (from `run-20261007`).
  Commit code and Markdown only; never data, logs, lattices, weights.
- The clone of the colleagues' repository lives at
  `hllhc_study/DA_study_HL19/` (git-ignored, nested git repo). Re-clone with
  `git clone https://github.com/maxtopp-mugglestone/DA_study_HL19.git hllhc_study/DA_study_HL19`.
- Python environment for the HL-LHC experiments: uv venv `~/.venvs/hllhc`
  (outside CERNBox), Python 3.12, xobjects 0.7.1, xdeps 0.10.21,
  xpart 0.23.22, xfields 0.27.4, xcoll 0.12.5, xmask 0.5.5, cpymad, tree_maker,
  plus `../xtrack` (branch `feature/chaos-indicators`, editable, `--no-deps`).
  These are the pins of `xsuite 0.63.5`, which pins `xtrack==0.115.5`, the
  version the chaos branch is based on. Activate with
  `. ~/.venvs/hllhc/bin/activate`. The `henonda` conda env stays untouched.
- Offline HL-LHC lattices: `../xtrack/test_data/hllhc15_collider/collider_00_from_mad.json`
  (xmask-built v1.5 collider, beam-beam lenses installed and inactive),
  `../xtrack/test_data/hllhc15_thick/*.json`, `../xtrack/test_data/hllhc15_noerrors_nobb/*.json`.
  The v1.9 lattice used by the colleagues is on AFS
  (`/afs/cern.ch/eng/acc-models/lhc/hl19/xsuite/lhc_thin.json`) and is not
  reachable from here.
- Experiment outputs go to `hllhc_study/outputs/` (git-ignored).
- Beamer: `report/beamer/`.

## Deliverables and status

| # | Deliverable | Path | Status |
| --- | --- | --- | --- |
| 1a | Notes on the DA_study_HL19 repository (structure, data flow, configs, how to run) | `docs/hllhc_extension/hl19_repository_notes.md` | TODO |
| 1b | Example HL-LHC lattice composition + few-turn tracking + FLI with chaos xtrack | `hllhc_study/scripts/` + `docs/hllhc_extension/hllhc_tracking_experiments.md` | TODO |
| 1c | Computing-cost estimate of a full HL-LHC simulation | `docs/hllhc_extension/hllhc_compute_estimate.md` | TODO |
| 2 | Parameter-space proposal (short report + table) | `docs/hllhc_extension/parameter_space_proposal.md` | TODO |
| 3a | HTCondor-ready pipeline skeleton | `../hl-lhc-ml/` | TODO |
| 3b | Resource and time overview for the HL-LHC campaign | `../hl-lhc-ml/docs/resources_and_time.md` | TODO |
| 4a | Review for AI agents | `docs/hllhc_extension/review_for_agents.md` | TODO |
| 4b | Review for the owner (very short) | `docs/hllhc_extension/review_for_owner.md` | TODO |
| 4c | Beamer presentation | `report/beamer/henon_da_ml_status.tex` (+ PDF built with `tex` conda env or tectonic) | TODO |
| 5 | This tracker | `docs/hllhc_extension/PROGRESS.md` | in progress |

## Log

- 2026-10-13 22:40 Started. Read the final report (`report/iterations/reduced-2026-10-11`),
  `docs/PLAN.md`, the IPAC'24 paper, the HTCondor tutorial (exercises 1-11),
  the HTCondor concept pages (dataflow, xrootd plugin, EosSubmit, GPUs,
  fair-share, containers), the DA_study_HL19 scripts and configs. Cloned the
  repository. Created branch and folders. Environment `~/.venvs/hllhc` being
  built in the background.

## What is known so far (for whoever resumes)

See `hl19_repository_notes.md` once written. Facts gathered before that:

- DA_study_HL19 = xsuite-native rewrite of the old `DA_study` / `example_DA_study`
  (Droin) framework for HL-LHC v1.9 optics. Two "generations" of jobs managed
  by `tree_maker`: gen 1 builds the particle distribution and the base
  collider (xtrack env from the acc-models `lhc_thin.json` + optics strengths
  `.madx` loaded via `lhc.vars.load`, octupole knobs, beam-beam lenses
  installed with xmask, closed-orbit reference), gen 2 configures (knobs,
  tune/chroma/coupling matching with `xmask.machine_tuning`, luminosity
  levelling in IP1/5 by intensity and IP2/8 by separation, beam-beam
  configured and masked by filling scheme, worst bunch), then tracks one
  particle chunk for `n_turns` (1e6 in the scan scripts) with
  `optimize_for_tracking`, and writes `output_particles.parquet`.
- Particle distribution: radii 4-8 sigma in `2*16*(r_max-r_min)` = 128 steps,
  5 angles, delta = 27e-5, split into `n_split` = 5 chunks (~128 particles
  each) -> 5 HTCondor jobs per working point, flavour `testmatch` (3 days),
  4 CPUs each (`request_CPUs = 4`, `xo.ContextCpu(omp_num_threads=4)`).
- Tune scan: Qx in 62.305..62.329, Qy in 60.305..60.329 step 0.001, upper
  triangle (Qy >= Qx - 2 + 0.0039): 25x25/2 ~ 325 working points x 5 chunks
  = ~1600 jobs. Octupole scan: 16 Qx values x 50 currents in [-600, 600] A
  along the diagonal Qy = Qx - 2 + 0.005.
- DA read-out (`3_postprocess.py`): per working point, the **minimum radius
  of the lost particles** (over angles and chunks); `analysis_functions.plot_heatmap`
  draws the (Qx, Qy) map with a 6 sigma contour, exactly the IPAC'24 plots.
- HTCondor submission (`2_run_jobs.py`): one `.sub` per generation with
  `initialdir` per node, `transfer_input_files` including the Python env
  tarball from EOS (`eos_python`, `root://eosuser.cern.ch//eos/user/.../DA19.tar.gz`),
  `+AccountingGroup = "group_u_ATS.all"`, `+JobFlavour`, `request_CPUs = 4`.
