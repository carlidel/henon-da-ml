# The DA_study_HL19 repository: how it works

Notes for humans and agents on <https://github.com/maxtopp-mugglestone/DA_study_HL19>
(clone at `hllhc_study/DA_study_HL19/`, commit `28d390a`, 8 Oct 2026). It is
the xsuite-native successor of C. Droin's `example_DA_study` framework used
for the IPAC'24 beam-beam DA scans, updated for the HL-LHC v1.9 optics and
the current xsuite (`xt.load` of an xsuite JSON environment instead of
MAD-X + xmask conversion). The README is a placeholder; everything below was
read from the code.

## 1. Layout

```text
DA_study_HL19/
├── requirements.txt            numpy psutil pyyaml xsuite xmask (+ tree_maker from github.com/xsuite/tree_maker, ruamel.yaml, pandas, pyarrow)
├── source_python.sh            activates .venv/ (or a miniforge inside the DA-study docker image)
├── external_dependencies/lumilocal.py   luminosity / pile-up / IP1-5 levelling helpers (copied into gen-2 jobs)
└── studies/
    ├── scripts/
    │   ├── config_collider.yaml         the base collider configuration (HL-LHC v1.9, see §3)
    │   ├── config_sim.yaml              tree_maker "generations": where jobs run, flavours, files to copy/return
    │   ├── 1_create_study_tune_scan.py  builds the job tree of a (Qx, Qy) scan on disk  -> ../scans/<study>/
    │   ├── 1_create_study_oct_scan.py   same for a (Qx, I_oct) scan along the diagonal
    │   ├── generate_run_file.py         writes each node's run.sh (unpacks the Python env tarball, runs the job)
    │   ├── 2_run_jobs.py                submits generation 1 then 2 to local PC / HTCondor / Slurm, tracks job ids
    │   ├── 3_postprocess.py             collects output_particles.parquet of every node -> da.parquet
    │   └── gen_study_functions/compute_bunch_schedule.py   worst / best bunch of a filling scheme (long-range count)
    ├── template_jobs/
    │   ├── 1_build_distr_and_collider/  gen 1: particle distribution + base collider (1_build_distr_and_collider.py, config.yaml)
    │   └── 2_configure_and_track/       gen 2: configure + track (2_configure_and_track.py, gen_config_orbit_correction.py, lumilocal.py, config.yaml)
    ├── filling_scheme/*.json            bunch patterns (beam1/beam2 boolean arrays of 3564 slots)
    ├── analysis/                        analysis_functions.py (heat-map plotting), notebook analysis_tune_scan_HL19_TEST.ipynb
    ├── scans/                           (git-ignored) one folder per study with the job tree, tree_maker.json, da.parquet
    └── submission_files/                (git-ignored) generated .sub files
```

## 2. Data flow

```text
1_create_study_*.py ──► studies/scans/<study>/tree_maker.json + folders
                         base_collider/                      (generation 1 node)
                            config.yaml, run.sh, 1_build_distr_and_collider.py
                            xtrack_0000/ … xtrack_NNNN/      (generation 2 nodes, one per (chunk, scan point))
                               config.yaml, run.sh, 2_configure_and_track.py, gen_config_orbit_correction.py, lumilocal.py
2_run_jobs.py (gen 1) ──► base_collider/: particles/00..NN.parquet, collider.json.zip (collider + closed-orbit reference), config_gen1.yaml
2_run_jobs.py (gen 2) ──► xtrack_XXXX/: output_particles.parquet, config_final.yaml, output_python.txt, error_python.txt
3_postprocess.py      ──► studies/scans/<study>/da.parquet   (one row per working point: minimum lost amplitude)
analysis notebook     ──► heat map DA(Qx, Qy) with the 6 sigma contour (the IPAC'24 figures)
```

`tree_maker` (github.com/xsuite/tree_maker) is the bookkeeping layer: the tree
is a nested dictionary of node parameters; `root.make_folders(generate_run)`
materialises it; nodes are tagged `started` / `completed` in their
`tree_maker.log`, and `2_run_jobs.py` resubmits only nodes not tagged
`completed` (plus `resubmit_missing_outputs` for nodes without
`output_particles.parquet`). Resuming after failures is "run `2_run_jobs.py`
again".

## 3. Generation 1: particle distribution and base collider

`1_build_distr_and_collider.py` (runs on HTCondor `espresso`, 20 min):

1. **Particle distribution.** Polar grid in normalised (x, y) amplitude:
   radii `np.linspace(r_min, r_max, n_r, endpoint=False)` with
   `r_min = 4`, `r_max = 8` sigma, `n_r = 2*16*(r_max - r_min) = 128`; angles
   `np.linspace(0, 90, n_angles + 2)[1:-1]` with `n_angles = 5`
   (15°, 30°, 45°, 60°, 75°). The 640 particles are split into
   `n_split = 5` parquet chunks of 128 (`particles/00.parquet`, …), one
   tracking job per chunk. (The template config uses `r_min 2, r_max 10,
   n_r 256, n_split 15`; the scan scripts override it.)
2. **Collider.** `xt.load(lattice_file)` with
   `lattice_file = /afs/cern.ch/eng/acc-models/lhc/hl19/xsuite/lhc_thin.json`
   (the thin HL-LHC v1.9 environment with both beams, from acc-models), then
   `lhc.vars.load(optics_file)` with the strengths file of the cycle step
   (e.g. `cycle_round_v0/levelling/levelling_A19cmC19cmA10mL150cm_11.madx`,
   i.e. beta* 19 cm in IP1/5, levelling optics). Reference particles at
   `p0c = 6.8e12` eV (the config says 6.8 TeV; the IPAC'24 study used 7 TeV).
3. **Knobs.** `new_knobs`: octupole current knobs
   `kof/kod.* = kmax_mo/imax_mo * i_oct_b{1,2} / brho0`, experiment magnets
   normalised to 7 TeV, `on_corr_co` correction term added to every
   `acb*` orbit corrector. `apply_multipolar_errors` points to WISE error
   tables (arc, triplet/D1, D2 of IR1/5, orders 0–15) in a private work area;
   the linear error knobs are zero in `knob_settings`.
4. Both beams cycled to IP3. **Beam-beam lenses installed** (inactive) with
   `lhc.install_beambeam_interactions(clockwise_line='b1', anticlockwise_line='b2',
   ip_names=['ip1','ip2','ip5','ip8'], delay_at_ips_slots=[0, 891, 0, 2670],
   num_long_range_encounters_per_side={ip1: 25, ip2: 20, ip5: 25, ip8: 20},
   num_slices_head_on=11, harmonic_number=35640, bunch_spacing_buckets=10,
   sigmaz=0.0761)`: 11 head-on slices and 2x25 (2x20) long-range lenses per IP,
   so about 200 beam-beam elements per beam.
5. Closed-orbit reference model (`xmask.lhc.build_closed_orbit_reference`)
   saved alongside; both dumped to `collider.json.zip`.

## 4. Generation 2: configure and track one chunk

`2_configure_and_track.py` (HTCondor `testmatch` = 3 days, `request_CPUs = 4`,
`xo.ContextCpu(omp_num_threads=4)`; `context: cupy` and `request_GPUs = 1`
are supported by the submission code but not used in the configs):

1. Load `collider.json.zip`, build trackers, set every `knob_settings` entry
   (crossing angles `on_x1hs = on_x5vs = 250` µrad, `on_x2v = -170`,
   `on_x8v = 170` µrad, separations, `on_disp = 1`, crab cavities
   `on_crab1 = on_crab5 = -190` µrad, RF 16 MV, octupoles `i_oct = -60` A in
   the base config, experiment magnets on).
2. **Tune, chromaticity, coupling matching** with `xmask.machine_tuning`
   (closed-orbit correction against the reference model, linear coupling
   corrected to zero, then `qx = 62.31`, `qy = 60.32`, `dqx = dqy = 5` with
   knobs `dqx.b1_op`, `dqy.b1_op`, `dqpx.b1_op`, `dqpy.b1_op`, `cmrs/cmis.b1_op`;
   tolerances 1e-4 in tune, 0.05 in chroma, 2e-4 in |C-|).
3. **Luminosity levelling.** IP1/5: bunch intensity varied to reach
   `luminosity = 1e35 cm^-2 s^-1` under `max_intensity = 2.3e11` and
   `max_PU = 150` (`lumilocal.luminosity_leveling_ip1_5`); IP2: separation
   knob for 5 sigma; IP8: separation for `2e33` (`xmask.lhc.luminosity_leveling`).
   Number of colliding bunches per IP from the filling scheme. Tunes and
   chromaticities rematched afterwards.
4. **Linear coupling** `delta_cmr = 1e-3` added (`cmrs.b1_op += 0.001`),
   tunes rematched without coupling correction; assertions on Q, Q', |C-|.
5. **Beam-beam configured** (`configure_beambeam_interactions(num_particles,
   nemitt_x = nemitt_y = 2.5e-6)`) and masked with the filling pattern for the
   selected bunch (`i_bunch_b1 = i_bunch_b2 = 150` in the base config; the
   scan scripts can pick the worst bunch with `get_worst_bunch`).
6. Final twiss, luminosity and pile-up with and without beam-beam recorded in
   the config (`config_final.yaml`).
7. **Tracking.** `build_particles(x_norm, y_norm, delta = 27e-5, nemitt)` at
   `zeta = 0`, `optimize_for_tracking()`, `line.track(particles,
   num_turns = n_turns)` with `n_turns = 1e6` in the scan scripts (1000 in
   the template config). Output: `output_particles.parquet` with the final
   state of each particle (`state`, `at_turn`, coordinates, amplitude, angle)
   and both configurations as metadata.

## 5. Scans and post-processing

- **Tune scan** (`1_create_study_tune_scan.py`): `Qx in 62.305..62.329`,
  `Qy in 60.305..60.329`, step 0.001 (25 x 25 = 625 grid points), keeping the upper triangle
  `Qy >= Qx - 2 + 0.0039` (tune split >= 5e-3 needed against coupling-driven
  instabilities): 231 working points x 5 chunks = 1,155 tracking
  jobs of 128 particles x 1e6 turns.
- **Octupole scan** (`1_create_study_oct_scan.py`): 16 `Qx` values x 50
  currents in [-600, 600] A along `Qy = Qx - 2 + 0.005`: 800 points x 5
  chunks = 4,000 jobs.
- **DA read-out** (`3_postprocess.py`): all lost particles (`state != 1`) of
  a working point are grouped and the **minimum** of their normalised
  amplitude is taken: DA = smallest lost amplitude over all angles and
  chunks, a lower bound at the 1/32 sigma radial step. Survivors do not enter
  except by their absence; a point with no loss gives NaN, filled with 8 in
  the notebook. Per-angle DA and the DA-vs-turns curve are not kept, but
  `output_particles.parquet` has `at_turn` for every lost particle, so both
  could be recovered.
- **Plot** (`analysis_functions.plot_heatmap`): imshow of DA(Qx, Qy) with
  Gaussian-smoothed contours, a green contour at the 6 sigma target, numbers
  in the cells, title from the configuration (energy, beta*, intensity,
  luminosity, pile-up, crab angle). These are the IPAC'24 figures.

## 6. Submission to HTCondor (`2_run_jobs.py`)

One submit file per generation (`studies/submission_files/<gen>_generation.sub`)
with a common head and one `initialdir/executable/queue` block per node:

```ini
error  = error.txt
output = output.txt
log    = log.txt
transfer_input_files = root://eosuser.cern.ch//eos/user/<u>/envs/DA19.tar.gz, <files_to_copy_node…>, tree_maker.json, tree_maker.log
transfer_output_files = output_python.txt, error_python.txt, tree_maker.json, tree_maker.log, config_final.yaml, output_particles.parquet
+AccountingGroup = "group_u_ATS.all"
initialdir = <abs path of node on AFS>
executable = <abs path>/run.sh
request_GPUs = 0
request_CPUs = 4
+JobFlavour  = "testmatch"
queue
```

Each `run.sh` strips the environment, untars the Python venv shipped from
EOS (`DA19.tar.gz`, transferred by the xrootd plugin), unzips
`collider.json.zip`, runs the job script with that Python and copies the
results back to the node folder on AFS. Job ids are kept in `id_job.yaml`
to tell running / queued / completed nodes apart; `condor_q` output is
parsed for the status. Nothing is written to EOS by the jobs themselves; the
tree with all outputs lives on AFS (hence the `.zip` of the collider and
`transfer_output_files` kept short).

## 7. What to reuse, what to change for the ML study

Reuse as is: the collider build (gen 1), the configure step up to tracking
(gen 2 steps 1–6), the filling schemes, the bunch-schedule helper, the
heat-map plotting, the tune-scan geometry (upper triangle, 0.001 step).

Change for our purpose (see `parameter_space_proposal.md` and `../hl-lhc-ml`):

- Keep per-particle **loss turns** and the **DA(N) curve** (the pipeline
  needs survival labels up to 1e6, not only the final state).
- Add a **short feature run** (1e4 turns) with the chaos indicators
  (`xtrack.chaos`), orbit statistics and frequency analysis in normalised
  coordinates (`metric_from_twiss`, closed orbit from twiss), for the same
  initial conditions, and record map-level features (tunes, chromaticity,
  coupling, octupole current, beam-beam parameter, crossing angles,
  intensity after levelling).
- Denser **angles** (the IPAC'24 scans use 5; the Hénon study used 22) and a
  radial band around the coarse edge instead of a fixed 4–8 sigma grid,
  because the ML target is the whole survival profile.
- Configure once per working point and **cache the configured collider**
  (gen 2 steps 1–6 take minutes of matching per job and are repeated for each
  of the 5 chunks today).
- Replace AFS-resident trees by EOS staging with the xrootd plugin, DAGMan for
  dependencies and one log file per cluster (CERN batch recommendations).
