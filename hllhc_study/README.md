# hllhc_study: HL-LHC lattice experiments (13 October 2026)

Working folder of the HL-LHC extension. Documents are in
`../docs/hllhc_extension/` (start with `PROGRESS.md`); the pipeline for the
batch system is the sibling repository `../../hl-lhc-ml`.

```text
hllhc_study/
├── DA_study_HL19/   clone of github.com/maxtopp-mugglestone/DA_study_HL19 (git-ignored; re-clone if missing)
├── scripts/
│   ├── 01_inspect_hllhc15_collider.py   load the offline v1.5 collider, census, knobs, twiss, plain-tracking timing
│   ├── 02_configure_bb_time_fli.py      collision knobs, beam-beam install/configure, timings, FLI/SALI/FMA smoke
│   └── 03_gpu_timing.py                 GPU timing (not run: owner's decision, laptop GPU not representative)
└── outputs/         (git-ignored) JSON results, logs, the configured collider hllhc15_collision_bb.json
```

Environment: `. ~/.venvs/hllhc/bin/activate; export XTRACK_DIR=$PWD/../xtrack`
(see `docs/hllhc_extension/PROGRESS.md`, "Conventions"). Each script takes a
few minutes; the first tracker build compiles the CPU kernels (about 25 s).
