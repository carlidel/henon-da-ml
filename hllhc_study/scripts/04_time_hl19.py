"""Unit cost of the HL-LHC v1.9 lattice: time plain tracking of the configured
beam-1 line produced by `hllhcml job configure` (preset hllhc_v19_laptop),
with the beam-beam lenses on and off, one core and 4 OpenMP threads, plus a
20-turn chaos-indicator pass.

Usage (inside ~/.venvs/hllhc, from the henon-da-ml root, after the configure
job of ../hl-lhc-ml has run):
    XTRACK_DIR=../xtrack python hllhc_study/scripts/04_time_hl19.py [n_particles] [n_turns]
"""
import json
import os
import sys
import time
import warnings
import zipfile
from collections import Counter

import numpy as np
import xobjects as xo
import xtrack as xt

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("XSUITE_ALLOW_KERNEL_COMPILATION", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ZIP = os.path.join(ROOT, "..", "hl-lhc-ml", "results", "hllhc_v19_laptop", "configured", "H00000.json.zip")
OUTDIR = os.path.join(ROOT, "hllhc_study", "outputs")
OUT = os.path.join(OUTDIR, "04_time_hl19.json")
n_part = int(sys.argv[1]) if len(sys.argv) > 1 else 128
n_turns = int(sys.argv[2]) if len(sys.argv) > 2 else 20
NEMITT = 2.5e-6

with zipfile.ZipFile(ZIP) as z:
    z.extractall(os.path.join(OUTDIR, "hl19_configured"))
path = os.path.join(OUTDIR, "hl19_configured", "configured.json")
report = {"line": ZIP, "n_particles": n_part, "n_turns": n_turns, "timing": {}}

rng = np.random.default_rng(0)
r = rng.uniform(4, 8, n_part)
th = rng.uniform(0.05, np.pi / 2 - 0.05, n_part)
KW = dict(x_norm=r * np.cos(th), y_norm=r * np.sin(th), delta=27e-5, nemitt_x=NEMITT, nemitt_y=NEMITT)


def load_line():
    line = xt.load(path)
    return line


def set_bb(line, on: bool):
    """Switch the beam-beam lenses on/off through their scale_strength (the element
    types come from the table: ``line[name]`` returns a View in an environment)."""
    tt = line.get_table()
    names = [nm for nm, ty in zip(tt.name, tt.element_type) if str(ty).startswith("BeamBeamBiGaussian")]
    for nm in names:
        line[nm].scale_strength = 1.0 if on else 0.0
    return len(names)


def time_tracking(label, ctx, bb_on, optimise=True):
    line = load_line()
    n_bb = set_bb(line, bb_on)
    line.build_tracker(_context=ctx)
    p = line.build_particles(_context=ctx, **KW)
    if optimise:
        line.optimize_for_tracking(verbose=False)
    line.track(p, num_turns=2)
    t0 = time.time()
    line.track(p, num_turns=n_turns)
    dt = time.time() - t0
    alive = int((ctx.nparray_from_context_array(p.state) > 0).sum())
    us = dt / (n_part * n_turns) * 1e6
    print(f"{label}: {us:.1f} us per particle-turn ({len(line.element_names)} elements, "
          f"{n_bb} bb lenses, {alive} alive)")
    report["timing"][label] = dict(us_per_particle_turn=us, seconds=dt, n_elements=len(line.element_names),
                                   n_bb=n_bb, alive=alive)
    return line, p


line0 = load_line()
report["element_census"] = dict(Counter(line0.get_table().element_type).most_common())
print("elements:", len(line0.element_names), report["element_census"])
del line0

time_tracking("no_bb_serial_as_loaded", xo.ContextCpu(omp_num_threads=1), False, optimise=False)
time_tracking("no_bb_serial_opt", xo.ContextCpu(omp_num_threads=1), False)
time_tracking("bb_serial_opt", xo.ContextCpu(omp_num_threads=1), True)
time_tracking("bb_omp4_opt", xo.ContextCpu(omp_num_threads=4), True)

# chaos indicators, 20 turns, 64 particles, observation point from hllhcml
from hllhcml.features import normalisation  # noqa: E402

ctx = xo.ContextCpu(omp_num_threads=4)
line = load_line()
set_bb(line, True)
line.build_tracker(_context=ctx)
tw = line.twiss(method="6d")
metric4, co4, at = normalisation(tw)
print(f"observation point {tw.name[at]} (Dx={tw.dx[at]:.3f} m)")
n_ind = min(n_part, 64)
p = line.build_particles(_context=ctx, x_norm=KW["x_norm"][:n_ind], y_norm=KW["y_norm"][:n_ind],
                         delta=27e-5, nemitt_x=NEMITT, nemitt_y=NEMITT)
line.optimize_for_tracking(verbose=False)
t0 = time.time()
res = xt.chaos.compute_indicators(line, p, num_turns=n_turns, sample_turns=[n_turns],
                                  indicators=("fli", "sali", "fma"), n_ghosts=2, displacement=1e-8,
                                  renorm_every=5, metric=metric4, dim=4, fma_window=n_turns // 2,
                                  closed_orbit=co4)
dt = time.time() - t0
report["indicators"] = dict(seconds=dt, n_particles=n_ind, fli_median=float(np.nanmedian(res.fli[-1])),
                            sali_median=float(np.nanmedian(res.sali[-1])), qx_median=float(np.nanmedian(res.qx)),
                            qy_median=float(np.nanmedian(res.qy)), valid=int(np.sum(res.valid[-1])))
print(f"compute_indicators(fli, sali, fma) on {n_ind} particles x {n_turns} turns: {dt:.1f} s; "
      f"FLI median {np.nanmedian(res.fli[-1]):.3f}, qx median {np.nanmedian(res.qx):.5f}, "
      f"qy median {np.nanmedian(res.qy):.5f}, valid {np.sum(res.valid[-1])}")
with open(OUT, "w") as f:
    json.dump(report, f, indent=1)
print("written", OUT)
