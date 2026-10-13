"""Time plain tracking of the configured HL-LHC v1.5 collider (with beam-beam
lenses) on the GPU for several particle counts, and compare with one CPU core.

Usage (inside ~/.venvs/hllhc, from the repo root, after script 02):
    python hllhc_study/scripts/03_gpu_timing.py [n_turns]

Writes hllhc_study/outputs/03_gpu_timing.json.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import xobjects as xo
import xtrack as xt

warnings.filterwarnings('ignore', category=FutureWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUTDIR = os.path.join(ROOT, 'hllhc_study', 'outputs')
SAVED = os.path.join(OUTDIR, 'hllhc15_collision_bb.json')
OUT = os.path.join(OUTDIR, '03_gpu_timing.json')
n_turns = int(sys.argv[1]) if len(sys.argv) > 1 else 20
NEMITT = 2.5e-6

collider = xt.load(SAVED)
line = collider['lhcb1']
report = {'collider': SAVED, 'n_turns': n_turns, 'gpu': {}, 'cpu': {}}


def particles_for(ln, ctx, n):
    rng = np.random.default_rng(0)
    r = rng.uniform(4, 8, n)
    th = rng.uniform(0.05, np.pi / 2 - 0.05, n)
    return ln.build_particles(_context=ctx, x_norm=r * np.cos(th),
                              y_norm=r * np.sin(th), delta=27e-5,
                              nemitt_x=NEMITT, nemitt_y=NEMITT)


def run(ctx, counts, store, label):
    ln = collider['lhcb1'].copy()
    ln.particle_ref = collider['lhcb1'].particle_ref.copy()
    t0 = time.time()
    ln.build_tracker(_context=ctx)
    store['build_tracker_s'] = time.time() - t0
    # particles must be built before optimize_for_tracking (needs twiss)
    parts = {n: particles_for(ln, ctx, n) for n in counts}
    ln.optimize_for_tracking()
    for n in counts:
        p = parts[n]
        ln.track(p, num_turns=2)
        if hasattr(ctx, 'synchronize'):
            ctx.synchronize()
        t0 = time.time()
        ln.track(p, num_turns=n_turns)
        if hasattr(ctx, 'synchronize'):
            ctx.synchronize()
        dt = time.time() - t0
        us = dt / (n * n_turns) * 1e6
        rate = n * n_turns / dt
        store[str(n)] = dict(seconds=dt, us_per_particle_turn=us,
                             particle_turns_per_s=rate)
        print(f'{label} n={n}: {dt:.2f} s, {us:.2f} us/particle-turn, '
              f'{rate:.3g} particle-turns/s')


try:
    import cupy  # noqa: F401
    ctx_gpu = xo.ContextCupy()
    report['gpu_name'] = cupy.cuda.runtime.getDeviceProperties(0)['name'].decode()
    run(ctx_gpu, [128, 512, 2048, 8192, 32768], report['gpu'], 'GPU')
except Exception as e:  # noqa: BLE001
    report['gpu']['error'] = repr(e)[:400]
    print('GPU timing failed:', repr(e)[:400])

run(xo.ContextCpu(omp_num_threads=1), [128, 512], report['cpu'], 'CPU 1 thread')

with open(OUT, 'w') as f:
    json.dump(report, f, indent=1)
print('written', OUT)
