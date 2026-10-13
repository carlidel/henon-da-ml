"""Load the offline HL-LHC v1.5 collider shipped with xtrack's test data,
inspect it (lines, element census, knobs, twiss) and time plain tracking.

Usage (inside ~/.venvs/hllhc):
    python hllhc_study/scripts/01_inspect_hllhc15_collider.py [n_particles] [n_turns]

Writes hllhc_study/outputs/01_inspect.json with the numbers quoted in
docs/hllhc_extension/hllhc_tracking_experiments.md.
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import xobjects as xo
import xtrack as xt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
XTRACK_DIR = os.environ.get('XTRACK_DIR', os.path.join(ROOT, '..', 'xtrack'))
COLLIDER = os.path.join(XTRACK_DIR, 'test_data', 'hllhc15_collider',
                        'collider_00_from_mad.json')
OUT = os.path.join(ROOT, 'hllhc_study', 'outputs', '01_inspect.json')

n_part = int(sys.argv[1]) if len(sys.argv) > 1 else 128
n_turns = int(sys.argv[2]) if len(sys.argv) > 2 else 20

report = {'collider': COLLIDER, 'n_particles': n_part, 'n_turns': n_turns}

t0 = time.time()
collider = xt.load(COLLIDER)
report['load_s'] = time.time() - t0
print(f'loaded {type(collider).__name__} in {report["load_s"]:.1f} s')
line_names = list(collider.lines.keys())
report['lines'] = line_names
print('lines:', line_names)

line = collider['lhcb1']
tt = line.get_table()
census = Counter(tt.element_type)
report['n_elements'] = len(line.element_names)
report['element_census'] = dict(census.most_common())
print('elements:', report['n_elements'])
for k, v in census.most_common(40):
    print(f'  {k:40s} {v}')

knobs = ['on_x1', 'on_x5', 'on_x2', 'on_x8', 'on_sep1', 'on_sep5', 'on_sep2',
         'on_sep8', 'on_crab1', 'on_crab5', 'on_disp', 'on_alice', 'on_lhcb',
         'i_oct_b1', 'i_oct_b2', 'vrf400', 'lagrf400.b1', 'beambeam_scale',
         'dqx.b1', 'dqy.b1', 'dqpx.b1', 'dqpy.b1', 'c_minus_re_b1',
         'c_minus_im_b1', 'kqtf.b1', 'kqtd.b1', 'ksf.b1', 'ksd.b1']
report['knobs'] = {}
for k in knobs:
    if k in collider.vars:
        report['knobs'][k] = float(collider.vars[k]._value)
print('knobs:', report['knobs'])

ctx1 = xo.ContextCpu(omp_num_threads=1)
t0 = time.time()
line.build_tracker(_context=ctx1)
report['build_tracker_serial_s'] = time.time() - t0
print(f'tracker built (serial) in {report["build_tracker_serial_s"]:.1f} s')

t0 = time.time()
try:
    tw = line.twiss(method='6d')
    report['twiss_method'] = '6d'
except Exception as e:  # noqa: BLE001
    print('6d twiss failed:', repr(e)[:200])
    tw = line.twiss(method='4d')
    report['twiss_method'] = '4d'
report['twiss_s'] = time.time() - t0
report['twiss'] = dict(qx=float(tw.qx), qy=float(tw.qy), dqx=float(tw.dqx),
                       dqy=float(tw.dqy), c_minus=float(tw.c_minus),
                       qs=float(getattr(tw, 'qs', np.nan)),
                       betx_ip1=float(tw['betx', 'ip1']),
                       bety_ip1=float(tw['bety', 'ip1']),
                       betx_ip5=float(tw['betx', 'ip5']),
                       bety_ip5=float(tw['bety', 'ip5']),
                       circumference=float(tw.circumference))
print('twiss:', report['twiss'])

nemitt = 2.5e-6
rng = np.random.default_rng(0)
r = rng.uniform(4, 8, n_part)
th = rng.uniform(0.05, np.pi / 2 - 0.05, n_part)
kw = dict(x_norm=r * np.cos(th), y_norm=r * np.sin(th), delta=27e-5,
          nemitt_x=nemitt, nemitt_y=nemitt)


def time_tracking(ln, ctx, label, optimise=False):
    ln.discard_tracker()
    ln.build_tracker(_context=ctx)
    if optimise:
        ln.optimize_for_tracking()
    p = ln.build_particles(_context=ctx, **kw)
    ln.track(p, num_turns=2)            # warm-up
    t0 = time.time()
    ln.track(p, num_turns=n_turns)
    dt = time.time() - t0
    alive = int(ctx.nparray_from_context_array(p.state).sum())
    us = dt / (n_part * n_turns) * 1e6
    print(f'{label}: {dt:.2f} s for {n_part} x {n_turns} turns -> '
          f'{us:.1f} us per particle-turn ({alive} alive)')
    return dict(seconds=dt, us_per_particle_turn=us, alive=alive)


report['timing'] = {}
report['timing']['serial'] = time_tracking(line, ctx1, 'serial, as loaded')
t0 = time.time()
report['timing']['serial_optimised'] = time_tracking(
    line, ctx1, 'serial, optimize_for_tracking', optimise=True)
report['n_elements_optimised'] = len(line.element_names)
print('elements after optimize_for_tracking:', report['n_elements_optimised'])
line.discard_tracker()
line = collider['lhcb1']  # the optimised line is a copy-free modification; reload
collider = xt.load(COLLIDER)
line = collider['lhcb1']
ctx4 = xo.ContextCpu(omp_num_threads=4)
report['timing']['omp4_optimised'] = time_tracking(
    line, ctx4, 'OpenMP 4 threads, optimize_for_tracking', optimise=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as f:
    json.dump(report, f, indent=1)
print('written', OUT)
