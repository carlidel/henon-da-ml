"""Compose a collision-like HL-LHC v1.5 configuration from the offline
collider, install and configure beam-beam lenses, time plain tracking with
and without them, and run a very short chaos-indicator pass (FLI, SALI, FMA)
with the chaos-indicators xtrack.

Usage (inside ~/.venvs/hllhc, from the repo root):
    XTRACK_DIR=../xtrack python hllhc_study/scripts/02_configure_bb_time_fli.py [n_particles] [n_turns]

Writes hllhc_study/outputs/02_configure_bb_time_fli.json and saves the
configured collider to hllhc_study/outputs/hllhc15_collision_bb.json for
later scripts.
"""
import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
import xobjects as xo
import xtrack as xt

warnings.filterwarnings('ignore', category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
XTRACK_DIR = os.environ.get('XTRACK_DIR', os.path.join(ROOT, '..', 'xtrack'))
COLLIDER = os.path.join(XTRACK_DIR, 'test_data', 'hllhc15_collider',
                        'collider_00_from_mad.json')
OUTDIR = os.path.join(ROOT, 'hllhc_study', 'outputs')
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, '02_configure_bb_time_fli.json')
SAVED = os.path.join(OUTDIR, 'hllhc15_collision_bb.json')

n_part = int(sys.argv[1]) if len(sys.argv) > 1 else 128
n_turns = int(sys.argv[2]) if len(sys.argv) > 2 else 20
report = {'collider': COLLIDER, 'n_particles': n_part, 'n_turns': n_turns}

# Collision knobs: HL-LHC v1.5 naming (xmask hllhc15 collision example);
# values as in the DA_study_HL19 template config where the knob exists.
KNOBS = {
    'vrf400': 16.0, 'lagrf400.b1': 0.5, 'lagrf400.b2': 0.0,
    'on_x1': 250.0, 'on_sep1': 0.0, 'on_x5': 250.0, 'on_sep5': 0.0,
    'on_x2': -170.0, 'on_sep2': 0.138, 'on_x8': -250.0, 'on_sep8': -0.043,
    'on_disp': 1.0, 'on_crab1': -190.0, 'on_crab5': -190.0,
    'on_alice_normalized': 1.0, 'on_lhcb_normalized': 1.0,
    'i_oct_b1': -235.0, 'i_oct_b2': -235.0,
}
BB = dict(ip_names=['ip1', 'ip2', 'ip5', 'ip8'],
          delay_at_ips_slots=[0, 891, 0, 2670],
          num_long_range_encounters_per_side={'ip1': 25, 'ip2': 20,
                                              'ip5': 25, 'ip8': 20},
          num_slices_head_on=11, harmonic_number=35640,
          bunch_spacing_buckets=10, sigmaz=0.076)
NUM_PARTICLES = 2.2e11
NEMITT = 2.5e-6

t0 = time.time()
collider = xt.load(COLLIDER)
report['load_s'] = time.time() - t0
set_knobs = {}
for k, v in KNOBS.items():
    if k in collider.vars:
        collider.vars[k] = v
        set_knobs[k] = v
    else:
        print('knob not in collider:', k)
report['knobs_set'] = set_knobs

for ln in ('lhcb1', 'lhcb2'):
    collider[ln].build_tracker(_context=xo.ContextCpu(omp_num_threads=1))

tw0 = {}
for ln in ('lhcb1', 'lhcb2'):
    tw = collider[ln].twiss(method='6d')
    tw0[ln] = dict(qx=float(tw.qx), qy=float(tw.qy), dqx=float(tw.dqx),
                   dqy=float(tw.dqy), qs=float(tw.qs), c_minus=float(tw.c_minus),
                   betx_ip1=float(tw['betx', 'ip1']), bety_ip1=float(tw['bety', 'ip1']),
                   px_ip1=float(tw['px', 'ip1']), py_ip5=float(tw['py', 'ip5']),
                   x_ip8=float(tw['x', 'ip8']))
    print(ln, 'twiss 6d before bb:', tw0[ln])
report['twiss_before_bb'] = tw0

# ---------------------------------------------------------------- timing helper
rng = np.random.default_rng(0)
r = rng.uniform(4, 8, n_part)
th = rng.uniform(0.05, np.pi / 2 - 0.05, n_part)
KW = dict(x_norm=r * np.cos(th), y_norm=r * np.sin(th), delta=27e-5,
          nemitt_x=NEMITT, nemitt_y=NEMITT)


def time_tracking(line, ctx, label, optimise):
    line.discard_tracker()
    line.build_tracker(_context=ctx)
    p = line.build_particles(_context=ctx, **KW)
    if optimise:
        line.optimize_for_tracking()
    line.track(p, num_turns=2)
    t1 = time.time()
    line.track(p, num_turns=n_turns)
    dt = time.time() - t1
    alive = int((ctx.nparray_from_context_array(p.state) > 0).sum())
    us = dt / (n_part * n_turns) * 1e6
    print(f'{label}: {dt:.2f} s, {us:.1f} us per particle-turn, '
          f'{len(line.element_names)} elements, {alive} alive')
    return dict(seconds=dt, us_per_particle_turn=us, alive=alive,
                n_elements=len(line.element_names))


report['timing'] = {}
line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
report['timing']['no_bb_serial'] = time_tracking(
    line, xo.ContextCpu(omp_num_threads=1), 'no bb, serial, as loaded', False)
line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
report['timing']['no_bb_serial_opt'] = time_tracking(
    line, xo.ContextCpu(omp_num_threads=1), 'no bb, serial, optimised', True)
line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
report['timing']['no_bb_omp4_opt'] = time_tracking(
    line, xo.ContextCpu(omp_num_threads=4), 'no bb, omp 4, optimised', True)
del line

# ------------------------------------------------------------ beam-beam lenses
t0 = time.time()
collider.xfields.install_beambeam_interactions(
    clockwise_line='lhcb1', anticlockwise_line='lhcb2', **BB)
report['install_bb_s'] = time.time() - t0
for ln in ('lhcb1', 'lhcb2'):
    collider[ln].build_tracker(_context=xo.ContextCpu(omp_num_threads=1))
t0 = time.time()
collider.xfields.configure_beambeam_interactions(
    num_particles=NUM_PARTICLES, nemitt_x=NEMITT, nemitt_y=NEMITT)
report['configure_bb_s'] = time.time() - t0
print(f'bb installed in {report["install_bb_s"]:.1f} s, configured in '
      f'{report["configure_bb_s"]:.1f} s')
census = Counter(collider['lhcb1'].get_table().element_type)
report['element_census_bb'] = dict(census.most_common())
print({k: v for k, v in census.items() if 'Beam' in k})

tw = collider['lhcb1'].twiss(method='6d')
report['twiss_with_bb'] = dict(qx=float(tw.qx), qy=float(tw.qy), dqx=float(tw.dqx),
                               dqy=float(tw.dqy), qs=float(tw.qs))
print('lhcb1 twiss with bb:', report['twiss_with_bb'])
report['bb_tune_shift'] = dict(dqx=report['twiss_with_bb']['qx'] - tw0['lhcb1']['qx'],
                               dqy=report['twiss_with_bb']['qy'] - tw0['lhcb1']['qy'])

collider.to_json(SAVED)
report['saved_collider'] = SAVED

line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
report['timing']['bb_serial_opt'] = time_tracking(
    line, xo.ContextCpu(omp_num_threads=1), 'bb, serial, optimised', True)
line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
report['timing']['bb_omp4_opt'] = time_tracking(
    line, xo.ContextCpu(omp_num_threads=4), 'bb, omp 4, optimised', True)

# -------------------------------------------------- chaos indicators, few turns
ctx = xo.ContextCpu(omp_num_threads=4)
line = collider['lhcb1'].copy()
line.particle_ref = collider['lhcb1'].particle_ref.copy()
line.build_tracker(_context=ctx)
tw = line.twiss(method='6d')
metric6 = xt.chaos.metric_from_twiss(tw, dim=6, at=0)
metric4 = xt.chaos.metric_from_twiss(tw, dim=4, at=0)
co4 = np.array([tw.x[0], tw.px[0], tw.y[0], tw.py[0]])
n_ind = min(n_part, 64)
p = line.build_particles(_context=ctx, x_norm=KW['x_norm'][:n_ind],
                         y_norm=KW['y_norm'][:n_ind], delta=27e-5,
                         nemitt_x=NEMITT, nemitt_y=NEMITT)
line.optimize_for_tracking()
fli_turns = max(20, n_turns)
report['indicators'] = {'n_particles': n_ind, 'num_turns': fli_turns}
for dim, metric in ((6, metric6), (4, metric4)):
    t0 = time.time()
    try:
        res = xt.chaos.compute_tangent_indicators(
            line, p, num_turns=fli_turns, sample_turns=[fli_turns // 2, fli_turns],
            n_ghosts=2, displacement=1e-8, renorm_every=5, metric=metric, dim=dim)
        dt = time.time() - t0
        ok = np.isfinite(res.fli[-1])
        report['indicators'][f'tangent_dim{dim}'] = dict(
            seconds=dt, valid=int(ok.sum()),
            fli_median=float(np.nanmedian(res.fli[-1])),
            fli_min=float(np.nanmin(res.fli[-1])), fli_max=float(np.nanmax(res.fli[-1])),
            sali_median=float(np.nanmedian(res.sali[-1])),
            lyap_median=float(np.nanmedian(res.lyapunov[-1])))
        print(f'tangent dim={dim}: {dt:.1f} s; FLI median {np.nanmedian(res.fli[-1]):.3f} '
              f'[{np.nanmin(res.fli[-1]):.3f}, {np.nanmax(res.fli[-1]):.3f}], '
              f'SALI median {np.nanmedian(res.sali[-1]):.2e}, valid {ok.sum()}/{n_ind}')
    except Exception as e:  # noqa: BLE001
        report['indicators'][f'tangent_dim{dim}'] = dict(error=repr(e)[:300])
        print(f'tangent dim={dim} failed:', repr(e)[:300])

t0 = time.time()
try:
    window = max(10, fli_turns // 2)
    res = xt.chaos.compute_fma(line, p, window=window, metric=metric4,
                               closed_orbit=co4, method='birkhoff')
    dt = time.time() - t0
    report['indicators']['fma'] = dict(
        seconds=dt, window=window, qx_median=float(np.nanmedian(res.qx)),
        qy_median=float(np.nanmedian(res.qy)),
        diffusion_median=float(np.nanmedian(res.tune_diffusion)),
        valid=int(np.sum(res.fma_valid)))
    print(f'fma: {dt:.1f} s; qx median {np.nanmedian(res.qx):.5f}, qy median '
          f'{np.nanmedian(res.qy):.5f}, diffusion median {np.nanmedian(res.tune_diffusion):.2f}')
except Exception as e:  # noqa: BLE001
    report['indicators']['fma'] = dict(error=repr(e)[:300])
    print('fma failed:', repr(e)[:300])

t0 = time.time()
try:
    res = xt.chaos.compute_indicators(
        line, p, num_turns=fli_turns, sample_turns=[fli_turns],
        indicators=('fli', 'sali', 'fma'), n_ghosts=2, displacement=1e-8,
        renorm_every=5, metric=metric4, dim=4, fma_window=fli_turns // 2,
        closed_orbit=co4)
    dt = time.time() - t0
    report['indicators']['compute_indicators_fli_sali_fma'] = dict(seconds=dt)
    print(f'compute_indicators(fli, sali, fma): {dt:.1f} s')
except Exception as e:  # noqa: BLE001
    report['indicators']['compute_indicators_fli_sali_fma'] = dict(error=repr(e)[:300])
    print('compute_indicators failed:', repr(e)[:300])

with open(OUT, 'w') as f:
    json.dump(report, f, indent=1)
print('written', OUT)
