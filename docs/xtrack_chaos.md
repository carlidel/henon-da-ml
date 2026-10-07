# xtrack chaos indicators: how to use them and what they cost

Oct 7, 2026 · @Carlo Emilio

`xtrack.chaos` computes FLI, Birkhoff-weighted FLI, SALI, GALI, REM and tune diffusion (FMA) with the per-orbit arithmetic in xobjects kernels. It is on branch `feature/chaos-indicators` of carlidel/xtrack ([draft PR #1](https://github.com/carlidel/xtrack/pull/1)). It is validated on CPU serial and OpenMP against a NumPy oracle of the Hénon map; CUDA and OpenCL have not been run yet.

## Quick start

One call returns every indicator, as NumPy arrays ordered by the input `particle_id`. The input particles are not modified.

```bash
pip install "xobjects==0.7.1" "xdeps==0.10.21" "xpart==0.23.22" nafflib matplotlib
pip install scipy tqdm requests "madng-tpsa>=0.3.1" "setuptools>=77"
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack && pip install -e xtrack --no-deps
```

```python
import numpy as np
import xobjects as xo
import xtrack as xt

context = xo.ContextCpu(omp_num_threads='auto')   # or xo.ContextCupy()

# 4D Henon map in normalised coordinates, tune monitor first, loss boundary last
x0, y0 = (g.ravel() for g in np.meshgrid(np.linspace(0.005, 0.5, 100),
                                          np.linspace(0.005, 0.5, 100)))
window = 999
line = xt.Line(elements=[
    xt.chaos.BirkhoffTuneMonitor(num_particles=len(x0), window=window),
    xt.Henonmap(omega_x=2 * np.pi * 0.168, omega_y=2 * np.pi * 0.201,
                multipole_coeffs=[2.0, 6.0 * 0.0], norm=True),   # [2, 6 mu]
    xt.LimitRect(min_x=-1, max_x=1, min_y=-1, max_y=1)])
line.build_tracker(_context=context)

res = xt.chaos.compute_indicators(
    line, xt.Particles(x=x0, y=y0, _context=context),
    num_turns=2000, sample_turns=[500, 2000],
    indicators=('fli', 'sali', 'gali', 'rem', 'fma'),
    n_ghosts=4, displacement=1e-8, fma_window=window)
```

| Output | Shape | Meaning |
| --- | --- | --- |
| `res.particle_id`, `res.sample_turns` | (N,), (S,) | Order of the rows; turns of the first axis |
| `res.valid`, `res.lost_at_turn` | (S, N), (N,) | Orbit (reference and ghosts) alive at each sample turn; earliest loss turn, -1 if none |
| `res.fli`, `res.lyapunov` | (S, N) | FLI and FLI / n |
| `res.fli_birkhoff` | (S, N) | Birkhoff-weighted FLI (Lyapunov estimate per turn) |
| `res.log_growth` | (S, N, G) | Accumulated log stretching of every ghost |
| `res.sali`, `res.gali[k]` | (S, N) | SALI; GALI of order k = 2..G |
| `res.rem`, `res.rem_turns` | (H, N), (H,) | Reversibility error at each horizon |
| `res.qx`, `res.qy`, `res.qx2`, `res.qy2` | (N,) | Tunes in the first and second FMA window |
| `res.tune_diffusion`, `res.fma_valid` | (N,) | log10 of the tune change between windows |

Orbits lost before a sample turn give NaN. JIT compilation is allowed automatically for the new classes, so no environment flag is needed.

## FLI, Birkhoff FLI, SALI and GALI

These four come from one run with ghost particles: each reference is tracked with `n_ghosts` copies displaced by `eps` along orthogonal directions of the metric. After every `renorm_every` turns a kernel measures each ghost's distance `r`, adds `log(r / eps)` and puts the ghost back at distance `eps` along the same direction (no orthogonalisation).

```python
res = xt.chaos.compute_tangent_indicators(
    line, particles, num_turns=10_000, sample_turns=[1000, 3000, 10_000],
    n_ghosts=4,          # 1 is enough for FLI alone; SALI needs 2, GALI_k needs k
    displacement=1e-8,   # eps, in the metric
    renorm_every=1,      # renormalisation period in turns
    metric=None,         # (dim, dim); identity = coordinates already normalised
    dim=4,               # 2: (x, px); 4: (x, px, y, py); 6: + (zeta, pzeta)
    alignment=True)      # compute SALI and GALI
```

| Indicator | Definition | Regular orbit | Chaotic orbit |
| --- | --- | --- | --- |
| FLI(n) | sum of log(r\_k / eps) of ghost 0 | grows like log n | grows like λ1 n |
| Lyapunov estimate | FLI / n | tends to 0 | tends to λ1 |
| Birkhoff FLI | sum of w\_k log(r\_k / eps), w\_k ∝ exp(-1 / (t(1-t))), t = k/(n+1), sum of w = 1 | tends to 0 faster than FLI/n | tends to λ1 |
| SALI | min(\|u0 + u1\|, \|u0 − u1\|) of the unit vectors | about constant | exp(−(λ1 − λ2) n) |
| GALI\_k | volume of the first k unit vectors (modified Gram–Schmidt) | 4D map: GALI\_2 constant, GALI\_3 ∝ n^−2, GALI\_4 ∝ n^−4 | GALI\_3 ∝ exp(−2λ1 n), GALI\_4 ∝ exp(−4λ1 n) |

- **eps.** Use `displacement=1e-8` in normalised units for coordinates of order 0.1–1, i.e. about 1e-8 times the amplitude. Larger values add an O(eps) nonlinearity error; smaller values add round-off \~1e-16 |z| / eps.
- **renorm\_every.** With exact tangent maps the FLI and the SALI/GALI directions do not depend on it. With ghosts the separation must stay small between renormalisations (eps · exp(λ1 · renorm\_every) ≪ |z|). The Birkhoff FLI then uses the chunk-averaged weight.
- **Losses.** An orbit becomes invalid as soon as its reference or any ghost is lost. Its outputs are NaN from then on, and `res.lost_at_turn` holds the earliest loss turn.
- **Layout.** Reference i has `particle_id = i` and its ghost g has `particle_id = N + i·G + g` (`parent_particle_id = i`). Kernels locate partners through an id→slot map, so CPU particle reordering does not matter.

## REM

REM(n) is the metric distance between the start and the point reached after n turns forward and then n turns with `backtrack=True`. It is driven by round-off: it stays at 1e-16–1e-12 for regular orbits and grows exponentially, up to the orbit size, for chaotic ones. Compare REM across machines by order of magnitude, never by value.

```python
res = xt.chaos.compute_rem(line, particles, rem_turns=[1000, 3000], metric=None, dim=4)
res.rem          # (2, N); NaN if the particle was lost in either direction
```

- The line must be backtrackable: every element has `has_backtrack = True` (`Henonmap`, `Multipole`, `Drift`, `Cavity`, `LimitRect` and slices are; `LineSegmentMap` is not).
- It must also be non-collective and have no time-dependent variables. Otherwise a `ValueError` names the offending element classes.
- One forward pass serves all horizons: a copy is taken and backtracked at each one.

## FMA (tune diffusion)

FMA measures the tunes in two consecutive windows and returns log10 of their change. The default method accumulates Birkhoff-weighted phase advances in a kernel, with O(1) memory per particle. The phase is θ = atan2(−p\_n, q\_n) of the normalised coordinates.

```python
window = 1000
monitor = xt.chaos.BirkhoffTuneMonitor(num_particles=N, window=window,
                                       start_turn=0, metric=None, closed_orbit=None)
line = xt.Line(elements=[monitor, *ring_elements])   # monitor at the start
line.build_tracker()
res = xt.chaos.compute_fma(line, particles, window=window)               # in-line
res = xt.chaos.compute_fma(line_without_monitor, particles, window)      # standalone
res = xt.chaos.compute_fma(line, particles, window, method='naff')       # reference
```

| Path | When it is used | Cost |
| --- | --- | --- |
| In-line monitor | The line contains one `BirkhoffTuneMonitor` with `particle_id_start=0`, `num_particles ≥ N` and the same window and start turn | One tracking call; free on a lattice; inside the ghost pass of `compute_indicators` |
| Standalone monitor | No monitor in the line (the line is never modified) | One tracking call per turn; same results bit for bit |
| `method='naff'` | Requested | Turn-by-turn data + nafflib on the host; robust but slow on cheap maps |

The monitor is passive in backtracking. Lines that contain it can be saved and reloaded with `to_dict` / `Line.from_dict`. `start_turn + 2·window + 1` turns are tracked.

## Lattices and 6D

On a ring, take norms in normalised coordinates (W⁻¹ from twiss) and measure tunes around the closed orbit:

```python
tw = line.twiss(method='4d')
metric = xt.chaos.metric_from_twiss(tw)                  # 4x4 block of W^-1
co = [tw.x[0], tw.px[0], tw.y[0], tw.py[0]]
particles = line.build_particles(method='4d', x_norm=ax, y_norm=ay,
                                 nemitt_x=2.5e-6, nemitt_y=2.5e-6, delta=0)
res = xt.chaos.compute_indicators(line, particles, num_turns=1000, metric=metric,
                                  closed_orbit=co, displacement=1e-10)
```

With `dim=6`, ghosts are displaced in (x, px, y, py, zeta, pzeta), the order of `tw.W_matrix`, and norms include the longitudinal plane. The kernel updates `delta`, `rpp` and `rvv` of the ghosts from `pzeta`, as `LocalParticle_update_pzeta` does. FMA stays 4D.

```python
tw = line.twiss()                                        # 6D
res = xt.chaos.compute_tangent_indicators(
    line, particles, num_turns=1000, n_ghosts=6, dim=6,
    metric=xt.chaos.metric_from_twiss(tw, dim=6), displacement=1e-9)
```

## Tune modulation in the Hénon map

`xt.Henonmap` takes pre-computed sin/cos tables of the linear tunes, one entry per turn. The modulation is periodic: turn t uses entry (t − `modulation_start_turn`) mod L, where L is the table length, so a run can be longer than the tables. It costs the same as the static map (26.9 vs 26.4 ns per particle-turn, serial, L = 10⁶).

```python
L = 1_000_000                                   # one modulation period, in turns
n = np.arange(L)
ripple = sum(eps_k * np.cos(Omega_k * n) for eps_k, Omega_k in zip(eps_ks, Omega_ks))
henon = xt.Henonmap(
    multipole_coeffs=[2.0, 6.0 * mu], norm=True, modulation_start_turn=0,
    **xt.Henonmap.modulation_arrays(2 * np.pi * 0.168 * (1 + eps * ripple),
                                    2 * np.pi * 0.201 * (1 + eps * ripple)))
```

- **Period.** Choose L so the modulation is truly periodic over it (Ω\_k = 2π m\_k / L with integer m\_k), or longer than the run.
- **Memory.** Tables cost 32 bytes per turn of period (32 MB for L = 10⁶), shared by all particles. Building them takes about 0.1 s.
- **Backtracking.** Backtracking turn t reads the same entry as forward turn t, so REM stays exact on the modulated map.
- **Multiple kicks per turn.** Each element owns its tables, so a family B line can modulate each phase advance independently.
- **Checks.** sin² + cos² = 1 is verified, so the map stays symplectic. Chromaticity applies on top of the modulated tunes. Modulation requires `n_turns = 1`.

## Performance compared with plain tracking

On a realistic lattice the cost follows the number of tracked particles and turns. Four ghosts cost 4.5× plain tracking serially (3.1× with OpenMP), REM 1.9×, and in-line FMA nothing. The large factors on the Hénon map come from its very cheap turn, about 18 ns per particle: any per-orbit bookkeeping costs as much as several turns of the map. Times are on 4 CPU cores (OpenMP = 4 threads), compilation excluded; × = time / one plain tracking call of the references over the same horizon n. Script: `examples/chaos_indicators/001_benchmark.py`.

**HL-LHC v1.5**, 23.5k elements, 200 orbits, n = 30 turns

| Indicator | Serial time (s) | Serial × | Serial orbit-turns/s | OpenMP time (s) | OpenMP × | OpenMP orbit-turns/s |
| --- | --- | --- | --- | --- | --- | --- |
| Plain tracking, 1 call | 4.84 | 1.00 | 1,240 | 2.17 | 1.00 | 2,760 |
| Plain tracking, 1 call per turn | 4.85 | 1.00 | 1,240 | 2.34 | 1.08 | 2,570 |
| FLI (1 ghost, renormalised every turn) | 9.24 | 1.91 | 650 | 3.27 | 1.51 | 1,830 |
| FLI + SALI + GALI (4 ghosts, every turn) | 21.6 | 4.46 | 278 | 6.77 | 3.11 | 886 |
| FLI + SALI + GALI (4 ghosts, every 10 turns) | 21.6 | 4.47 | 277 | 6.54 | 3.01 | 917 |
| REM(n) (n forward + n backward) | 9.14 | 1.89 | 656 | 3.80 | 1.75 | 1,580 |
| FMA, Birkhoff, in-line monitor | 4.69 | 0.97 | 1,280 | 2.08 | 0.96 | 2,880 |
| FMA, NAFF on host | 4.90 | 1.01 | 1,220 | 2.16 | 0.99 | 2,780 |
| All (`compute_indicators`, in-line FMA) | 29.7 | 6.14 | 202 | 10.3 | 4.73 | 583 |

**Hénon map**, 1 element, 10,000 orbits, n = 1000 turns

| Indicator | Serial time (s) | Serial × | Serial orbit-turns/s | OpenMP time (s) | OpenMP × | OpenMP orbit-turns/s |
| --- | --- | --- | --- | --- | --- | --- |
| Plain tracking, 1 call | 0.176 | 1.00 | 5.7e7 | 0.052 | 1.00 | 1.9e8 |
| Plain tracking, 1 call per turn | 0.273 | 1.55 | 3.7e7 | 0.229 | 4.39 | 4.4e7 |
| FLI (1 ghost, renormalised every turn) | 0.864 | 4.9 | 1.2e7 | 0.536 | 10.3 | 1.9e7 |
| FLI + SALI + GALI (4 ghosts, every turn) | 3.22 | 18.3 | 3.1e6 | 1.39 | 26.6 | 7.2e6 |
| FLI + SALI + GALI (4 ghosts, every 10 turns) | 1.14 | 6.5 | 8.8e6 | 0.510 | 9.8 | 2.0e7 |
| REM(n) (n forward + n backward) | 0.407 | 2.3 | 2.5e7 | 0.197 | 3.8 | 5.1e7 |
| FMA, Birkhoff, in-line monitor | 1.28 | 7.3 | 7.8e6 | 0.363 | 7.0 | 2.8e7 |
| FMA, Birkhoff, standalone monitor | 1.30 | 7.4 | 7.7e6 | 0.704 | 13.5 | 1.4e7 |
| FMA, NAFF on host | 27.2 | 155 | 3.7e5 | 23.6 | 452 | 4.2e5 |
| All (`compute_indicators`, in-line FMA) | 5.20 | 29.6 | 1.9e6 | 2.78 | 53.3 | 3.6e6 |

Where the 0.86 s of FLI with one ghost go (Hénon, serial):

| Part | Time (s) |
| --- | --- |
| Tracking twice as many particles (references + ghosts) | \~0.35 |
| Renormalisation kernel, 26 ns per orbit per turn | \~0.26 |
| Python per `line.track` call, \~140 µs, one call per turn | \~0.14 |
| Slot-map kernel and kernel-call handling, \~60 µs per turn | \~0.06 |
| One-off construction of the ghost particles | \~0.04 |

- **Renormalisation kernel.** After optimisation it costs 26 ns per orbit with one ghost and 142 ns with four (was 85 and 285); with four ghosts most of it is the Gram–Schmidt for GALI. `renorm_every > 1` amortises it.
- **Other rows.** The tune monitor costs a 4×4 normalisation and two `atan2` per particle-turn; NAFF runs nafflib on the host, four calls per particle.
- **OpenMP on the Hénon map.** The plain-tracking baseline is only 50–80 ms and varied by about 40% between runs, so the OpenMP factors are noisy.
- **HL-LHC.** A particle-turn costs about 1 ms there, so all of the above is invisible. The HL-LHC table predates the kernel optimisation, which does not change it.

## Accuracy

At `eps = 1e-8` the ghost FLI matches the exact tangent map to 9e-7 over 1000 turns on regular orbits. Serial and OpenMP give bitwise-identical results. The table shows what each check reached against the NumPy oracle.

| Check | Reached |
| --- | --- |
| Ghost FLI vs exact tangent, regular orbits, 1000 turns | 9e-7 (all ghosts 1.8e-6) |
| Chaotic orbit FLI(1000) | 4e-6 relative |
| Birkhoff FLI | 4e-9 absolute |
| SALI, GALI\_2 vs tangent, regular orbit, 2e4 turns | 5e-4 relative |
| GALI\_3, GALI\_4 vs tangent, regular orbit (values down to 1e-9) | 1e-2 relative |
| Regular-orbit slopes of SALI, GALI\_2, GALI\_3, GALI\_4 (theory 0, 0, −2, −4) | +0.09, +0.09, −1.74, −3.91 |
| Chaotic GALI\_3, GALI\_4 decay rate / (−2λ1, −4λ1), λ1 from FLI | 0.99, 0.99 |
| REM regular orbits, n = 10 / 1000 | ≤ 4e-16 / ≤ 2.6e-13 |
| Birkhoff tunes vs NumPy oracle / vs NAFF (regular orbits) | ≤ 1e-12 / \~1e-6 |
| `dim=6` log growth vs finite-difference Jacobians (FODO + cavity, 40 turns) | 1.8e-6 |

The choice of eps balances two errors: O(eps) from the nonlinearity and \~1e-16 |z| / eps from round-off. Maximum |ΔFLI| over 9 regular orbits, 1000 turns:

| eps | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 |
| --- | --- | --- | --- | --- | --- | --- |
| \|ΔFLI\| | 2.8e-4 | 2.8e-5 | 2.9e-6 | 9.0e-7 | 6.2e-6 | 1.3e-4 |
| \|ΔSALI\| | 4.3e-3 | 4.3e-4 | 4.3e-5 | 4.5e-6 | 5.0e-6 | 1.4e-4 |

**Finite-difference floor.** Ghost directions are resolved only to \~1e-16 |z| / eps, so on chaotic orbits SALI and GALI stop decreasing where the exact tangent keeps going. At eps = 1e-8, median values over turns 1050–2000 are:

- SALI: 1e-7–1e-6;
- GALI\_3: 1e-13–1e-22;
- GALI\_4: about 1e-21, or exactly 0 once two ghosts coincide in floating point.

Set classification thresholds above the floor, e.g. SALI < 1e-5 rather than the textbook 1e-8.

## Hénon stability maps

After 2000 turns, GALI\_4 and REM separate the orbits that will be lost before 1e5 turns best (AUC 0.969), with FLI/n close behind (0.962). The setup is a 100 × 100 grid in (x, y), px = py = 0, ω = 2π (0.168, 0.201), μ = 0. Every indicator at 2000 turns takes 13 s on 4 cores; survival over 1e5 turns takes 9 s. Script: `examples/chaos_indicators/000_henon_stability_maps.py`.

&#91;image: Stability maps of the Hénon map for every indicator\]

AUC is computed among the orbits that survive 2000 turns: 1 means a perfect ranking of the orbits later lost before 1e5 turns.

| FLI/n | SALI | GALI\_4 | REM | Birkhoff tune diffusion | NAFF tune diffusion |
| --- | --- | --- | --- | --- | --- |
| 0.962 | 0.933 | 0.969 | 0.969 | 0.937 | 0.958 |

## Limitations and follow-ups

- **Birkhoff tune.** It is a rotation number around the origin, so it is wrong when a plane is dominated by other frequencies or offsets. On the quadratic Hénon map at |x| ≪ y², 13% of a 30 × 30 grid differs from NAFF by more than 1e-3. Use `method='naff'` there.
- **GPU.** CUDA and OpenCL have not been run. To test locally: `XOBJECTS_TEST_CONTEXTS="ContextCupy" pytest -m context_dependent tests/test_henonmap.py tests/test_chaos_indicators.py`.
- **Prebuilt kernels.** The new classes are not in them; they compile on first use.
- **API.** There is no `Line` method yet; it is a one-line addition once the API settles.
