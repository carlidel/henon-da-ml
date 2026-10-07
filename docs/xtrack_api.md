# xtrack API used by the study

Recorded in task 0 (gate) on 7 October 2026 from carlidel/xtrack, branch
`feature/chaos-indicators`, commit `39212c6fd` ("Add periodic turn-by-turn tune
modulation to Henonmap"), installed editable in `/opt/venv` with xobjects 0.7.1,
xpart 0.23.22, xdeps 0.10.21 (xtrack reports 0.115.5). Every statement below was
checked by running it, not only by reading the source.

## Gate result

| Check | Result |
| --- | --- |
| `git -C /opt/xtrack pull`; re-read `xtrack/chaos`, `xt.Henonmap`, `examples/chaos_indicators` | Up to date at `39212c6fd` |
| Tune-modulation API as described in `docs/PLAN.md` | Confirmed (details below) |
| `has_backtrack` of `BeamBeamBiGaussian2D` | **False.** The class lives in xfields (not installed, not pinned). In xfields 0.27.4 (latest on PyPI) no element, weak-strong 2D or 3D, sets `has_backtrack`; all inherit `xt.BeamElement.has_backtrack = False`. **Owner decision (7 Oct 2026):** replace it with a backtrackable surrogate multipolar kick emulating a long-range beam-beam encounter, built from `xt.Multipole`; head-on effects are ignored. See `henonda.lattice.long_range_bb_multipole`. |
| `configs/modulation_gst1998.yaml` | Existed with null values. **Owner decision (7 Oct 2026):** eps explored in [0, 64]; eps_k and Omega_k filled from the literature spectrum (see the file header for provenance and the caveat). |

## `xt.Henonmap`

```python
xt.Henonmap(omega_x=0., omega_y=0., n_turns=1, twiss_params=None, dqx=0, dqy=0,
            dx=0, ddx=0, multipole_coeffs=None, norm=False,
            modulation_sin_omega_x=..., modulation_cos_omega_x=...,
            modulation_sin_omega_y=..., modulation_cos_omega_y=...,
            modulation_start_turn=0)
xt.Henonmap.modulation_arrays(omega_x, omega_y) -> dict of the four tables
```

One turn, normalised coordinates (`norm=True`, delta = 0), **kick then rotation**:

```text
px' = px + f_x(x, y),   py' = py + f_y(x, y)
(x, px) <- [[c, s], [-s, c]] (x, px'),   c = cos w_x(t), s = sin w_x(t)   (same in y)
f_x = Re sum_n k_n (x + i y)^n / n!,    f_y = -Im sum_n k_n (x + i y)^n / n!,   n >= 2
```

- `multipole_coeffs = [k2, k3, ...]`; `[2, 6 mu]` gives `f_x = x^2 - y^2 + mu (x^3 - 3 x y^2)`.
- Only normal multipoles; at most 128 monomials per plane.
- Modulation: turn `t = at_turn` uses entry `(t - modulation_start_turn) mod L`
  (periodic, wraps both ways). All elements of a line see the same `at_turn`
  within a turn. Backtracking turn `t` reads the same entry (at_turn is
  decremented first), so REM is exact. Checked: REM of a regular orbit on a
  modulated map (L = 37) is 1.8e-16 at 100 turns and 2.3e-15 at 1000 turns.
- `n_turns != 1` with modulation raises `ValueError("Tune modulation requires n_turns = 1")`.
- Each element owns its tables (`modulation_period` = L, 32 bytes per turn).
- `has_backtrack = True`; not in the prebuilt kernels, compiled on first use.

## Sign conventions (checked numerically)

| Element | Kick |
| --- | --- |
| `xt.Henonmap`, coefficient `k_n` | `dpx + i (-dpy) = k_n z^n / n!`, i.e. `dpx = Re[k z^n/n!]`, `dpy = -Im[k z^n/n!]` |
| `xt.Multipole(knl, ksl)` | `dpx = -Re[(knl_n + i ksl_n) z^n / n!]`, `dpy = +Im[(knl_n + i ksl_n) z^n / n!]` |

So a Henon coefficient `k_n` equals `xt.Multipole(knl[n] = -k_n)`. At (0.3, 0.2),
`knl[2] = 1` gives (dpx, dpy) = (-0.025, +0.06) and Henon `k_2 = 1` gives
(+0.025, -0.06).

## Trackers

- A line made only of standard elements (e.g. `Multipole`, `LimitRect`,
  `ParticlesMonitor`) tries to load xsuite's prebuilt kernels and raises
  `ImportError` because `xsuite` is not installed. `henonda` therefore always
  calls `line.build_tracker(_context=ctx, use_prebuilt_kernels=False)`.
- `xt.LimitRect(min_x, max_x, min_y, max_y)`: `has_backtrack = True`.
- `xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=1, n_repetitions=R,
  repetition_period=P, num_particles=N)` records turns 0, P, 2P, ...; arrays
  have shape `(R, N, 1)`. `has_backtrack = True`.

## `xtrack.chaos`

```python
xt.chaos.compute_indicators(line, particles, num_turns, sample_turns=None,
    indicators=('fli', 'sali', 'gali', 'rem', 'fma'), n_ghosts=4,
    displacement=1e-8, renorm_every=1, metric=None, rem_turns=None,
    fma_window=None, fma_start_turn=0, closed_orbit=None,
    fma_method='birkhoff', dim=4)
xt.chaos.compute_tangent_indicators(line, particles, num_turns, sample_turns=None,
    n_ghosts=4, displacement=1e-8, renorm_every=1, metric=None, dim=4, alignment=True)
xt.chaos.compute_rem(line, particles, rem_turns, metric=None, dim=4)
xt.chaos.compute_fma(line, particles, window, start_turn=0, metric=None,
    closed_orbit=None, method='birkhoff')
xt.chaos.BirkhoffTuneMonitor(num_particles=N, window=W, start_turn=0, metric=None, closed_orbit=None)
```

Result (`ChaosIndicators`, host NumPy, rows ordered by input `particle_id`):
`particle_id (N,)`, `sample_turns (S,)`, `valid (S,N)`, `lost_at_turn (N,)` (-1 if
never), `fli`, `lyapunov`, `fli_birkhoff (S,N)`, `log_growth (S,N,G)`, `sali (S,N)`,
`gali {k: (S,N)}` for k = 2..G, `rem_turns (H,)`, `rem (H,N)`, `rem_valid (H,N)`,
`qx, qy, qx2, qy2, tune_diffusion, fma_valid (N,)`, `fma_method`. Lost orbits give NaN.

- `renorm_every` defaults to 1; the study passes 10 as the plan requires.
- In-line FMA: the line starts with one `BirkhoffTuneMonitor` with
  `num_particles >= N`, the same window and start turn; `2 window + 1` turns are needed.
- REM requires a backtrackable, non-collective line without time-dependent variables.
- Finite-difference floor at eps = 1e-8: SALI ~1e-7..1e-6, GALI_4 ~1e-21 or 0
  on chaotic orbits. The study floors SALI at 1e-6 and GALI_k at 1e-6^(k-1)
  before taking log10 (`henonda.indicators.FLOORS`).
