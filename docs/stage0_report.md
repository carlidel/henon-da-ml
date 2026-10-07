# Stage 0 report: RTX 5070 Laptop, 2026-10-07

Stage 0 passes on the target PC after two changes made on this branch: the
`stage0_xtrack_gpu_tests` rule wrote its log to a path relative to the xtrack
checkout and never ran, and the CPU-vs-GPU tests demanded orbit-by-orbit
agreement that last-bit differences between gcc and NVRTC make unreachable.
The tests are now statistical (see `docs/assumptions.md`).

## Environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop, 8 GB, driver 595.91.07 (CUDA 13.2) |
| Python | 3.12.15 (conda env `henonda`) |
| PyTorch | 2.14.1+cu130 |
| CuPy | 14.2.0 (`cupy-cuda13x`) |
| xtrack | `39212c6fd`, branch `feature/chaos-indicators`, editable |
| CPU tests | 143 passed, 3 deselected (151 s) |

## GPU checks

| Check | Result |
| --- | --- |
| xtrack GPU tests | 17 passed, 11 deselected (9 by the `context_dependent` marker, 2 on purpose) |
| henonda GPU tests (tracking short and long, indicators, resume) | 4 passed |

The two xtrack tests deselected on purpose are
`test_tangent_indicators_serial_vs_openmp` (bit-identity across contexts; it
differs by up to 3.7e-6 relative on the GPU) and
`test_tangent_indicators_dim6_fodo_cavity` (calls `Particles.sort`, CPU only).

Measured CPU-vs-GPU differences on the test line (4000 orbits, 10⁴ turns):

| Quantity | Measured | Tolerance |
| --- | --- | --- |
| Largest relative coordinate difference after 10 turns | 9.5e-13 | 1e-10 |
| Identical loss turn, orbits lost before turn 100 | 100 % (54 orbits) | ≥ 99 % |
| Lost fraction, CPU / GPU | 22.80 % / 22.75 % | within 0.01 |
| Loss-turn distributions, KS p-value | 0.97 | ≥ 0.01 |
| Regular orbits lost (1814 regular) | 0 on both | 0 |
| Regular coordinates, absolute difference: median / 90 % / 99 % | 1e-13 / 8e-12 / 5e-9 | 1e-11 / 1e-9 / 1e-6 |
| FLI, Birkhoff FLI, SALI, GALI on regular orbits, relative: median / 99 % | ≤ 8.5e-7 / ≤ 3.5e-4 | 1e-5 / 1e-2 |
| Regular/chaotic split, orbits alive on both | 100 % identical (889 orbits) | ≥ 99 % |
| REM, orders of magnitude apart: median / 99 % | 0.35 / 1.2 | 1 / 2 |

Over all 4000 orbits the loss turn is identical for 78 %; every mismatch is
on a chaotic orbit.

## Throughput

Best orbit-turns per second per mode, all at 8 processes and 10⁵ particles
per process (the largest of both tested):

| Mode | Orbit-turns/s |
| --- | --- |
| plain | 1.97e8 |
| fma | 1.87e8 |
| rem | 1.34e8 |
| fli | 5.89e7 |
| all | 4.37e7 |

The benchmark is short (1000 turns per run, 4 minutes in total), so the
estimate below is rough.

## Cost estimate

| Stage | full (h) | reduced (h) |
| --- | --- | --- |
| coarse | 0.00 | 0.00 |
| features | 0.15 | 0.15 |
| orbit_stats | 0.03 | 0.03 |
| labels | 2.02 | 2.02 |
| replicas | 0.27 | 0.27 |
| long | 67.30 | 29.22 |
| gold | 20.13 | 10.06 |
| train + time head + evaluate (allowance) | 6.00 | 6.00 |
| **total** | **95.9 (4.0 days)** | **47.8 (2.0 days)** |

Against `max_days` = 3: `full` does not fit, `reduced` fits. Recommendation
of the estimator: `reduced`, `gpu_slots` = 8.
