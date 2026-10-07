"""Stage 0: chaos indicators on CPU vs GPU (target PC only).

Indicators inherit the last-bit differences of the tracking, so they are
compared through the quantiles of their difference on regular orbits and
through the regular/chaotic classification, not value by value.
"""

import numpy as np
import pytest
from gpu_common import cupy_ctx, regular_mask, setup  # noqa: F401

from henonda.indicators import compute, indicator_line


def _check_rel(gpu, cpu, name):
    assert np.array_equal(np.isfinite(gpu), np.isfinite(cpu)), name
    rel = np.abs(gpu - cpu) / np.maximum(np.abs(cpu), 1e-300)
    q50, q99 = np.nanquantile(rel, [0.5, 0.99])
    assert q50 <= 1e-5 and q99 <= 1e-2, (name, q50, q99)


@pytest.mark.gpu
def test_cpu_gpu_indicators(cupy_ctx, setup):  # noqa: F811
    cfg, specs, spectrum, x0, y0 = setup
    x0, y0 = x0[:1000], y0[:1000]
    n = len(x0)
    cpu = compute(cfg, indicator_line(specs, spectrum, n, cfg), x0, y0)
    gpu = compute(cfg, indicator_line(specs, spectrum, n, cfg, context=cupy_ctx), x0, y0,
                  context=cupy_ctx)
    reg = regular_mask(cfg, specs, spectrum, x0, y0, cfg.tracking.feature_turns)
    reg &= cpu.lost_at_turn < 0
    assert reg.sum() > 50
    assert np.all(gpu.lost_at_turn[reg] < 0)
    for name in ("fli", "fli_birkhoff", "sali"):
        _check_rel(getattr(gpu, name)[:, reg], getattr(cpu, name)[:, reg], name)
    for k in cpu.gali:
        _check_rel(gpu.gali[k][:, reg], cpu.gali[k][:, reg], f"gali{k}")

    # Same regular/chaotic split among the orbits alive on both
    alive = (cpu.lost_at_turn < 0) & (gpu.lost_at_turn < 0)
    is_reg = [np.isfinite(r.fli_birkhoff[-1]) & (r.fli_birkhoff[-1] < 1e-3) for r in (cpu, gpu)]
    assert np.mean(is_reg[0][alive] == is_reg[1][alive]) >= 0.99

    # REM is round-off itself on regular orbits: compare orders of magnitude
    ratio = np.abs(np.log10(np.maximum(gpu.rem[:, reg], 1e-300) / np.maximum(cpu.rem[:, reg], 1e-300)))
    q50, q99 = np.quantile(ratio, [0.5, 0.99])
    assert q50 <= 1.0 and q99 <= 2.0, ("rem", q50, q99)
