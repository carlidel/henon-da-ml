"""Stage 0: chaos indicators on CPU vs GPU (target PC only)."""

import numpy as np
import pytest
from gpu_common import cupy_ctx, regular_mask, setup  # noqa: F401

from henonda.indicators import compute, indicator_line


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
    for name in ("fli", "fli_birkhoff", "sali"):
        np.testing.assert_allclose(getattr(gpu, name)[:, reg], getattr(cpu, name)[:, reg],
                                   rtol=1e-6, err_msg=name)
    for k in cpu.gali:
        np.testing.assert_allclose(gpu.gali[k][:, reg], cpu.gali[k][:, reg], rtol=1e-6)
    ratio = np.log10(np.maximum(gpu.rem[:, reg], 1e-300) / np.maximum(cpu.rem[:, reg], 1e-300))
    assert np.all(np.abs(ratio) <= 1.0), "REM differs by more than one order of magnitude"
