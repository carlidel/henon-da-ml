"""Stage 0: modulated tracking on CPU vs GPU over 1e4 turns (target PC only)."""

import numpy as np
import pytest
from gpu_common import cupy_ctx, regular_mask, setup  # noqa: F401

from henonda.lattice import build_line
from henonda.track import initial_state, lost_turn_from_state, track_state


@pytest.mark.gpu
def test_cpu_gpu_tracking(cupy_ctx, setup):  # noqa: F811
    cfg, specs, spectrum, x0, y0 = setup
    turns = 10_000
    cpu = track_state(build_line(specs, spectrum, loss_radius=cfg.grid.loss_radius),
                      initial_state(x0, y0), turns)
    gpu = track_state(build_line(specs, spectrum, context=cupy_ctx,
                                 loss_radius=cfg.grid.loss_radius),
                      initial_state(x0, y0), turns, context=cupy_ctx)
    lc, lg = lost_turn_from_state(cpu), lost_turn_from_state(gpu)
    assert np.mean(lc == lg) >= 0.999
    reg = regular_mask(cfg, specs, spectrum, x0, y0, turns) & (lc < 0) & (lg < 0)
    assert reg.sum() > 100
    for k in ("x", "px", "y", "py"):
        np.testing.assert_allclose(gpu[k][reg], cpu[k][reg], rtol=1e-12, atol=1e-14)
