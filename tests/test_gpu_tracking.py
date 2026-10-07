"""Stage 0: modulated tracking on CPU vs GPU over 1e4 turns (target PC only).

CPU (gcc) and GPU (NVRTC) arithmetic differ in the last bit from the first
turn, and chaotic orbits amplify that difference, so only short horizons and
regular orbits are compared orbit by orbit; losses are compared statistically.
"""

import numpy as np
import pytest
from gpu_common import cupy_ctx, regular_mask, setup  # noqa: F401
from scipy.stats import ks_2samp

from henonda.lattice import build_line
from henonda.track import initial_state, lost_turn_from_state, track_state

COORDS = ("x", "px", "y", "py")


def _track_both(cfg, specs, spectrum, x0, y0, turns, cupy_ctx):
    cpu = track_state(build_line(specs, spectrum, loss_radius=cfg.grid.loss_radius),
                      initial_state(x0, y0), turns)
    gpu = track_state(build_line(specs, spectrum, context=cupy_ctx,
                                 loss_radius=cfg.grid.loss_radius),
                      initial_state(x0, y0), turns, context=cupy_ctx)
    return cpu, gpu


@pytest.mark.gpu
def test_cpu_gpu_tracking_short(cupy_ctx, setup):  # noqa: F811
    """Before chaos amplifies round-off, every orbit agrees to round-off."""
    cfg, specs, spectrum, x0, y0 = setup
    cpu, gpu = _track_both(cfg, specs, spectrum, x0, y0, 10, cupy_ctx)
    assert np.array_equal(lost_turn_from_state(cpu), lost_turn_from_state(gpu))
    for k in COORDS:
        np.testing.assert_allclose(gpu[k], cpu[k], rtol=1e-10, atol=1e-13, err_msg=k)


@pytest.mark.gpu
def test_cpu_gpu_tracking(cupy_ctx, setup):  # noqa: F811
    cfg, specs, spectrum, x0, y0 = setup
    turns = 10_000
    cpu, gpu = _track_both(cfg, specs, spectrum, x0, y0, turns, cupy_ctx)
    lc, lg = lost_turn_from_state(cpu), lost_turn_from_state(gpu)

    # Losses: early ones orbit by orbit, the rest as a distribution
    early = (lc >= 0) & (lc < 100)
    assert early.sum() > 20
    assert np.mean(lc[early] == lg[early]) >= 0.99
    assert abs(np.mean(lc >= 0) - np.mean(lg >= 0)) <= 0.01
    assert ks_2samp(np.log10(lc[lc > 0]), np.log10(lg[lg > 0])).pvalue >= 0.01

    # Regular orbits: none lost on either side, coordinates within linear round-off growth
    reg = regular_mask(cfg, specs, spectrum, x0, y0, turns)
    assert reg.sum() > 100
    assert np.all(lc[reg] < 0) and np.all(lg[reg] < 0)
    for k in COORDS:
        diff = np.abs(gpu[k][reg] - cpu[k][reg])
        q50, q90, q99 = np.quantile(diff, [0.5, 0.9, 0.99])
        assert q50 <= 1e-11 and q90 <= 1e-9 and q99 <= 1e-6, (k, q50, q90, q99)
