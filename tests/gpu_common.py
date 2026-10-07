"""Shared setup of the Stage 0 GPU tests (CPU vs xo.ContextCupy)."""

import numpy as np
import pytest

from henonda.config import load_config, preset_path


@pytest.fixture(scope="module")
def cupy_ctx():
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("no CUDA device")
    import xobjects as xo

    return xo.ContextCupy()


@pytest.fixture(scope="module")
def setup():
    from henonda.lattice import spectrum_from_config

    cfg = load_config(preset_path("stage0"))
    specs = [{"kind": "henon", "omega0_x": 2 * np.pi * 0.168, "omega0_y": 2 * np.pi * 0.201,
              "coeffs": [2.0, 6.0 * 0.1], "eps": 16.0},
             {"kind": "multipole", "knl": [0, 0, 0, 0, 0.05], "ksl": [0, 0, 0.1, 0.05]}]
    gen = np.random.default_rng(0)
    r = 0.6 * np.sqrt(gen.uniform(size=4000))
    a = gen.uniform(0, np.pi / 2, 4000)
    return cfg, specs, spectrum_from_config(cfg), r * np.cos(a), r * np.sin(a)


def regular_mask(cfg, specs, spectrum, x0, y0, turns):
    """Orbits regular on the CPU: alive and with a small Birkhoff FLI."""
    import xtrack as xt

    from henonda.lattice import build_line

    line = build_line(specs, spectrum, loss_radius=cfg.grid.loss_radius)
    res = xt.chaos.compute_tangent_indicators(line, xt.Particles(x=x0, y=y0), num_turns=turns,
                                              n_ghosts=1, renorm_every=10)
    return np.isfinite(res.fli_birkhoff[-1]) & (res.fli_birkhoff[-1] < 1e-3)
