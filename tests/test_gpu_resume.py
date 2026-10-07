"""Stage 0: 10 chunks of 1e3 turns equal one run of 1e4 on the GPU, bit for bit."""

import numpy as np
import pytest
from gpu_common import cupy_ctx, setup  # noqa: F401

from henonda.lattice import build_line
from henonda.track import STATE_FIELDS, initial_state, run_chunked, track_state


@pytest.mark.gpu
def test_gpu_resume(cupy_ctx, setup, tmp_path):  # noqa: F811
    cfg, specs, spectrum, x0, y0 = setup
    line = build_line(specs, spectrum, context=cupy_ctx, loss_radius=cfg.grid.loss_radius)
    one = track_state(line, initial_state(x0, y0), 10_000, context=cupy_ctx)
    chunked = run_chunked(line, initial_state(x0, y0), 10_000, 1_000, ckpt_dir=tmp_path,
                          run_key="gpu", context=cupy_ctx)
    for k in STATE_FIELDS:
        np.testing.assert_array_equal(one[k], chunked[k], err_msg=k)
