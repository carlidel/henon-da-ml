import os

import pytest

# Keep CPU tests single-threaded and quiet
os.environ.setdefault("OMP_NUM_THREADS", "1")


def pytest_collection_modifyitems(config, items):
    """Skip GPU tests unless CuPy and a device are available."""
    try:
        import cupy  # noqa: F401

        has_gpu = cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        has_gpu = False
    if has_gpu:
        return
    skip = pytest.mark.skip(reason="no CUDA GPU / CuPy (Stage 0 runs these)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
