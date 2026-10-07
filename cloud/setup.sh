#!/bin/bash
# Setup script for the "henonda" cloud environment at claude.ai/code.
# Paste into the environment's Setup script field (not run from the repo).
# Must exit 0 and finish in about five minutes so the environment is cached.
set -e

uv venv /opt/venv --python 3.12
PIP="uv pip install --python /opt/venv/bin/python"

# xsuite stack pinned as in the chaos-indicators tab
$PIP "xobjects==0.7.1" "xdeps==0.10.21" "xpart==0.23.22" nafflib matplotlib \
     scipy tqdm requests "madng-tpsa>=0.3.1" "setuptools>=77"

# CPU-only PyTorch (needs download.pytorch.org in the allowed domains)
$PIP torch --index-url https://download.pytorch.org/whl/cpu

# ML, inference and workflow
$PIP "jax[cpu]" numpyro lightgbm snakemake pyarrow pandas pydantic pyyaml \
     scikit-learn pytest

# xtrack fork with chaos indicators and the modulated Henon map
git clone -b feature/chaos-indicators https://github.com/carlidel/xtrack /opt/xtrack
$PIP -e /opt/xtrack --no-deps

exit 0
