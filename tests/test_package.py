import importlib

import pytest

MODULES = [
    "config", "design", "lattice", "oracle", "mapfeat", "grid", "track",
    "indicators", "io", "dataset", "aggregate", "timehead", "evaluate", "bench",
    "models.baselines", "models.knob_regressor", "models.survival", "cli",
]


@pytest.mark.parametrize("name", MODULES)
def test_modules_import(name):
    importlib.import_module(f"henonda.{name}")


def test_cli_version(capsys):
    from henonda.cli import main

    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip()
