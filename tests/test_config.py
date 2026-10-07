import copy

import pytest
import yaml
from pydantic import ValidationError

from henonda.config import (
    PRESETS,
    StudyConfig,
    config_hash,
    hash_payload,
    load_config,
    load_modulation_file,
    preset_path,
)


@pytest.mark.parametrize("name", PRESETS)
def test_presets_validate(name):
    cfg = load_config(preset_path(name))
    assert cfg.name == name
    spec = cfg.modulation_spec()
    assert len(spec["eps_k"]) == len(spec["Omega_k"]) > 0


def test_presets_have_distinct_hashes():
    hashes = {config_hash(load_config(preset_path(n))) for n in PRESETS}
    assert len(hashes) == len(PRESETS)


def test_hash_is_stable():
    a = load_config(preset_path("smoke"))
    b = load_config(preset_path("smoke"))
    assert config_hash(a) == config_hash(b)


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for kk, vv in obj.items():
            yield from _leaves(vv, path + (kk,))
    elif isinstance(obj, (list, tuple)):
        for ii, vv in enumerate(obj):
            yield from _leaves(vv, path + (ii,))
    else:
        yield path, obj


def _mutate(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.5 + 0.1
    if isinstance(value, str):
        return value + "_x"
    if value is None:
        return 1
    raise TypeError(type(value))


def test_every_field_changes_the_hash():
    cfg = load_config(preset_path("smoke"))
    dump = cfg.model_dump(mode="json")
    spec = cfg.modulation_spec()
    ref = hash_payload(dump, spec)
    n = 0
    for path, value in _leaves(dump):
        mutated = copy.deepcopy(dump)
        node = mutated
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = _mutate(value)
        assert hash_payload(mutated, spec) != ref, path
        n += 1
    assert n > 80
    # and every modulation constant
    for key in ("eps_k", "Omega_k"):
        for ii in range(len(spec[key])):
            mod = copy.deepcopy(spec)
            mod[key][ii] *= 1.0 + 1e-12
            assert hash_payload(dump, mod) != ref


def test_validated_change_changes_hash():
    a = load_config(preset_path("smoke"))
    b = load_config(preset_path("smoke"), overrides={"grid": {"n_angles": 5}})
    c = load_config(preset_path("smoke"), overrides={"context": "cupy"})
    assert len({config_hash(a), config_hash(b), config_hash(c)}) == 3


def test_modulation_file_change_changes_hash(tmp_path):
    src = load_modulation_file("configs/modulation_gst1998.yaml")
    data = yaml.safe_load(open(preset_path("smoke").parent / "modulation_gst1998.yaml"))
    data["lines"][0]["eps_k"] *= 2
    alt = tmp_path / "mod.yaml"
    alt.write_text(yaml.safe_dump(data))
    a = load_config(preset_path("smoke"))
    b = load_config(preset_path("smoke"), overrides={"modulation": {"file": str(alt)}})
    assert config_hash(a) != config_hash(b)
    assert load_modulation_file(alt)["eps_k"][0] == 2 * src["eps_k"][0]


def test_null_modulation_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("lines:\n  - {eps_k: null, Omega_k: null}\ntable_length_turns: 10\n")
    with pytest.raises(ValueError, match="null"):
        load_modulation_file(bad)


@pytest.mark.parametrize(
    "override",
    [
        {"unknown_field": 1},
        {"split": {"train": 0.9}},
        {"tracking": {"sample_turns": [10, 20]}},
        {"long": {"turns": 10}},
    ],
)
def test_invalid_configs_rejected(override):
    with pytest.raises(ValidationError):
        StudyConfig.model_validate(override)
