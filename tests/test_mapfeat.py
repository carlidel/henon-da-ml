import math

import nafflib
import numpy as np
import pytest

from henonda.config import load_config, preset_path
from henonda.design import build_pairs
from henonda.lattice import build_oracle, element_specs
from henonda.mapfeat import (
    fit_detuning,
    first_order_rdts,
    map_features,
    nearest_resonance,
    rdt_keys,
    rdt_line,
    rdt_line_amplitude,
    resonance_distance_by_order,
)


def w(q):
    return 2 * math.pi * q


SEXT_A = [{"kind": "henon", "omega0_x": w(0.21), "omega0_y": w(0.33), "coeffs": [2.0, 0.0],
           "eps": 0.0}]
CHAIN = [
    {"kind": "henon", "omega0_x": w(0.08), "omega0_y": w(0.13), "coeffs": [1.2, 0.3], "eps": 0.0},
    {"kind": "multipole", "knl": [0, 0, 0, 0, 0.4], "ksl": [0, 0, 0.3, 0.2]},
    {"kind": "henon", "omega0_x": w(0.13), "omega0_y": w(0.20), "coeffs": [0.8, -0.5], "eps": 0.0},
]


def _naff_line(specs, x0, y0, key, n=4096):
    orc = build_oracle(specs, None, np.inf)
    _, _, rec = orc.track(np.array([[x0], [0.0], [y0], [0.0]]), n, record_every=1)
    amps, freqs = nafflib.harmonics(rec[:, 0, 0], -rec[:, 1, 0], num_harmonics=20,
                                    window_order=2)
    from henonda.lattice import linear_tunes

    qx, qy = linear_tunes(specs)
    target = -rdt_line(key, qx, qy)  # nafflib reports the opposite frequency
    dist = np.abs((np.asarray(freqs) - target + 0.5) % 1 - 0.5)
    i = int(np.argmin(dist))
    assert dist[i] < 1e-6, f"line of {key} not found"
    return abs(amps[i])


@pytest.mark.parametrize("specs,x0,y0,key", [
    (SEXT_A, 0.002, 0.0, (0, 3, 0, 0)),   # f3000 line at -2Qx
    (SEXT_A, 0.002, 0.0, (2, 1, 0, 0)),   # f1200 line at +2Qx
    (SEXT_A, 0.002, 0.0, (1, 2, 0, 0)),   # f2100 line at 0
    (SEXT_A, 0.002, 0.0015, (0, 1, 2, 0)),  # coupling line at +2Qy
    (SEXT_A, 0.002, 0.0015, (0, 1, 0, 2)),  # coupling line at -2Qy
    (CHAIN, 0.002, 0.0015, (0, 3, 0, 0)),   # chain: phases between kicks matter
    (CHAIN, 0.002, 0.0015, (0, 1, 0, 2)),   # includes the skew sextupole
    (CHAIN, 0.002, 0.0015, (2, 1, 0, 0)),
])
def test_rdts_match_tracking(specs, x0, y0, key):
    f = first_order_rdts(specs, keys=[key])[key]
    pred = rdt_line_amplitude(key, f, x0**2, y0**2)
    assert _naff_line(specs, x0, y0, key) == pytest.approx(pred, rel=0.03)


def test_rdt_keys_cover_conjugate_pairs():
    keys = rdt_keys()
    assert len(keys) == 54 and len(set(keys)) == 54
    for j, k, l, m in keys:
        assert (k, j, m, l) not in keys and not (j == k and l == m)
    f = first_order_rdts(CHAIN, keys=[(3, 0, 0, 0), (0, 3, 0, 0)])
    assert abs(f[(3, 0, 0, 0)]) == pytest.approx(abs(f[(0, 3, 0, 0)]), rel=1e-12)


@pytest.mark.parametrize("mu", [0.3, -0.45])
def test_detuning_recovers_octupole(mu):
    """eps = 0, octupole only: dQx/dJx = -3 mu/(8 pi), dQx/dJy = dQy/dJx = 3 mu/(4 pi),
    dQy/dJy = -3 mu/(8 pi) (first order in the octupole, <V> averaged over phases)."""
    specs = [{"kind": "henon", "omega0_x": w(0.168), "omega0_y": w(0.201),
              "coeffs": [0.0, 6 * mu], "eps": 0.0}]
    q0, amat, resid = fit_detuning(specs, amplitudes=(0.02, 0.04, 0.06), n_turns=4096)
    expect = np.array([[-3 * mu / (8 * math.pi), 3 * mu / (4 * math.pi)],
                       [3 * mu / (4 * math.pi), -3 * mu / (8 * math.pi)]])
    np.testing.assert_allclose(amat, expect, rtol=0.03)
    np.testing.assert_allclose(q0, [0.168, 0.201], atol=1e-6)


def test_resonance_distances():
    d = resonance_distance_by_order(np.array([1 / 3 + 1e-3]), np.array([0.2234]))
    assert d[3][0] == pytest.approx(3e-3 / 3, rel=1e-9)
    dist, order = nearest_resonance(np.array([0.25 + 1e-4, np.nan]), np.array([0.111, 0.2]))
    assert order[0] == 4 and dist[0] == pytest.approx(1e-4, rel=1e-6)
    assert np.isnan(dist[1])
    # distance to 2 Qx - Qy = 0 at (0.3, 0.6): exactly on it
    d = resonance_distance_by_order(np.array([0.3]), np.array([0.6]), orders=(3,))
    assert d[3][0] == pytest.approx(0.0, abs=1e-12)


def test_map_features_row():
    cfg = load_config(preset_path("smoke"))
    pairs = build_pairs(cfg)
    row = pairs[pairs.ood_family == "new_element"].iloc[0]
    feats = map_features(element_specs(cfg, row), row.eps)
    assert len([k for k in feats if k.startswith("mf_rdt_")]) == 54
    assert all(np.isfinite(v) for v in feats.values())
    # the beam-beam surrogate shifts the linear tunes by -dQ / +dQ
    assert feats["mf_qx"] - row.qx == pytest.approx(-row.bb_tune_shift, rel=0.1)
    assert feats["mf_qy"] - row.qy == pytest.approx(row.bb_tune_shift, rel=0.1)
