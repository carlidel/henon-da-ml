import numpy as np
import pytest

from henonda.evaluate import integrated_brier, replica_floor, td_concordance


def test_integrated_brier():
    surv = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1]])
    h = [10, 100, 1000]
    assert integrated_brier(surv.astype(float), surv, h) == 0.0
    assert integrated_brier(1.0 - surv, surv, h) == pytest.approx(1.0)
    assert integrated_brier(np.full((3, 3), 0.5), surv, h) == pytest.approx(0.25)


def test_td_concordance():
    edges = np.array([10, 20, 40, 80])
    time = np.array([12, 25, 50, 80, 80])
    event = np.array([True, True, True, False, False])
    # survival that ranks orbits by their time: perfect concordance
    s = np.array([[0.1, 0.0, 0.0], [0.9, 0.2, 0.1], [0.9, 0.8, 0.3], [1, 1, 0.9], [1, 1, 0.95]])
    assert td_concordance(s, time, event, edges) == pytest.approx(1.0)
    assert td_concordance(1 - s, time, event, edges) == pytest.approx(0.0, abs=0.05)


def test_replica_floor():
    r = np.tile([0.1, 0.2, 0.3, 0.4], 2)
    labels = {"grid_angle_index": np.repeat([0, 1], 4), "grid_r": r,
              "lost_turn": np.array([-1, -1, 5, -1, -1, -1, -1, -1])}
    # angle 0: orbit 2 lost (DA 0.2); a copy that survives gives DA 0.4 -> |dDA| = 0.2
    rep = {"orbit_index": np.array([2]), "lost_turn": np.array([[-1, 5]])}
    f = replica_floor(rep, labels, horizon=10)
    assert f[0] == pytest.approx(0.1) and f[1] == 0.0
