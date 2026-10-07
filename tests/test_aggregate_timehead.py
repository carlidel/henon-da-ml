import math

import numpy as np
import pytest

from henonda.aggregate import (
    angular_da,
    conformal_interval,
    conformal_quantile,
    connected_da,
    fit_temperatures,
    survival_from_logits,
)


def test_connected_da_on_synthetic_survival():
    r = np.array([[0.1, 0.2, 0.4, 0.5]])
    s = np.array([[0.9, 0.8, 0.5, 0.2]])
    hand = 0.1 * 0.9 + 0.1 * 0.9 * 0.8 + 0.2 * 0.9 * 0.8 * 0.5 + 0.1 * 0.9 * 0.8 * 0.5 * 0.2
    assert connected_da(r, s)[0] == pytest.approx(hand)
    # equals the Monte-Carlo mean of the connected DA of independent orbits
    gen = np.random.default_rng(0)
    draws = gen.uniform(size=(200_000, 4)) < s
    mc = connected_da(np.broadcast_to(r, draws.shape), draws).mean()
    assert mc == pytest.approx(hand, rel=5e-3)
    # early losses are known: S = 0 cuts the region
    surv = np.stack([s, s], axis=-1)
    early = np.array([[False, True, False, False]])
    np.testing.assert_allclose(angular_da(r, surv, early)[0], [0.1 * 0.9, 0.1 * 0.9])


def test_survival_from_logits():
    s = survival_from_logits(np.array([[0.0, math.log(3)]]))
    np.testing.assert_allclose(s, [[0.5, 0.125]])


def test_temperature_recovers_known_value():
    gen = np.random.default_rng(3)
    n, k = 40_000, 3
    logits = gen.normal(0, 2, size=(n, k))
    t_true = np.array([2.5, 0.7, 1.0])
    # simulate the discrete-time process with hazards sigmoid(logit / T)
    h = 1 / (1 + np.exp(-logits / t_true))
    u = gen.uniform(size=(n, k))
    first = np.argmax(u < h, axis=1)  # first bin with an event
    bins = np.where((u < h).any(axis=1), first, k)
    t = fit_temperatures(logits, bins, np.ones(n, bool))
    np.testing.assert_allclose(t, t_true, rtol=0.08)


def test_conformal():
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9.0  # rank ceil(10 * 0.9) = 9
    assert conformal_quantile(np.arange(1, 5), 0.1) == math.inf  # rank 5 > n
    gen = np.random.default_rng(0)
    cover = []
    for _ in range(300):
        res = gen.normal(size=60)
        q = conformal_quantile(res[:50], 0.1)
        lo, hi = conformal_interval(np.zeros(10) + 5, q)
        cover.append(np.mean((5 + res[50:] >= lo) & (5 + res[50:] <= hi)))
    assert 0.88 < np.mean(cover) < 0.95
    lo, _ = conformal_interval(np.array([0.1]), 0.5)
    assert lo[0] == 0.0


def test_lambertw_matches_scipy():
    from scipy.special import lambertw

    from henonda.timehead import lambertw_m1

    z = -np.array([0.36, 0.3, 0.1, 1e-3, 1e-8, 1e-30])
    got = np.asarray(lambertw_m1(z))
    np.testing.assert_allclose(got, lambertw(z, k=-1).real, rtol=1e-9)
    # at the branch point the root is double: check the residual instead
    zb = -1 / math.e + 1e-9
    wb = float(lambertw_m1(zb))
    assert wb <= -1 and abs(wb * math.exp(wb) - zb) < 1e-12
    import jax

    g = float(jax.grad(lambda x: lambertw_m1(x))(-0.1))
    w = lambertw(-0.1, k=-1).real
    assert g == pytest.approx(w / (-0.1 * (1 + w)), rel=1e-9)


def test_da_models_match_paper_and_inverses():
    """Model 2 (Eq. 20) and Model 4 (Eq. 23) of PRAB 22, 104003 written out by
    hand, their inverses, and Eq. (23) = Eq. (11) with Eqs. (4a)-(4c)."""
    from scipy.special import lambertw

    from henonda.timehead import da_model, da_model2, da_model4, turns_of_da

    n = np.array([1e3, 1e5, 1e7, 1e9])
    rho, kappa = 2.0, 0.4
    hand2 = rho * (kappa / (2 * math.e)) ** kappa / np.log(n) ** kappa
    np.testing.assert_allclose(np.asarray(da_model2(n, rho, kappa)), hand2, rtol=1e-12)
    lam = 0.5
    z = -(1 / (2 * math.e * lam)) * (rho / 6) ** (1 / kappa) * (8 * n / 7) ** (-1 / (lam * kappa))
    hand4 = rho / (-2 * math.e * lam * lambertw(z, k=-1).real) ** kappa
    np.testing.assert_allclose(np.asarray(da_model4(n, rho, kappa)), hand4, rtol=1e-9)
    for m in ("model2", "model4"):
        d = np.asarray(da_model(m, n, rho, kappa))
        assert np.all(np.diff(d) < 0)
        np.testing.assert_allclose(turns_of_da(m, d, rho, kappa), n, rtol=1e-8)
    # Eq. (23) is Eq. (11) with the parameters of Eqs. (4a)-(4c): N0 = 7 sqrt(6)/48 r*^lam
    r_star = rho * (kappa / (2 * math.e)) ** kappa
    n0 = 7 * math.sqrt(6) / 48 * r_star**lam
    big_l = -1 / (lam * kappa)
    eq11 = r_star * (lambertw(big_l * (n / n0) ** big_l, k=-1).real / big_l) ** (-kappa)
    np.testing.assert_allclose(hand4, eq11, rtol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["model2", "model4"])
def test_time_head_recovers_rho_kappa(model):
    from henonda.timehead import da_model, fit_configuration

    gen = np.random.default_rng(1)
    turns = np.logspace(3, 6, 15)
    truth = [(1.5, 0.35), (1.65, 0.38)]  # Hénon-like values (PRAB 22, 104003, Fig. 3)
    series = [(turns, np.asarray(da_model(model, turns, r, k)) * np.exp(0.002 * gen.normal(size=15)))
              for r, k in truth]
    fit = fit_configuration(series, [1e7, 1e8, 1e9], model=model, chains=1, warmup=400, draws=400,
                            seed=0)
    for i, (r, k) in enumerate(truth):
        assert fit["rho_median"][i] == pytest.approx(r, rel=0.15)
        assert fit["kappa_median"][i] == pytest.approx(k, rel=0.1)
        true_far = np.asarray(da_model(model, np.array([1e9]), r, k))[0]
        lo, med, hi = fit["da_quantiles"][i, -1]
        assert med == pytest.approx(true_far, rel=0.05) and lo <= true_far <= hi
