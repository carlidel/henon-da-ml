"""NumPyro hierarchical Nekhoroshev fits of DA(N): Model 2 and Model 4.

Bazzani, Giovannozzi, Maclean, Montanari, Van der Veken, Van Goethem,
"Advances on the modeling of the time evolution of dynamic aperture of hadron
circular accelerators", PRAB 22, 104003 (2019):

* Model 2, Eq. (20):  D(N) = rho* (kappa / 2e)^kappa / ln^kappa(N / N0),
  with N0 = 1 as in the paper's Hénon-map analysis.
* Model 4, Eq. (23):  D(N) = rho* / [ -2 e lam W_-1( -(1 / (2 e lam))
  (rho* / 6)^(1/kappa) (8 N / 7)^(-1/(lam kappa)) ) ]^kappa, lam = 1/2.

Inverses (used in the tests): Model 2, N = N0 exp((kappa/2e)(rho*/D)^(1/kappa));
Model 4, N = (7/8) (D/6)^lam exp((kappa/2e)(rho*/D)^(1/kappa)); Model 4 tends
to Model 2 with N0 = 7/8 when lam -> 0+.

Per configuration, the seeds share hyper-priors on log rho* and log kappa
(non-centred); the likelihood is Gaussian on log DA with a common noise.
Priors follow the parameter ranges of the paper's Hénon results (Fig. 3:
kappa 0.15-1, rho* a few times D). The fit returns posteriors of DA at the
target turns for every seed.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

log = logging.getLogger(__name__)

A_CONST = 6.0  # Eq. (23): (rho*/6)
B_CONST = 8.0 / 7.0  # Eq. (23): (8 N / 7)
MODELS = ("model2", "model4")


def _jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


def lambertw_m1(z):
    """Lower branch W_-1 on [-1/e, 0) (JAX, Halley iterations, analytic derivative)."""
    jax = _jax()
    jnp = jax.numpy

    @jax.custom_jvp
    def w_m1(z):
        z = jnp.clip(z, -1 / math.e + 1e-15, -1e-300)
        l1 = jnp.log(-z)
        l2 = jnp.log(-l1)
        w_far = l1 - l2 + l2 / l1
        p = -jnp.sqrt(jnp.maximum(2 * (1 + math.e * z), 0.0))
        w_near = -1 + p - p * p / 3 + 11 * p**3 / 72
        w = jnp.where(z < -0.25, w_near, w_far)
        for _ in range(12):
            ew = jnp.exp(w)
            f = w * ew - z
            w = w - f / (ew * (w + 1) - (w + 2) * f / (2 * w + 2))
        return w

    @w_m1.defjvp
    def _jvp(primals, tangents):
        (z,), (dz,) = primals, tangents
        w = w_m1(z)
        return w, dz * w / (z * (1 + w))

    return w_m1(z)


def da_model4(n_turns, rho, kappa, lam=0.5, a=A_CONST, b=B_CONST):
    """Model 4, Eq. (23) of PRAB 22, 104003 (JAX arrays, broadcasting)."""
    _jax()
    c = 2 * math.e * lam
    z = -(1 / c) * (rho / a) ** (1 / kappa) * (b * n_turns) ** (-1 / (lam * kappa))
    return rho / (-c * lambertw_m1(z)) ** kappa


def da_model2(n_turns, rho, kappa, n0=1.0):
    """Model 2, Eq. (20) of PRAB 22, 104003 (JAX arrays, broadcasting)."""
    jnp = _jax().numpy
    return rho * (kappa / (2 * math.e)) ** kappa / jnp.log(n_turns / n0) ** kappa


def da_model(model: str, n_turns, rho, kappa, lam=0.5):
    if model == "model2":
        return da_model2(n_turns, rho, kappa)
    if model == "model4":
        return da_model4(n_turns, rho, kappa, lam)
    raise ValueError(f"unknown DA model {model!r}")


def turns_of_da(model: str, da, rho, kappa, lam=0.5, n0=1.0):
    """Inverse N(D) (NumPy)."""
    expo = np.exp(kappa / (2 * math.e) * (rho / da) ** (1 / kappa))
    if model == "model2":
        return n0 * expo
    return (1 / B_CONST) * (da / A_CONST) ** lam * expo


def _model(n_turns, log_da, mask, lam, log_scale, which):
    import numpyro
    import numpyro.distributions as dist

    jnp = _jax().numpy
    n_seeds = n_turns.shape[0]
    mu_r = numpyro.sample("mu_log_rho", dist.Normal(log_scale + math.log(3.0), 1.5))
    sd_r = numpyro.sample("sd_log_rho", dist.HalfNormal(0.3))
    mu_k = numpyro.sample("mu_log_kappa", dist.Normal(math.log(0.4), 0.8))
    sd_k = numpyro.sample("sd_log_kappa", dist.HalfNormal(0.3))
    noise = numpyro.sample("noise", dist.HalfNormal(0.1))
    with numpyro.plate("seeds", n_seeds):
        zr = numpyro.sample("z_log_rho", dist.Normal(0, 1))
        zk = numpyro.sample("z_log_kappa", dist.Normal(0, 1))
    rho = numpyro.deterministic("rho", jnp.exp(mu_r + sd_r * zr))
    kappa = numpyro.deterministic("kappa", jnp.exp(mu_k + sd_k * zk))
    pred = jnp.log(da_model(which, n_turns, rho[:, None], kappa[:, None], lam))
    numpyro.sample("obs", dist.Normal(pred, noise).mask(mask), obs=log_da)


def fit_configuration(series: list[tuple[np.ndarray, np.ndarray]], target_turns, model="model4",
                      lam=0.5, chains=2, warmup=500, draws=500, seed=0,
                      quantiles=(0.05, 0.5, 0.95)):
    """Fit one configuration with ``model`` (model2 or model4).

    ``series``: one (turns, DA) pair per seed (DA <= 0 and N <= 1 points are
    ignored). Returns per seed: posterior medians of rho* and kappa and the DA
    quantiles at ``target_turns`` (array (n_seeds, n_targets, n_quantiles)).
    """
    jax = _jax()
    jnp = jax.numpy
    from numpyro.infer import MCMC, NUTS, init_to_value

    t0 = time.perf_counter()
    m = max(len(t) for t, _ in series)
    n = np.full((len(series), m), 10.0)
    y = np.zeros((len(series), m))
    mask = np.zeros((len(series), m), bool)
    for i, (t, d) in enumerate(series):
        t, d = np.asarray(t, float), np.asarray(d, float)
        ok = (d > 0) & np.isfinite(d) & (t > 1)
        n[i, : ok.sum()] = t[ok]
        y[i, : ok.sum()] = np.log(d[ok])
        mask[i, : ok.sum()] = True
    if not mask.any(axis=1).all():
        raise ValueError("a seed has no positive DA observation")
    log_scale = float(np.median(y[mask]))
    # Start every chain at the centre of the priors. The default (uniform in the
    # unconstrained space) can draw a kappa for which the DA model overflows, and
    # the sampler then stops at initialisation instead of rejecting the point.
    init = init_to_value(values={
        "mu_log_rho": log_scale + math.log(3.0), "sd_log_rho": 0.2,
        "mu_log_kappa": math.log(0.4), "sd_log_kappa": 0.2, "noise": 0.05,
        "z_log_rho": np.zeros(len(series)), "z_log_kappa": np.zeros(len(series))})
    mcmc = MCMC(NUTS(_model, target_accept_prob=0.9, init_strategy=init), num_warmup=warmup,
                num_samples=draws, num_chains=chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), jnp.asarray(n), jnp.asarray(y), jnp.asarray(mask), lam,
             log_scale, model)
    post = mcmc.get_samples()
    rho, kappa = np.asarray(post["rho"]), np.asarray(post["kappa"])  # (draws, seeds)
    tt = jnp.asarray(np.asarray(target_turns, float))
    da = np.asarray(da_model(model, tt[None, None, :], jnp.asarray(rho)[..., None],
                             jnp.asarray(kappa)[..., None], lam))  # (draws, seeds, targets)
    n_div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    log.info("%s fit: %d seeds, %d points, %d divergences, %.1f s", model, len(series),
             int(mask.sum()), n_div, time.perf_counter() - t0)
    return {
        "rho_median": np.median(rho, axis=0),
        "kappa_median": np.median(kappa, axis=0),
        "da_quantiles": np.moveaxis(np.quantile(da, quantiles, axis=0), 0, -1),
        "quantiles": np.asarray(quantiles),
        "n_divergent": n_div,
    }
