"""NumPyro hierarchical Nekhoroshev fit of DA(N) (Lambert-W model, lambda = 1/2).

    D(N) = rho* / [ -2 e lam W_-1( -(1 / (2 e lam)) (rho* / A)^(1/kappa) (B N)^(-lam/kappa) ) ]^kappa

with A = 6 and B = 8/7 (model 4 of Bazzani et al., PRAB 22, 104003 (2019),
used as equation 1 of the 2025 EPJ Plus paper; constants to be checked against
the paper, see docs/assumptions.md). Equivalently
N(D) = (1/B) [ (D/A) exp( (kappa / (2 e lam)) (rho*/D)^(1/kappa) ) ]^(1/lam).

Per configuration, the seeds share hyper-priors on log rho* and log kappa
(non-centred); the likelihood is Gaussian on log DA with a common noise.
The fit returns posteriors of DA at the target turns for every seed.
"""

from __future__ import annotations

import math

import numpy as np

A_CONST = 6.0
B_CONST = 8.0 / 7.0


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


def da_model(n_turns, rho, kappa, lam=0.5, a=A_CONST, b=B_CONST):
    """D(N) of the Lambert-W Nekhoroshev model (JAX arrays, broadcasting)."""
    jnp = _jax().numpy
    c = 2 * math.e * lam
    z = -(1 / c) * (rho / a) ** (1 / kappa) * (b * n_turns) ** (-lam / kappa)
    return rho / (-c * lambertw_m1(z)) ** kappa


def turns_of_da(da, rho, kappa, lam=0.5, a=A_CONST, b=B_CONST):
    """Inverse N(D) (NumPy), for tests."""
    return (1 / b) * ((da / a) * np.exp(kappa / (2 * math.e * lam) * (rho / da) ** (1 / kappa))) ** (1 / lam)


def _model(n_turns, log_da, mask, lam, log_scale):
    import numpyro
    import numpyro.distributions as dist

    jnp = _jax().numpy
    n_seeds = n_turns.shape[0]
    mu_r = numpyro.sample("mu_log_rho", dist.Normal(log_scale + math.log(10.0), 1.5))
    sd_r = numpyro.sample("sd_log_rho", dist.HalfNormal(0.3))
    mu_k = numpyro.sample("mu_log_kappa", dist.Normal(0.0, 0.7))
    sd_k = numpyro.sample("sd_log_kappa", dist.HalfNormal(0.3))
    noise = numpyro.sample("noise", dist.HalfNormal(0.1))
    with numpyro.plate("seeds", n_seeds):
        zr = numpyro.sample("z_log_rho", dist.Normal(0, 1))
        zk = numpyro.sample("z_log_kappa", dist.Normal(0, 1))
    rho = numpyro.deterministic("rho", jnp.exp(mu_r + sd_r * zr))
    kappa = numpyro.deterministic("kappa", jnp.exp(mu_k + sd_k * zk))
    pred = jnp.log(da_model(n_turns, rho[:, None], kappa[:, None], lam))
    numpyro.sample("obs", dist.Normal(pred, noise).mask(mask), obs=log_da)


def fit_configuration(series: list[tuple[np.ndarray, np.ndarray]], target_turns, lam=0.5,
                      chains=2, warmup=500, draws=500, seed=0, quantiles=(0.05, 0.5, 0.95)):
    """Fit one configuration.

    ``series``: one (turns, DA) pair per seed (DA <= 0 points are ignored).
    Returns per seed: posterior medians of rho* and kappa and the DA quantiles
    at ``target_turns`` (array (n_seeds, n_targets, n_quantiles)).
    """
    jax = _jax()
    jnp = jax.numpy
    from numpyro.infer import MCMC, NUTS

    m = max(len(t) for t, _ in series)
    n = np.ones((len(series), m))
    y = np.zeros((len(series), m))
    mask = np.zeros((len(series), m), bool)
    for i, (t, d) in enumerate(series):
        t, d = np.asarray(t, float), np.asarray(d, float)
        ok = (d > 0) & np.isfinite(d)
        n[i, : ok.sum()] = t[ok]
        y[i, : ok.sum()] = np.log(d[ok])
        mask[i, : ok.sum()] = True
    if not mask.any(axis=1).all():
        raise ValueError("a seed has no positive DA observation")
    log_scale = float(np.median(y[mask]))
    mcmc = MCMC(NUTS(_model, target_accept_prob=0.9), num_warmup=warmup, num_samples=draws,
                num_chains=chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), jnp.asarray(n), jnp.asarray(y), jnp.asarray(mask), lam,
             log_scale)
    post = mcmc.get_samples()
    rho, kappa = np.asarray(post["rho"]), np.asarray(post["kappa"])  # (draws, seeds)
    tt = jnp.asarray(np.asarray(target_turns, float))
    da = np.asarray(da_model(tt[None, None, :], jnp.asarray(rho)[..., None],
                             jnp.asarray(kappa)[..., None], lam))  # (draws, seeds, targets)
    return {
        "rho_median": np.median(rho, axis=0),
        "kappa_median": np.median(kappa, axis=0),
        "da_quantiles": np.moveaxis(np.quantile(da, quantiles, axis=0), 0, -1),
        "quantiles": np.asarray(quantiles),
        "n_divergent": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
    }
