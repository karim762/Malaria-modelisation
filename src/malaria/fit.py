"""Bayesian model for one district (docs/inference.md, Section 10).

The sampler works in the coordinates in which the priors are independent:
log alpha, log R_ref, log g, log(1/r), D, beta, logit rho, delay. Two latent
components describe what the climate does not:

- interannual: a yearly level of log emergence, a first-order random walk over
  19 knots (one per year, at mid-year), interpolated linearly between months
  and centred so that R_ref refers to the average level;
- monthly: AR(1) residuals on the log scale with Student-t innovations, which
  are integrated analytically in the likelihood.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logit
from numpyro.distributions import constraints
from scipy import stats

from . import forced as fm
from .inputs import Inputs

SPIN_UP_YEARS = 3
NU_LOG_MASS = float(np.log(stats.gamma(a=2.0, scale=10.0).sf(1.0)))

# log alpha = log a + log c with a ~ logN(log 0.33, 0.35), c ~ logN(log 0.3, 0.5)
LOG_ALPHA = (np.log(0.33 * 0.3), float(np.hypot(0.35, 0.5)))


class Data(NamedTuple):
    days: jnp.ndarray
    z: jnp.ndarray
    temp: jnp.ndarray
    pop: jnp.ndarray
    log_y: jnp.ndarray       # log cases, months 1.. (month 0 has no delayed value)
    mask: jnp.ndarray        # months entering the likelihood
    clim_days: jnp.ndarray
    clim_z: jnp.ndarray
    clim_temp: jnp.ndarray
    temp_ref: float


def make_data(inp: Inputs, exclude_adjusted: bool = True,
              constant_temperature: bool = False) -> Data:
    """constant_temperature: use the mean temperature in every month, so that the
    incubation period no longer varies with the season."""
    mask = np.ones(len(inp.days) - 1, bool)
    if exclude_adjusted:
        mask &= ~inp.adjusted[1:]
    temp = np.full(len(inp.temp), inp.clim_temp.mean()) if constant_temperature else inp.temp
    clim_temp = (np.full(12, inp.clim_temp.mean()) if constant_temperature
                 else inp.clim_temp)
    return Data(days=jnp.asarray(inp.days), z=jnp.asarray(inp.z),
                temp=jnp.asarray(temp), pop=jnp.asarray(inp.pop),
                log_y=jnp.asarray(np.log(inp.cases[1:])), mask=jnp.asarray(mask),
                clim_days=jnp.asarray(inp.clim_days), clim_z=jnp.asarray(inp.clim_z),
                clim_temp=jnp.asarray(clim_temp), temp_ref=float(inp.clim_temp.mean()))


def theta_from(log_alpha, log_R_ref, log_g, log_inv_r, D, beta, log_tau, temp_ref) -> fm.Theta:
    alpha, R_ref, g, r = jnp.exp(log_alpha), jnp.exp(log_R_ref), jnp.exp(log_g), jnp.exp(-log_inv_r)
    kap = fm.kappa(temp_ref, D)
    P = (kap / (kap + g)) ** fm.K
    lam = R_ref * r * g ** 2 / (alpha * P)
    return fm.Theta(alpha=alpha, lam=lam, g=g, r=r, D=D, beta=beta, tau=jnp.exp(log_tau))


THETA_SITES = ("log_alpha", "log_R_ref", "log_g", "log_inv_r", "D", "beta", "log_tau")


def theta_at_mode(values: dict, fixed: dict, temp_ref) -> fm.Theta:
    """Theta of a model conditioned on `fixed` (numpyro.handlers.condition), at
    the free values `values`.

    constrain_fn does not return conditioned sites, so they must come from
    `fixed`, the values the model was conditioned on. Taking them from anywhere
    else, e.g. 1/r of the calibration when the model was conditioned on another
    1/r, gives an emergence rate lam that does not match the fitted model."""
    v = {**fixed, **{k: values[k] for k in THETA_SITES if k in values}}
    th = theta_from(*(v[k] for k in THETA_SITES), temp_ref)
    return fm.Theta(*(float(x) for x in th))


def yearly_level(eps, sigma, n_months):
    """Centred random walk over yearly knots, interpolated to months.

    Knot k sits at month 12 k + 5.5 (mid-year); months before the first or after
    the last knot take the nearest knot value."""
    knots = jnp.cumsum(sigma * eps)
    knots = knots - jnp.mean(knots)
    pos = (jnp.arange(n_months) - 5.5) / 12.0
    return jnp.interp(pos, jnp.arange(len(knots)), knots)


def ar1_student_loglik(resid, valid, phi, sigma, nu):
    """Log-likelihood of AR(1) residuals with Student-t innovations.

    A month whose predecessor is not observed (start of the series, or after the
    excluded months) is given a Student-t with the stationary scale
    sigma / sqrt(1 - phi^2): an approximation, since the stationary law of an
    AR(1) with Student innovations is not Student-t."""
    prev = jnp.concatenate([jnp.zeros(1), resid[:-1]])
    prev_valid = jnp.concatenate([jnp.zeros(1, bool), valid[:-1]])
    innov = resid - phi * prev
    lp_cond = dist.StudentT(nu, 0.0, sigma).log_prob(innov)
    lp_stat = dist.StudentT(nu, 0.0, sigma / jnp.sqrt(1 - phi ** 2)).log_prob(resid)
    lp = jnp.where(prev_valid, lp_cond, lp_stat)
    return jnp.sum(jnp.where(valid, lp, 0.0))


def log_median_cases(th: fm.Theta, latent, rho, delay, d: Data, substeps=fm.SUBSTEPS):
    u0 = fm.spin_up(th, d.clim_days, d.clim_z, d.clim_temp, years=SPIN_UP_YEARS)
    w, _ = fm.simulate_cumulative(th, d.days, d.z, d.temp, latent, u0, substeps=substeps)
    reported = fm.delayed_incidence(w, d.days, delay)[1:]
    return jnp.log(rho * d.pop[1:] * reported)


def model(d: Data, substeps: int = fm.SUBSTEPS):
    log_alpha = numpyro.sample("log_alpha", dist.Normal(*LOG_ALPHA))
    log_R_ref = numpyro.sample("log_R_ref", dist.Normal(np.log(30.0), 1.5))
    log_g = numpyro.sample("log_g", dist.Normal(np.log(0.16), 0.5))
    log_inv_r = numpyro.sample("log_inv_r", dist.Normal(np.log(160.0), 0.45))
    D = numpyro.sample("D", dist.TruncatedNormal(111.0, 15.0, low=60.0))
    beta = numpyro.sample("beta", dist.Normal(0.5, 0.5))
    log_tau = numpyro.sample("log_tau", dist.Normal(np.log(14.0), 0.6))
    logit_rho = numpyro.sample("logit_rho", dist.Normal(logit(0.2), 1.0))
    delay = numpyro.sample("delay", dist.TruncatedNormal(14.0, 3.0, low=5.0, high=25.0))

    n_years = len(d.days) // 12
    sigma_year = numpyro.sample("sigma_year", dist.HalfNormal(0.3))
    eps_year = numpyro.sample("eps_year", dist.Normal(0, 1).expand([n_years]).to_event(1))
    u = numpyro.deterministic("u", yearly_level(eps_year, sigma_year, len(d.days)))

    sigma = numpyro.sample("sigma", dist.HalfNormal(0.3))
    phi = numpyro.sample("phi", dist.Uniform(-1.0, 1.0))
    # nu ~ Gamma(2, rate 0.1) truncated to nu > 1 (finite mean of log(1 + Y))
    nu_m1 = numpyro.sample("nu_m1", dist.ImproperUniform(constraints.positive, (), ()))
    nu = numpyro.deterministic("nu", 1.0 + nu_m1)
    numpyro.factor("nu_prior", dist.Gamma(2.0, 0.1).log_prob(nu) - NU_LOG_MASS)

    th = theta_from(log_alpha, log_R_ref, log_g, log_inv_r, D, beta, log_tau, d.temp_ref)
    log_m = numpyro.deterministic(
        "log_m", log_median_cases(th, u, jax.nn.sigmoid(logit_rho), delay, d, substeps))
    resid = d.log_y - log_m
    numpyro.factor("log_lik", ar1_student_loglik(resid, d.mask, phi, sigma, nu))


GLOBALS = ["log_alpha", "log_R_ref", "log_g", "log_inv_r", "D", "beta", "log_tau", "logit_rho",
           "delay", "sigma_year", "sigma", "phi", "nu_m1"]
