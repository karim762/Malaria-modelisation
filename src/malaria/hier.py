"""Hierarchical model over districts (docs/hierarchical.md).

Each district has the single-district model of `fit.py`. Parameters that one
district's data inform (Section 10 of docs/inference.md) vary by district with
partial pooling, in non-centred form, theta_i = mu + s * eta_i with
eta_i ~ N(0, 1): log R_ref, log g, beta, log tau, logit rho, log sigma.
Parameters that one district does not inform, or that are properties of the
parasite and of the human host, are shared: alpha = ac, the degree-days D,
the reporting delay, the duration of infection 1/r, phi and nu, and the
scale of the yearly random walk.

The dynamics of all districts are integrated at once with jax.vmap over the
district axis of `fit.log_median_cases`.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax.scipy.special import logit
from numpyro.distributions import constraints

from . import fit
from . import forced as fm
from .inputs import district_inputs

# hyperpriors: (location of mu, scale of mu, scale of the half-normal on s)
HYPER = {
    "log_R_ref": (np.log(30.0), 1.5, 0.75),
    "log_g": (np.log(0.16), 0.5, 0.25),
    "beta": (0.5, 0.5, 0.3),
    "log_tau": (np.log(14.0), 0.6, 0.3),
    "logit_rho": (float(logit(0.2)), 1.0, 0.5),
    "log_sigma": (np.log(0.2), 0.5, 0.3),
}
DISTRICT_PARAMS = list(HYPER)
SHARED = ["log_alpha", "log_inv_r", "D", "delay", "sigma_year", "phi", "nu_m1"]
GLOBALS = SHARED + [f"mu_{k}" for k in HYPER] + [f"s_{k}" for k in HYPER]


def dense_blocks(centred=(), mass: str = "blocks"):
    """Structure of the mass matrix; the yearly innovations are diagonal except
    with "full".

    - "diag": diagonal;
    - "blocks": dense over the global parameters, dense over the district
      effects, separately;
    - "merged": one dense block over the global parameters and the district
      effects, which captures eta_i = (theta_i - mu) / s when the data fix
      theta_i;
    - "full": dense over everything.
    Which works best was not settled by short trials (docs/hierarchical.md,
    Section 4)."""
    eff = (("eta",) if len(centred) < len(HYPER) else ()) + (("theta",) if centred else ())
    if mass == "diag":
        return []
    if mass == "blocks":
        return [tuple(GLOBALS)] + [(e,) for e in eff]
    if mass == "merged":
        return [tuple(GLOBALS) + eff]
    if mass == "full":
        return True
    raise ValueError(mass)


class Panel(NamedTuple):
    names: tuple
    data: fit.Data        # every field has a leading district axis


def make_panel(panel: pd.DataFrame, names=None, train_end: str | None = None,
               exclude_adjusted: bool = True) -> Panel:
    """Stacked inputs, incubation period at each district's mean temperature
    (the fitted version of docs/inference.md, Section 10). Rainfall
    standardisation and climatology use months up to `train_end` only."""
    names = tuple(sorted(panel["name"].unique())) if names is None else tuple(names)
    ds = []
    for n in names:
        inp = district_inputs(panel, n, lag=0, train_end=train_end)
        ds.append(fit.make_data(inp, exclude_adjusted=exclude_adjusted,
                                constant_temperature=True))
    stacked = fit.Data(*(jnp.stack([jnp.asarray(getattr(d, f)) for d in ds])
                         for f in fit.Data._fields))
    return Panel(names=names, data=stacked)


def district_thetas(log_alpha, log_R_ref, log_g, log_inv_r, D, beta, log_tau, temp_ref):
    """Theta with one entry per district (shared parameters broadcast)."""
    return jax.vmap(fit.theta_from, in_axes=(None, 0, 0, None, None, 0, 0, 0))(
        log_alpha, log_R_ref, log_g, log_inv_r, D, beta, log_tau, temp_ref)


@partial(jax.jit, static_argnames="substeps")
def log_median_cases(th, latent, rho, delay, d: fit.Data, substeps: int = fm.SUBSTEPS):
    return jax.vmap(partial(fit.log_median_cases, substeps=substeps),
                    in_axes=(0, 0, 0, None, 0))(th, latent, rho, delay, d)


def district_values(params, centred=(), common=()) -> dict:
    """District parameters: theta_i = mu + s * eta_i for the non-centred ones,
    the sampled values for the centred ones, mu for every district for the
    common ones."""
    n = params["eps_year"].shape[0]
    nc = [k for k in HYPER if k not in centred and k not in common]
    out = {k: params[f"mu_{k}"] + params[f"s_{k}"] * params["eta"][:, j]
           for j, k in enumerate(nc)}
    out.update({k: params["theta"][:, j]
                for j, k in enumerate(k for k in HYPER if k in centred and k not in common)})
    out.update({k: jnp.full(n, params[f"mu_{k}"]) for k in common})
    return out


def global_sites(common=()) -> list:
    """Global sample sites; a common district parameter has mu_k but no s_k."""
    return SHARED + [f"mu_{k}" for k in HYPER] + [f"s_{k}" for k in HYPER if k not in common]


def predict_log_m(params, d: fit.Data, substeps: int = fm.SUBSTEPS, centred=(), common=()):
    """Monthly log median reported cases, shape (district, month), from the
    sampled sites (global parameters, eta or theta, eps_year)."""
    v = district_values(params, centred, common)
    n_months = d.z.shape[1]
    u = jax.vmap(fit.yearly_level, in_axes=(0, None, None))(
        params["eps_year"], params["sigma_year"], n_months)
    th = district_thetas(params["log_alpha"], v["log_R_ref"], v["log_g"], params["log_inv_r"],
                         params["D"], v["beta"], v["log_tau"], d.temp_ref)
    return log_median_cases(th, u, jax.nn.sigmoid(v["logit_rho"]), params["delay"], d,
                            substeps=substeps)


def model(p: Panel, substeps: int = fm.SUBSTEPS, centred=(), common=()):
    """centred: district parameters sampled in centred form,
    theta_i ~ N(mu, s^2) (site "theta"); common: district parameters given one
    value for all districts (mu_k, with the prior of mu_k, and no s_k); the
    others are non-centred (site "eta")."""
    d = p.data
    n, n_months = d.z.shape
    prm = {}
    prm["log_alpha"] = numpyro.sample("log_alpha", dist.Normal(*fit.LOG_ALPHA))
    prm["log_inv_r"] = numpyro.sample("log_inv_r", dist.Normal(np.log(160.0), 0.45))
    prm["D"] = numpyro.sample("D", dist.TruncatedNormal(111.0, 15.0, low=60.0))
    prm["delay"] = numpyro.sample("delay", dist.TruncatedNormal(14.0, 3.0, low=5.0, high=25.0))
    phi = numpyro.sample("phi", dist.Uniform(-1.0, 1.0))
    nu_m1 = numpyro.sample("nu_m1", dist.ImproperUniform(constraints.positive, (), ()))
    nu = numpyro.deterministic("nu", 1.0 + nu_m1)
    numpyro.factor("nu_prior", dist.Gamma(2.0, 0.1).log_prob(nu) - fit.NU_LOG_MASS)

    for k, (loc, scale, s_scale) in HYPER.items():
        prm[f"mu_{k}"] = numpyro.sample(f"mu_{k}", dist.Normal(loc, scale))
        if k not in common:
            prm[f"s_{k}"] = numpyro.sample(f"s_{k}", dist.HalfNormal(s_scale))
    nc = [k for k in HYPER if k not in centred and k not in common]
    c = [k for k in HYPER if k in centred and k not in common]
    # one site per form, shape (district, parameter), so that the sampler can
    # use one dense mass-matrix block for each
    if nc:
        prm["eta"] = numpyro.sample("eta", dist.Normal(0, 1).expand([n, len(nc)]).to_event(2))
    if c:
        loc = jnp.stack([prm[f"mu_{k}"] for k in c])
        sc = jnp.stack([prm[f"s_{k}"] for k in c])
        prm["theta"] = numpyro.sample("theta", dist.Normal(loc, sc).expand([n, len(c)])
                                      .to_event(2))
    prm["sigma_year"] = numpyro.sample("sigma_year", dist.HalfNormal(0.3))
    prm["eps_year"] = numpyro.sample(
        "eps_year", dist.Normal(0, 1).expand([n, n_months // 12]).to_event(2))

    v = district_values(prm, centred, common)
    for k in HYPER:
        numpyro.deterministic(k, v[k])
    log_m = numpyro.deterministic("log_m", predict_log_m(prm, d, substeps, centred, common))
    resid = d.log_y - log_m
    sigma = jnp.exp(v["log_sigma"])
    ll = jax.vmap(fit.ar1_student_loglik, in_axes=(0, 0, None, 0, None))(
        resid, d.mask, phi, sigma, nu)
    numpyro.deterministic("log_lik_district", ll)
    numpyro.factor("log_lik", jnp.sum(ll))
