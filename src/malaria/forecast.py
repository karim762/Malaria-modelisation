"""Forecasts from the district model, baselines and scores (docs/forecasting.md).

Everything here takes a panel already cut at the forecast origin, so that no
function can see a month after it; the forecast months are added back with
inputs known at the origin only.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import fit
from .data import census_population

KNOWN_ANCHORS = ("census_2008", "census_2018")


def cut_panel(panel: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Months strictly before the origin, with the population recomputed from the
    2008 and 2018 censuses only (the 2023 projection was published later)."""
    p = panel[panel["date"] < pd.Timestamp(origin)].copy()
    p["pop"] = census_population(p["date"], p["name"], anchors=KNOWN_ANCHORS)
    return p


def future_population(panel_cut: pd.DataFrame, name: str, horizon: int) -> np.ndarray:
    """Population of the forecast months, extrapolated from the 2008-2018 growth."""
    last = panel_cut[panel_cut["name"] == name]["date"].max()
    dates = pd.Series(pd.date_range(last + pd.offsets.MonthBegin(1), periods=horizon,
                                    freq="MS"))
    return census_population(dates, pd.Series([name] * horizon), anchors=KNOWN_ANCHORS)


def extend_data(d: fit.Data, months_future: np.ndarray, pop_future: np.ndarray,
                z_future: np.ndarray | None = None) -> fit.Data:
    """Training data followed by `len(months_future)` forecast months.

    Rainfall in the forecast months is the training climatology unless z_future
    is given (the "oracle" variant, which uses the observed rainfall standardised
    with the training mean and standard deviation)."""
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[months_future - 1]
    z_f = np.asarray(d.clim_z)[months_future - 1] if z_future is None else z_future
    h = len(months_future)
    return fit.Data(days=jnp.concatenate([d.days, jnp.asarray(days)]),
                    z=jnp.concatenate([d.z, jnp.asarray(z_f)]),
                    temp=jnp.concatenate([d.temp, jnp.full(h, d.temp[-1])]),
                    pop=jnp.concatenate([d.pop, jnp.asarray(pop_future)]),
                    log_y=jnp.concatenate([d.log_y, jnp.full(h, jnp.nan)]),
                    mask=jnp.concatenate([d.mask, jnp.zeros(h, bool)]),
                    clim_days=d.clim_days, clim_z=d.clim_z, clim_temp=d.clim_temp,
                    temp_ref=d.temp_ref)


def yearly_level_forecast(eps_train, sigma, n_train, n_total, eps_future):
    """Yearly level over training and forecast months.

    The training months keep exactly the values of the fit (fit.yearly_level:
    knots centred over the training knots only, the months after the last
    mid-year knot held at its value). Later knots, at months 12 k + 5.5, continue
    the random walk from the last training knot with innovations eps_future and
    are not centred again; the forecast months interpolate linearly from the
    last training month to these knots."""
    u_train = fit.yearly_level(eps_train, sigma, n_train)
    knots = jnp.cumsum(sigma * eps_train)
    last_knot = knots[-1] - jnp.mean(knots)
    k0 = len(eps_train)
    future = last_knot + jnp.cumsum(sigma * eps_future)
    x_pts = jnp.concatenate([jnp.array([n_train - 1.0]),
                             12.0 * jnp.arange(k0, k0 + len(eps_future)) + 5.5])
    y_pts = jnp.concatenate([u_train[-1:], future])
    u_future = jnp.interp(jnp.arange(n_train, n_total, dtype=float), x_pts, y_pts)
    return jnp.concatenate([u_train, u_future])


def simulate_paths(th, eps_train, sigma_year, rho, delay, d_ext: fit.Data, n_train: int,
                   last_resid: float, phi: float, sigma: float, nu: float, n_draws: int,
                   key, substeps: int = 32) -> np.ndarray:
    """Draws of log reported cases in the forecast months, shape (n_draws, horizon).

    Uncertainty from future yearly levels and from AR(1) Student-t residuals
    started at the last observed residual; parameters are fixed at the mode."""
    n_total = int(d_ext.days.shape[0])
    horizon = n_total - n_train
    n_future_knots = n_total // 12 - len(eps_train) + 2
    k1, k2 = jax.random.split(key)
    eps_f = jax.random.normal(k1, (n_draws, n_future_knots))

    def one(e):
        u = yearly_level_forecast(eps_train, sigma_year, n_train, n_total, e)
        return fit.log_median_cases(th, u, rho, delay, d_ext, substeps=substeps)[-horizon:]

    log_m = jax.vmap(one)(eps_f)
    innov = sigma * jax.random.t(k2, nu, (n_draws, horizon))

    def ar(prev, x):
        e = phi * prev + x
        return e, e

    _, resid = jax.lax.scan(ar, jnp.full(n_draws, last_resid), innov.T)
    return np.asarray(log_m + resid.T)


# ---------------------------------------------------------------- baselines

def seasonal_naive(y_train: np.ndarray, horizon: int, n_draws: int, rng) -> np.ndarray:
    """log(1 + Y) of the same month one year earlier, plus a resampled
    year-on-year change from the training months; shape (n_draws, horizon)."""
    x = np.log1p(y_train)
    diffs = (x[12:] - x[:-12])
    diffs = diffs[np.isfinite(diffs)]
    base = np.array([x[len(x) - 12 + (h % 12)] for h in range(horizon)])
    return base[None, :] + rng.choice(diffs, size=(n_draws, horizon))


SARIMA_ORDERS = [((1, 0, 0), (0, 1, 1, 12)), ((1, 0, 1), (0, 1, 1, 12)),
                 ((2, 0, 0), (0, 1, 1, 12)), ((1, 0, 0), (1, 1, 0, 12))]


def sarima(y_train: np.ndarray, horizon: int):
    """SARIMA on log(1 + Y), order chosen by AIC among SARIMA_ORDERS; returns the
    Gaussian predictive mean and standard deviation, and the order."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    x = np.log1p(y_train)
    best = None
    for order, seasonal in SARIMA_ORDERS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(x, order=order, seasonal_order=seasonal,
                          trend="n").fit(disp=False)
        if best is None or res.aic < best[0]:
            best = (res.aic, res, (order, seasonal))
    f = best[1].get_forecast(horizon)
    return np.asarray(f.predicted_mean), np.sqrt(np.asarray(f.var_pred_mean)), best[2]


# ---------------------------------------------------------------- scores

def crps_samples(samples: np.ndarray, y: float) -> float:
    """CRPS of an ensemble, E|X - y| - E|X - X'| / 2 (exact for the ensemble)."""
    x = np.sort(samples)
    n = len(x)
    term1 = np.mean(np.abs(x - y))
    term2 = np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2
    return float(term1 - term2)


def crps_gaussian(mu: float, sd: float, y: float) -> float:
    from scipy.stats import norm
    z = (y - mu) / sd
    return float(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))
