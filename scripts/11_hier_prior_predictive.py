"""Prior predictive check of the hierarchical model over the 27 districts.

Draws the hyperparameters, the district effects and the yearly innovations
from the priors, simulates monthly cases (AR(1) Student-t residuals), and
compares statistics that the hyperpriors control with the observed values:
the spread of mean incidence across districts, the seasonal peak-to-trough
ratio, and the share of districts in which transmission dies out.

Writes results/hier_prior_predictive.json and figures/hier_prior_predictive.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
from numpyro.infer import Predictive
from scipy import stats

from malaria import hier
from malaria import plotting as pl
from malaria.data import load_panel

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
N_DRAWS, BATCH = 400, 25


def district_stats(log_y, pop, months):
    """Per district: mean log incidence (cases per 1,000 per month) and the
    peak-to-trough ratio of the geometric mean seasonal profile."""
    inc = log_y - np.log(pop[..., 1:]) + np.log(1000.0)
    mean = np.nanmean(inc, axis=-1)
    prof = np.stack([np.nanmean(np.where(months == m, inc, np.nan), axis=-1)
                     for m in range(1, 13)], axis=-1)
    return mean, np.exp(prof.max(-1) - prof.min(-1))


def summary(mean, ratio):
    ok = np.isfinite(mean)
    return {"sd_mean_log_incidence": float(np.std(mean[ok])) if ok.sum() > 1 else np.nan,
            "range_mean_log_incidence": float(np.ptp(mean[ok])) if ok.any() else np.nan,
            "median_seasonal_ratio": float(np.median(ratio[ok])) if ok.any() else np.nan,
            "share_extinct": float(1 - ok.mean())}


def main() -> None:
    pl.setup()
    panel = load_panel()
    p = hier.make_panel(panel)
    d = p.data
    n, T = d.z.shape
    months = (np.arange(1, T) % 12) + 1          # series starts in January
    rng = np.random.default_rng(20261128)
    g = stats.gamma(a=2.0, scale=10.0)

    obs_mean, obs_ratio = district_stats(np.where(d.mask, d.log_y, np.nan), np.asarray(d.pop),
                                         months)
    observed = summary(obs_mean, obs_ratio)

    sims, per_district = [], []
    for b in range(N_DRAWS // BATCH):
        # nu has an improper base measure in the model: drawn here, then conditioned
        nu_m1 = g.ppf(rng.uniform(g.cdf(1.0), 1.0, BATCH)) - 1.0
        out = {}
        for j in range(BATCH):
            cond = numpyro.handlers.condition(hier.model, {"nu_m1": jnp.asarray(nu_m1[j])})
            dr = Predictive(cond, num_samples=1)(jax.random.PRNGKey(1000 * b + j), p)
            for k in ("log_m", "log_sigma", "phi"):
                out.setdefault(k, []).append(np.asarray(dr[k][0]))
        for j in range(BATCH):
            log_m, sigma = out["log_m"][j], np.exp(out["log_sigma"][j])
            phi, nu = float(out["phi"][j]), 1 + nu_m1[j]
            innov = sigma[:, None] * rng.standard_t(nu, size=(n, T - 1))
            e = np.zeros((n, T - 1))
            e[:, 0] = innov[:, 0] / np.sqrt(1 - phi ** 2)
            for t in range(1, T - 1):
                e[:, t] = phi * e[:, t - 1] + innov[:, t]
            log_y = np.where(np.asarray(d.mask), log_m + e, np.nan)
            mean, ratio = district_stats(log_y, np.asarray(d.pop), months)
            sims.append(summary(mean, ratio))
            per_district.append(mean)
        print(f"batch {b + 1}/{N_DRAWS // BATCH}", flush=True)

    res = {"n_draws": N_DRAWS, "observed": observed, "prior": {}}
    for k in observed:
        v = np.array([s[k] for s in sims], float)
        v_ok = v[np.isfinite(v)]
        res["prior"][k] = {"q05_q50_q95": np.percentile(v_ok, [5, 50, 95]).round(3).tolist(),
                           "share_below_observed": float(np.mean(v_ok < observed[k])),
                           "n_finite": int(v_ok.size)}
    pd_mean = np.array(per_district)
    res["district_mean_log_incidence"] = {
        "observed_range": [float(obs_mean.min()), float(obs_mean.max())],
        "prior_q025_q975_pooled": np.nanpercentile(pd_mean[np.isfinite(pd_mean)],
                                                   [2.5, 97.5]).round(3).tolist()}
    with open(RES / "hier_prior_predictive.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6), constrained_layout=True)
    titles = {"sd_mean_log_incidence": "spread across districts\n(sd of mean log incidence)",
              "range_mean_log_incidence": "range across districts\n(of mean log incidence)",
              "median_seasonal_ratio": "seasonal peak / trough\n(median over districts)",
              "share_extinct": "districts where\ntransmission dies out"}
    for ax, k in zip(axes, titles):
        v = np.array([s[k] for s in sims], float)
        v = v[np.isfinite(v)]
        bins = np.linspace(0, 1, 28) if k == "share_extinct" else 30
        if k == "median_seasonal_ratio":
            v = np.log(v)
            ax.set_xlabel("log ratio")
        ax.hist(v, bins=bins, color=pl.C1, alpha=0.85)
        o = np.log(observed[k]) if k == "median_seasonal_ratio" else observed[k]
        ax.axvline(o, color=pl.TEXT, lw=1.2)
        ax.set_title(titles[k], fontsize=8)
        ax.set_yticks([])
    axes[0].text(0.98, 0.95, "line: observed", transform=axes[0].transAxes, ha="right",
                 va="top", fontsize=7, color=pl.TEXT_2)
    pl.save(fig, FIG / "hier_prior_predictive.png")


if __name__ == "__main__":
    main()
