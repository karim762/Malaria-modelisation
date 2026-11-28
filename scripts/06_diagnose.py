"""Diagnostics of the NUTS fit for one district: convergence, posterior
predictive checks, accuracy of trajectories and gradients on the posterior,
contraction, and the climatological R0.

    python scripts/06_diagnose.py [--district Ntcheu] [--variant main]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import arviz as az
import jax
import jax.flatten_util
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpyro.infer.util import initialize_model, unconstrain_fn

from malaria import fit
from malaria import forced as fm
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

ROOT = Path(__file__).resolve().parents[1]
FIG, RES, CACHE = ROOT / "figures", ROOT / "results", ROOT / "results" / "cache"
VARIANTS = {"main": dict(lag=0, constant_temperature=True),
            "degree_days": dict(lag=0, constant_temperature=False)}

PRIOR_SD = {"log_alpha": fit.LOG_ALPHA[1], "log_R_ref": 1.5, "log_g": 0.5, "log_inv_r": 0.45,
            "D": 15.0, "beta": 0.5, "log_tau": 0.6, "logit_rho": 1.0, "delay": 3.0}
TRACE = ["log_R_ref", "log_g", "log_inv_r", "log_tau", "logit_rho", "sigma"]


def load_chains(district, variant):
    files = sorted(CACHE.glob(f"{district}_{variant}_chain*.npz"))
    zs = [np.load(f) for f in files]
    post = {k[2:]: np.stack([z[k] for z in zs]) for k in zs[0].files if k.startswith("s_")}
    stats = {k[2:]: np.stack([z[k] for z in zs]) for k in zs[0].files if k.startswith("x_")}
    seconds = [float(z["seconds"]) for z in zs]
    return post, stats, seconds


def convergence(post, stats, seconds) -> tuple[dict, az.InferenceData]:
    scalars = {k: v for k, v in post.items() if v.ndim == 2}
    idata = az.from_dict({"posterior": scalars,
                          "sample_stats": {"diverging": stats["diverging"],
                                           "energy": stats["energy"],
                                           "n_steps": stats["num_steps"]}})
    summ = az.summary(idata, var_names=fit.GLOBALS, round_to="none")
    eps = az.summary(az.from_dict({"posterior": {"eps_year": post["eps_year"]}}),
                     round_to="none")
    bfmi = np.asarray(az.bfmi(idata)["energy"]).ravel()
    total = float(np.sum(seconds))
    out = {
        "chains": int(post["log_R_ref"].shape[0]), "draws_per_chain": int(post["log_R_ref"].shape[1]),
        "seconds_per_chain": [round(s) for s in seconds],
        "divergences": int(stats["diverging"].sum()),
        "mean_leapfrog_steps": float(stats["num_steps"].mean()),
        "e_bfmi_per_chain": np.round(bfmi, 3).tolist(),
        "max_r_hat_globals": float(summ["r_hat"].max()),
        "max_r_hat_yearly_innovations": float(eps["r_hat"].max()),
        "min_ess_bulk_globals": float(summ["ess_bulk"].min()),
        "min_ess_tail_globals": float(summ["ess_tail"].min()),
        "min_ess_bulk_yearly_innovations": float(eps["ess_bulk"].min()),
        "ess_bulk_per_second": (summ["ess_bulk"] / total).round(4).to_dict(),
        "summary": summ[["mean", "sd", "eti89_lb", "eti89_ub", "r_hat", "ess_bulk", "ess_tail"]]
        .astype(float).round(4).to_dict(orient="index"),
    }
    return out, idata


def trace_figure(post, district, variant):
    n = len(TRACE)
    fig, axes = plt.subplots(n, 2, figsize=(9, 1.45 * n), width_ratios=[2.2, 1],
                             constrained_layout=True)
    for i, k in enumerate(TRACE):
        v = post[k]
        for c in range(v.shape[0]):
            axes[i, 0].plot(v[c], color=pl.C1, lw=0.4, alpha=0.55)
        axes[i, 0].set_ylabel(k, fontsize=7)
        ranks = np.argsort(np.argsort(v.ravel())).reshape(v.shape)
        bins = np.linspace(0, v.size, 21)
        for c in range(v.shape[0]):
            h, _ = np.histogram(ranks[c], bins=bins)
            axes[i, 1].step(np.arange(20), h + c * v.shape[1] / 10, where="mid",
                            color=pl.C1, lw=0.8)
            axes[i, 1].axhline(v.shape[1] / 20 + c * v.shape[1] / 10, color=pl.NEUTRAL, lw=0.5)
        axes[i, 1].set_yticks([])
    axes[0, 0].set_title(f"{district}: traces, {post[TRACE[0]].shape[0]} chains overlaid")
    axes[0, 1].set_title("rank histograms, one row per chain")
    axes[-1, 0].set_xlabel("draw")
    axes[-1, 1].set_xlabel("rank bin")
    pl.save(fig, FIG / f"fit_{district.lower()}_{variant}_traces.png")


def replicate(post, data, rng, n=400):
    """Posterior predictive replicates of log cases (AR(1) Student residuals)."""
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in post.items()}
    idx = rng.choice(flat["log_m"].shape[0], size=n, replace=False)
    log_m = flat["log_m"][idx]
    phi, sigma, nu = flat["phi"][idx], flat["sigma"][idx], 1 + flat["nu_m1"][idx]
    T = log_m.shape[1]
    e = np.zeros((n, T))
    innov = sigma[:, None] * rng.standard_t(nu[:, None], size=(n, T))
    e[:, 0] = innov[:, 0] / np.sqrt(1 - phi ** 2)
    for t in range(1, T):
        e[:, t] = phi * e[:, t - 1] + innov[:, t]
    return log_m, log_m + e


def stats_of(logy, month):
    """Statistics compared between data and replicates."""
    prof = np.array([logy[..., month == m].mean(-1) for m in range(1, 13)])
    amp = np.exp(prof.max(0) - prof.min(0))
    d = np.diff(logy, axis=-1)
    lag1 = np.array([np.corrcoef(r[:-1], r[1:])[0, 1] for r in np.atleast_2d(logy - logy.mean(-1, keepdims=True))])
    med = np.median(np.abs(d), axis=-1)
    drops = (d < -4 * 1.4826 * med[..., None]).mean(-1)
    return {"seasonal_peak_trough": amp, "lag1_autocorrelation": lag1,
            "share_of_large_monthly_drops": drops,
            "min_log_cases": logy.min(-1), "max_log_cases": logy.max(-1)}


def ppc(post, data, inp, district, variant, rng) -> dict:
    log_m, rep = replicate(post, data, rng)
    y = np.asarray(data.log_y)
    mask = np.asarray(data.mask)
    month = pd.DatetimeIndex(inp.dates).month.to_numpy()[1:]
    obs = stats_of(y[mask], month[mask])
    reps = stats_of(rep[:, mask], month[mask])
    pvals = {k: float(np.mean(reps[k] >= np.squeeze(obs[k]))) for k in obs}
    cover = np.mean((y >= np.percentile(rep, 2.5, 0)) & (y <= np.percentile(rep, 97.5, 0)))
    cover_fit = np.mean(((y >= np.percentile(rep, 2.5, 0)) & (y <= np.percentile(rep, 97.5, 0)))[mask])

    t = inp.dates[1:]
    fig, ax = plt.subplots(figsize=(9, 3.6), constrained_layout=True)
    q = np.percentile(np.exp(rep), [2.5, 25, 50, 75, 97.5], axis=0)
    ax.fill_between(t, q[0], q[4], color=pl.C1, alpha=0.15, lw=0, label="predictive 95%")
    ax.fill_between(t, q[1], q[3], color=pl.C1, alpha=0.3, lw=0, label="predictive 50%")
    ax.plot(t, np.exp(np.median(log_m, 0)), color=pl.C1, lw=1.2, label="median of the model")
    ax.plot(t[mask], np.exp(y[mask]), "o", color=pl.TEXT, ms=2, label="observed")
    ax.plot(t[~mask], np.exp(y[~mask]), "o", mfc="none", color=pl.TEXT_2, ms=2.5,
            label="adjusted by providers (not fitted)")
    ax.set_yscale("log")
    ax.set_ylabel("cases per month")
    ax.set_title(f"{district}: posterior predictive check")
    ax.legend(loc="lower left", ncol=3, fontsize=7)
    pl.save(fig, FIG / f"fit_{district.lower()}_{variant}_ppc.png")
    return {"coverage_95_fitted_months": float(cover_fit), "coverage_95_all_months": float(cover),
            "observed": {k: float(np.squeeze(v)) for k, v in obs.items()},
            "replicates_q05_q50_q95": {k: np.percentile(v, [5, 50, 95]).round(3).tolist()
                                       for k, v in reps.items()},
            "posterior_predictive_p_values": pvals}


def accuracy(post, data, rng, n=20) -> dict:
    """Trajectories and gradients with 32 steps per month against 128 steps
    and against central finite differences, at posterior draws."""
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in post.items()}
    idx = rng.choice(flat["log_R_ref"].shape[0], size=n, replace=False)
    sites = fit.GLOBALS + ["eps_year"]
    traj, grad_rel, fd_rel = [], [], []
    pot = {}
    for S in (fm.SUBSTEPS, 128):
        info = initialize_model(jax.random.PRNGKey(0), fit.model, model_args=(data,),
                                model_kwargs={"substeps": S})
        pot[S] = (jax.jit(info.potential_fn), jax.jit(jax.grad(info.potential_fn)))
    for i in idx:
        params = {k: jnp.asarray(flat[k][i]) for k in sites}
        z = unconstrain_fn(fit.model, (data,), {"substeps": fm.SUBSTEPS}, params)
        g32, g128 = pot[fm.SUBSTEPS][1](z), pot[128][1](z)
        v32 = jax.flatten_util.ravel_pytree(g32)[0]
        v128 = jax.flatten_util.ravel_pytree(g128)[0]
        grad_rel.append(float(jnp.linalg.norm(v32 - v128) / jnp.linalg.norm(v128)))
        flat_z, unravel = jax.flatten_util.ravel_pytree(z)
        f = lambda v: pot[fm.SUBSTEPS][0](unravel(v))
        h = 1e-5
        fd = np.array([(f(flat_z.at[j].add(h)) - f(flat_z.at[j].add(-h))) / (2 * h)
                       for j in range(len(flat_z))])
        fd_rel.append(float(np.linalg.norm(np.asarray(v32) - fd) / np.linalg.norm(fd)))
        th = fit.theta_from(params["log_alpha"], params["log_R_ref"], params["log_g"],
                            params["log_inv_r"], params["D"], params["beta"],
                            params["log_tau"], data.temp_ref)
        u = fit.yearly_level(params["eps_year"], flat["sigma_year"][i], len(data.days))
        rho = jax.nn.sigmoid(params["logit_rho"])
        a = fit.log_median_cases(th, u, rho, params["delay"], data, fm.SUBSTEPS)
        b = fit.log_median_cases(th, u, rho, params["delay"], data, 128)
        traj.append(float(jnp.max(jnp.abs(a - b))))
    return {"n_draws": n,
            "log_median_cases_max_error_32_vs_128": {"median": float(np.median(traj)),
                                                     "max": float(np.max(traj))},
            "gradient_relative_error_32_vs_128": {"median": float(np.median(grad_rel)),
                                                  "max": float(np.max(grad_rel))},
            "gradient_relative_error_ad_vs_finite_differences": {
                "median": float(np.median(fd_rel)), "max": float(np.max(fd_rel))}}


def derived(post, data, inp, rng, n=100) -> dict:
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in post.items()}
    idx = rng.choice(flat["log_R_ref"].shape[0], size=n, replace=False)
    r0 = []
    for i in idx:
        th = fit.theta_from(*(float(flat[k][i]) for k in
                              ("log_alpha", "log_R_ref", "log_g", "log_inv_r", "D", "beta",
                               "log_tau")), data.temp_ref)
        th = fm.Theta(*(float(x) for x in th))      # plain floats: the R0 code loops in Python
        r0.append(fm.climatological_r0(th, inp.clim_days, inp.clim_z,
                                       np.asarray(data.clim_temp), h=1.0))
    r0 = np.array(r0)
    q = lambda v: np.percentile(v, [5, 50, 95]).round(3).tolist()
    contraction = {k: round(float(1 - np.var(flat[k]) / s ** 2), 3) for k, s in PRIOR_SD.items()}
    return {
        "climatological_r0_q05_q50_q95": q(r0), "p_climatological_r0_below_1": float(np.mean(r0 < 1)),
        "R_M_reference_q05_q50_q95": q(np.exp(flat["log_R_ref"])),
        "mosquito_death_rate_g_q05_q50_q95": q(np.exp(flat["log_g"])),
        "duration_of_infection_days_q05_q50_q95": q(np.exp(flat["log_inv_r"])),
        "breeding_site_memory_days_q05_q50_q95": q(np.exp(flat["log_tau"])),
        "reporting_fraction_q05_q50_q95": q(1 / (1 + np.exp(-flat["logit_rho"]))),
        "contraction_vs_prior": contraction,
        "posterior_correlation_logR_logalpha": float(np.corrcoef(flat["log_R_ref"], flat["log_alpha"])[0, 1]),
        "posterior_correlation_logR_logitrho": float(np.corrcoef(flat["log_R_ref"], flat["logit_rho"])[0, 1]),
    }, r0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", default="Ntcheu")
    ap.add_argument("--variant", default="main", choices=list(VARIANTS))
    args = ap.parse_args()
    pl.setup()
    rng = np.random.default_rng(1)
    v = VARIANTS[args.variant]
    inp = district_inputs(load_panel(), args.district, lag=v["lag"])
    data = fit.make_data(inp, constant_temperature=v["constant_temperature"])
    post, stats, seconds = load_chains(args.district, args.variant)

    t0 = time.time()
    conv, idata = convergence(post, stats, seconds)
    trace_figure(post, args.district, args.variant)
    out = {"district": args.district, "variant": args.variant, "convergence": conv,
           "posterior_predictive": ppc(post, data, inp, args.district, args.variant, rng)}
    print(f"convergence and ppc: {time.time() - t0:.0f} s", flush=True)
    out["numerical_accuracy_on_posterior"] = accuracy(post, data, rng)
    print(f"accuracy: {time.time() - t0:.0f} s", flush=True)
    out["derived"], r0 = derived(post, data, inp, rng)
    print(f"derived: {time.time() - t0:.0f} s", flush=True)
    np.save(CACHE / f"{args.district}_{args.variant}_r0_clim.npy", r0)
    name = RES / f"fit_{args.district.lower()}_{args.variant}.json"
    with open(name, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "convergence"}, indent=2, default=float))
    print(json.dumps({k: v for k, v in conv.items() if k != "summary"}, indent=2))


if __name__ == "__main__":
    main()
