"""Profiles and prior sensitivity for the Ntcheu fit (main variant).

1. Profiles of the log posterior density, on the sampler's unconstrained
   scale, for log R_ref, logit rho and log(1/r): at each grid value the other
   32 coordinates (yearly innovations included) are maximised by L-BFGS from
   two starts (warm start along the grid, and a random posterior draw). The
   prior on the profiled coordinate is removed. A second mode would show up
   as a second local maximum or a shoulder.
2. Climatological R0 for 800 posterior draws, then Pareto-smoothed
   importance reweighting to alternative priors on log R_ref.

Writes results/sensitivity_ntcheu.json and figures/sensitivity_ntcheu.png.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from arviz_stats.base import array_stats
from numpyro.infer.util import initialize_model, unconstrain_fn
from scipy import optimize, stats

from malaria import fit
from malaria import forced as fm
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, CACHE = ROOT / "results", ROOT / "figures", ROOT / "results" / "cache"
SITES = fit.GLOBALS + ["eps_year"]
PROFILES = {
    "log_R_ref": (np.linspace(0.3, 4.0, 15), stats.norm(np.log(30.0), 1.5)),
    "logit_rho": (np.linspace(-4.5, 1.0, 12), stats.norm(np.log(0.2 / 0.8), 1.0)),
    "log_inv_r": (np.linspace(2.0, 6.5, 19), stats.norm(np.log(160.0), 0.45)),
}
TRACKED = ["log_R_ref", "logit_rho", "log_inv_r", "log_g", "log_alpha", "beta", "log_tau"]
BASE_PRIOR = stats.norm(np.log(30.0), 1.5)
ALT_PRIORS = {
    "baseline N(log 30, 1.5)": BASE_PRIOR,
    "wider N(log 30, 3)": stats.norm(np.log(30.0), 3.0),
    "low N(log 3, 1.5)": stats.norm(np.log(3.0), 1.5),
    "high N(log 300, 1.5)": stats.norm(np.log(300.0), 1.5),
    "log-uniform [1, 1000]": stats.uniform(0.0, np.log(1000.0)),
}
N_R0 = 800


def load_post():
    files = sorted(CACHE.glob("Ntcheu_main_chain*.npz"))
    zs = [np.load(f) for f in files]
    return {k[2:]: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k.startswith("s_")}


def profiles(post, data, rng) -> dict:
    info = initialize_model(jax.random.PRNGKey(0), fit.model, model_args=(data,))
    vg = jax.jit(jax.value_and_grad(info.potential_fn))
    n = post["log_R_ref"].shape[0]

    def z_of(i):
        return unconstrain_fn(fit.model, (data,), {}, {k: jnp.asarray(post[k][i]) for k in SITES})

    out = {}
    for name, (grid, prior) in PROFILES.items():
        z0 = z_of(int(np.argmin(np.abs(post[name] - np.median(post[name])))))
        flat0, unravel = jax.flatten_util.ravel_pytree(z0)
        pos = int(np.flatnonzero(np.asarray(
            jax.flatten_util.ravel_pytree({k: (jnp.ones_like(v) if k == name else jnp.zeros_like(v))
                                           for k, v in z0.items()})[0]))[0])
        free = np.ones(flat0.size, bool)
        free[pos] = False

        def neg(v_free, val):
            v = np.empty(flat0.size)
            v[free], v[pos] = v_free, val
            f, g = vg(unravel(jnp.asarray(v)))
            g = np.asarray(jax.flatten_util.ravel_pytree(g)[0])
            return float(f), g[free]

        def solve(start, val):
            r = optimize.minimize(neg, start, args=(val,), jac=True, method="L-BFGS-B",
                                  options={"maxiter": 2000, "gtol": 1e-6})
            return r.fun, r.x

        centre = int(np.argmin(np.abs(grid - np.median(post[name]))))
        values = np.full(grid.size, np.nan)
        starts = np.full((grid.size, 4), np.nan)      # warm and far start, each sweep
        argmax = [None] * grid.size
        for sweep, order in enumerate((range(centre, grid.size), range(centre, -1, -1))):
            warm = np.asarray(flat0)[free]
            for j in order:
                f1, x1 = solve(warm, grid[j])
                far = np.asarray(jax.flatten_util.ravel_pytree(z_of(int(rng.integers(n))))[0])[free]
                f2, x2 = solve(far, grid[j])
                best = min(f1, f2)
                if np.isnan(values[j]) or -best > values[j]:
                    values[j] = -best
                    v = np.empty(flat0.size)
                    v[free], v[pos] = (x1 if f1 <= f2 else x2), grid[j]
                    argmax[j] = unravel(jnp.asarray(v))
                starts[j, 2 * sweep:2 * sweep + 2] = -f1, -f2
                warm = x1 if f1 <= f2 else x2
        # remove the prior on the profiled coordinate (potential_fn includes it)
        values = values - prior.logpdf(grid)
        top = values.max()
        values -= top
        # gap between the best start and the worse one, per grid point
        gap = values[:, None] - (starts - prior.logpdf(grid)[:, None] - top)
        out[name] = {"grid": grid.round(4).tolist(), "profile": values.round(3).tolist(),
                     "at_maximum": {k: [round(float(a[k]), 3) for a in argmax] for k in TRACKED},
                     "gap_worst_start_per_point": np.nanmax(gap, axis=1).round(3).tolist(),
                     "local_maxima": int(np.sum((values[1:-1] > values[:-2]) &
                                                (values[1:-1] > values[2:]))),
                     "interval_profile_ge_minus_1.92": [
                         float(grid[values >= -1.92].min()), float(grid[values >= -1.92].max())]}
        print(name, out[name]["local_maxima"], out[name]["gap_worst_start_per_point"], flush=True)
    return out


def climatological_r0(post, inp, data, idx):
    r0 = []
    for i in idx:
        th = fit.theta_from(*(float(post[k][i]) for k in
                              ("log_alpha", "log_R_ref", "log_g", "log_inv_r", "D", "beta",
                               "log_tau")), data.temp_ref)
        th = fm.Theta(*(float(x) for x in th))
        r0.append(fm.climatological_r0(th, inp.clim_days, inp.clim_z,
                                       np.asarray(data.clim_temp), h=1.0))
    return np.array(r0)


def weighted_quantiles(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(q, (c - 0.5 * w[o]) / c[-1], x[o])


def prior_sensitivity(post, r0, idx) -> dict:
    logR = post["log_R_ref"][idx]
    out = {}
    for name, prior in ALT_PRIORS.items():
        lr = prior.logpdf(logR) - BASE_PRIOR.logpdf(logR)
        if np.ptp(lr) == 0:                       # the baseline itself
            lw, k = np.zeros_like(lr), float("nan")
        else:
            # arviz_stats.psislw takes a log-likelihood and negates it (LOO weights)
            lw, k = array_stats.psislw(-lr)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        out[name] = {
            "pareto_k": None if np.isnan(k) else round(float(k), 3),
            "R_M_reference_q05_q50_q95": weighted_quantiles(np.exp(logR), w, [.05, .5, .95]).round(3).tolist(),
            "climatological_r0_q05_q50_q95": weighted_quantiles(r0, w, [.05, .5, .95]).round(3).tolist(),
            "p_climatological_r0_below_1": float(np.sum(w * (r0 < 1))),
            "effective_draws": round(float(1 / np.sum(w ** 2))),
        }
    return out


def figure(prof, sens, post, r0, idx):
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), constrained_layout=True)
    labels = {"log_R_ref": r"$\log R_{\mathrm{ref}}$", "logit_rho": r"logit $\rho$",
              "log_inv_r": r"$\log(1/r)$"}
    for ax, (name, p) in zip(axes, prof.items()):
        ax.plot(p["grid"], p["profile"], color=pl.C1, marker="o", ms=3, label="profile")
        h, e = np.histogram(post[name], bins=30, density=True)
        mid, ok = 0.5 * (e[1:] + e[:-1]), h > 0
        ax.plot(mid[ok], np.log(h[ok] / h.max()), color=pl.NEUTRAL, lw=1, label="NUTS marginal")
        ax.axhline(-1.92, color=pl.NEUTRAL, lw=0.6, ls="--")
        ax.set_ylim(-12, 0.8)
        if name == "log_inv_r":       # where the ridge leaves R_ref
            lines = []
            for g0 in (2.5, 4.5, 6.0):
                k = int(np.argmin(np.abs(np.asarray(p["grid"]) - g0)))
                lines.append(rf"$1/r$ = {np.exp(p['grid'][k]):.0f} d: "
                             rf"$R_{{\mathrm{{ref}}}}$ = {np.exp(p['at_maximum']['log_R_ref'][k]):.1f}")
            ax.text(0.03, 0.04, "at the maximum\n" + "\n".join(lines), transform=ax.transAxes,
                    fontsize=7, color=pl.TEXT_2, va="bottom")
        ax.set_xlabel(labels[name])
        ax.set_title(f"profile, {labels[name]}")
    axes[0].set_ylabel("log density minus max")
    axes[0].legend(loc="lower center")
    ax = axes[3]
    names = list(sens)
    for j, n in enumerate(names):
        q = sens[n]["climatological_r0_q05_q50_q95"]
        ax.plot([q[0], q[2]], [j, j], color=pl.C1, lw=2)
        ax.plot(q[1], j, "o", color=pl.C1, ms=4)
    ax.axvline(1, color=pl.NEUTRAL, lw=0.6, ls="--")
    ax.set_yticks(range(len(names)), [n if sens[n]['pareto_k'] is None else f"{n}  (k={sens[n]['pareto_k']:.2f})" for n in names],
                  fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(r"climatological $R_0$ (5, 50, 95 %)")
    ax.set_title(r"prior on $\log R_{\mathrm{ref}}$")
    pl.save(fig, FIG / "sensitivity_ntcheu.png")


def main() -> None:
    pl.setup()
    rng = np.random.default_rng(7)
    inp = district_inputs(load_panel(), "Ntcheu", lag=0)
    data = fit.make_data(inp, constant_temperature=True)
    post = load_post()
    t0 = time.time()
    cache = CACHE / "Ntcheu_main_r0_clim_800.npz"
    if cache.exists():
        z = np.load(cache)
        idx, r0 = z["idx"], z["r0"]
    else:
        idx = rng.choice(post["log_R_ref"].shape[0], size=N_R0, replace=False)
        r0 = climatological_r0(post, inp, data, idx)
        np.savez(cache, idx=idx, r0=r0)
    print(f"R0 draws: {time.time() - t0:.0f} s", flush=True)
    sens = prior_sensitivity(post, r0, idx)
    prof = profiles(post, data, rng)
    print(f"profiles: {time.time() - t0:.0f} s", flush=True)
    corr = {k: float(np.corrcoef(np.log(r0), post[k][idx])[0, 1])
            for k in ("log_alpha", "log_R_ref", "log_g", "log_inv_r", "beta", "log_tau")}
    out = {"n_r0_draws": int(N_R0), "correlation_log_r0_with": corr,
           "prior_sensitivity_log_R_ref": sens, "profiles": prof}
    with open(RES / "sensitivity_ntcheu.json", "w") as f:
        json.dump(out, f, indent=2)
    figure(prof, sens, post, r0, idx)
    print(json.dumps({k: v for k, v in out.items() if k != "profiles"}, indent=2))


if __name__ == "__main__":
    main()
