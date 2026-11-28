"""Prior predictive check for one district (Ntcheu): what the priors imply for
cases and R0, and whether the integrator is stable and accurate over the whole
prior (classical RK4 is not; ETDRK4 is used instead)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from malaria import forced as fm
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs
from malaria.priors import sample, theta

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
DISTRICT, LAG, N_DRAWS, N_R0, N_REF = "Ntcheu", 0, 1000, 200, 100


def run_paths(th, inp, method="etdrk4", substeps=fm.SUBSTEPS):
    """States at every month start, monthly incidence and the cumulative
    infections on the substep grid, for one draw."""
    u0 = fm.spin_up(th, inp.clim_days, inp.clim_z, inp.clim_temp)

    def body(u, x):
        u_new, w = fm.month_path(u, x, th, method, substeps)
        return u_new, (u, w[-1] - w[0], w)

    zeros = jnp.zeros(len(inp.days))
    _, (states, inc, w) = jax.lax.scan(body, u0, (inp.days, inp.z, inp.temp, zeros))
    return states, inc, w


def spectral_radius(states, th, inp):
    """Largest |eigenvalue| of the Jacobian at each month start."""
    def one(u, z, temp):
        return jax.jacfwd(lambda v: fm.rhs(v, z, 0.0, fm.kappa(temp, th.D), th))(u)
    Js = np.asarray(jax.vmap(one)(states, inp.z, inp.temp))
    return np.max(np.abs(np.linalg.eigvals(Js)), axis=-1)


def main() -> None:
    pl.setup()
    rng = np.random.default_rng(20261127)
    inp = district_inputs(load_panel(), DISTRICT, lag=LAG)
    # fitted (main) variant: incubation period at the mean temperature (docs/inference.md, Section 10)
    t_mean = float(inp.clim_temp.mean())
    inp = inp._replace(temp=np.full(len(inp.temp), t_mean), clim_temp=np.full(12, t_mean))
    inp_j = inp._replace(**{k: jnp.asarray(v) for k, v in inp._asdict().items()
                            if k not in ("dates", "adjusted")})
    draws = sample(N_DRAWS, float(inp.clim_temp.mean()), rng)
    th = theta({k: jnp.asarray(v) for k, v in draws.items()})

    def invariant(states):
        x = states[..., 0]
        S = states[..., fm.K + 2] - states[..., 1:fm.K + 1].sum(-1) - states[..., fm.K + 1]
        # all states but H (a standardised index, may be negative) and W
        nonneg = states[..., : fm.K + 3]
        inside = ((x >= -1e-12) & (x <= 1 + 1e-12) & (S >= -1e-12)
                  & (nonneg >= -1e-12).all(-1)).all(-1)
        return inside

    # classical RK4 with the same number of steps, for comparison
    st_rk, inc_rk, _ = jax.jit(jax.vmap(lambda t: run_paths(t, inp_j, "rk4")))(th)
    st_rk, inc_rk = np.asarray(st_rk), np.asarray(inc_rk)
    ok_rk = np.isfinite(inc_rk).all(axis=1) & invariant(st_rk)
    h = inp.days / fm.SUBSTEPS
    rad = np.array([spectral_radius(jnp.asarray(st_rk[i]),
                                    theta({k: v[i] for k, v in draws.items()}), inp_j)
                    for i in np.where(np.isfinite(inc_rk).all(axis=1))[0]])
    hz = (rad * h).max(axis=1)

    states, inc, w = jax.jit(jax.vmap(lambda t: run_paths(t, inp_j)))(th)
    reported = jax.vmap(fm.delayed_incidence, in_axes=(0, None, 0))(
        w, inp_j.days, jnp.asarray(draws["delay"]))
    states, inc, reported = np.asarray(states), np.asarray(inc), np.asarray(reported)[:, 1:]
    ok = np.isfinite(inc).all(axis=1) & invariant(states)

    # accuracy against 128 steps per month, itself checked against RK4 with 256
    sub = jax.tree_util.tree_map(lambda v: v[:N_REF], th)
    _, inc_ref, _ = jax.jit(jax.vmap(lambda t: run_paths(t, inp_j, "etdrk4", 128)))(sub)
    _, inc_rk_ref, _ = jax.jit(jax.vmap(lambda t: run_paths(t, inp_j, "rk4", 256)))(sub)
    inc_ref, inc_rk_ref = np.asarray(inc_ref), np.asarray(inc_rk_ref)
    alive = (inc_ref > 1e-9).all(axis=1)       # draws where infection does not die out
    err = np.max(np.abs(np.log(inc[:N_REF][alive]) - np.log(inc_ref[alive])), axis=1)
    rk_ok = alive & np.isfinite(inc_rk_ref).all(axis=1) & (inc_rk_ref > 0).all(axis=1)
    ref_check = np.max(np.abs(np.log(inc_rk_ref[rk_ok]) - np.log(inc_ref[rk_ok])), axis=1)

    # predictive cases
    # first month dropped: the reporting delay needs the previous month
    med = draws["rho"][:, None] * inp.pop[1:] * reported
    eps = rng.standard_t(draws["nu"][:, None], size=med.shape)
    y = med * np.exp(draws["sigma"][:, None] * eps)
    inc_1000 = 1000 * y / inp.pop[1:]
    obs_1000 = 1000 * inp.cases[1:] / inp.pop[1:]
    prof = inc.reshape(len(inc), -1, 12).mean(1)
    ratio = prof.max(1) / prof.min(1)

    # climatological (periodic) R0 for a subset
    idx = np.where(ok)[0][:N_R0]
    r0_clim = np.array([fm.climatological_r0(theta({k: float(v[i]) for k, v in draws.items()}),
                                             inp.clim_days, inp.clim_z, inp.clim_temp, h=1.0)
                        for i in idx])
    r0_ref = np.sqrt(draws["R_ref"][idx])

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True,
                             width_ratios=[1.6, 1, 1])
    a, b, c = axes
    t = inp.dates[1:]
    q = np.nanpercentile(inc_1000[ok], [2.5, 25, 50, 75, 97.5], axis=0)
    a.fill_between(t, q[0], q[4], color=pl.C1, alpha=0.15, lw=0, label="prior 95%")
    a.fill_between(t, q[1], q[3], color=pl.C1, alpha=0.3, lw=0, label="prior 50%")
    a.plot(t, obs_1000, color=pl.TEXT, lw=1, label="observed")
    a.set_yscale("log")
    a.set_ylabel("cases per 1,000 per month")
    a.set_title(f"{DISTRICT}: prior predictive")
    a.legend(loc="lower left", ncol=3)

    bins = np.geomspace(0.5, 200, 40)
    b.hist(r0_clim, bins=bins, color=pl.C1, alpha=0.8, label="periodic (climatology)")
    b.hist(r0_ref, bins=bins, histtype="step", color=pl.C2, lw=1.5, label="constant inputs")
    b.axvline(1, color=pl.NEUTRAL, lw=0.8)
    b.set_xscale("log")
    b.set_xlabel("R0 (one-generation scale)")
    b.set_title("Prior on R0")
    b.legend(loc="upper right")

    c.hist(np.log10(err), bins=30, color=pl.C1, alpha=0.8)
    c.axvline(np.log10(0.16), color=pl.TEXT_2, lw=0.8)
    c.text(np.log10(0.16) - 0.1, c.get_ylim()[1] * 0.9, "observation\nnoise (0.16)",
           ha="right", va="top", fontsize=7, color=pl.TEXT_2)
    c.set_xlabel("log10 max error, monthly log-incidence")
    c.set_title(f"ETDRK4, {fm.SUBSTEPS} vs 128 steps per month")
    pl.save(fig, FIG / "prior_predictive.png")

    out = {
        "district": DISTRICT, "lag_months": LAG, "n_draws": N_DRAWS,
        "etdrk4_share_finite_and_inside_region": float(ok.mean()),
        "rk4_share_finite_and_inside_region": float(ok_rk.mean()),
        "rk4_share_nan": float(1 - np.isfinite(inc_rk).all(axis=1).mean()),
        "etdrk4_max_log_incidence_error_vs_128_steps": {
            "n_draws": int(alive.sum()), "n_extinct_draws": int((~alive).sum()),
            "median": float(np.median(err)), "q99": float(np.quantile(err, 0.99)),
            "max": float(err.max())},
        "reference_check_etdrk4_128_vs_rk4_256": {
            "n_draws": int(rk_ok.sum()), "median": float(np.median(ref_check)),
            "max": float(ref_check.max())},
        "rk4_h_times_spectral_radius_finite_draws": {
            "median": float(np.median(hz)), "q99": float(np.quantile(hz, 0.99)),
            "q999": float(np.quantile(hz, 0.999)), "max": float(hz.max()),
            "share_above_2": float(np.mean(hz > 2.0)),
            "share_above_2785": float(np.mean(hz > 2.785))},
        "observed_incidence_per_1000": [float(obs_1000.min()), float(np.median(obs_1000)),
                                        float(obs_1000.max())],
        "prior_incidence_per_1000_q025_q50_q975": np.nanpercentile(
            inc_1000[ok], [2.5, 50, 97.5]).round(2).tolist(),
        "share_of_observed_months_inside_prior_95": float(np.mean(
            (obs_1000 >= q[0]) & (obs_1000 <= q[4]))),
        "prior_seasonal_peak_trough_q05_q50_q95": np.nanpercentile(
            ratio[ok], [5, 50, 95]).round(2).tolist(),
        "prior_r0_climatological_q05_q50_q95": np.percentile(r0_clim, [5, 50, 95]).round(2).tolist(),
        "prior_r0_constant_q05_q50_q95": np.percentile(r0_ref, [5, 50, 95]).round(2).tolist(),
        "share_r0_climatological_below_1": float(np.mean(r0_clim < 1)),
    }
    with open(RES / "prior_predictive.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
