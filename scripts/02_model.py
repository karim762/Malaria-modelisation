"""Model analysis: convergence of the integrators, periodic threshold, and
seasonal amplitude against R0. Figures in figures/, numbers in results/model.json."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from malaria import plotting as pl
from malaria.integrate import METHODS, solve
from malaria.model import (K_STAGES, Params, YEAR, initial_state, r0_ngm, rhs)
from malaria.periodic import macdonald_periodic_r0, mean_density

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"

# Illustrative values used only to study the model; the fitted values and
# their priors come with the inference.
BASE = Params()
STEPS = [16, 8, 4, 2, 1, 0.5, 0.25]


def convergence() -> dict:
    q = BASE._replace(amp=1.0, m_bar=0.2)
    u0, T = initial_state(q), 2 * YEAR
    f = jax.jit(lambda t, u: rhs(t, u, q))
    ref = solve_ivp(lambda t, u: np.asarray(f(t, jnp.asarray(u))), (0, T), np.asarray(u0),
                    method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
    jac = jax.jit(jax.jacfwd(lambda u, t: rhs(t, u, q)))
    lam = np.concatenate([np.linalg.eigvals(np.asarray(jac(jnp.asarray(ref.sol(t)), t)))
                          for t in np.linspace(0, T, 100)])
    lam_max = float(np.max(np.abs(lam)))

    errors = {}
    for name in METHODS:
        e = []
        for h in STEPS:
            path = solve(f, u0, 0.0, h, int(round(T / h)), name)
            err = float(np.max(np.abs(np.asarray(path[-1]) - ref.sol(T))))
            e.append(err if np.isfinite(err) else np.nan)
        errors[name] = e

    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    hs = np.array(STEPS)
    for (name, (_, order)), c in zip(METHODS.items(), (pl.C2, pl.C3, pl.C1)):
        e = np.array(errors[name])
        ok = np.isfinite(e) & (e < 1)
        ax.plot(hs[ok], e[ok], "o-", color=c, ms=4, label=f"{name} (order {order})")
        i = np.where(ok)[0][-1]
        ax.plot(hs[ok], e[i] * (hs[ok] / hs[i]) ** order, color=pl.NEUTRAL, lw=0.8, ls="--")
    for lim, lab, ha, dx in ((2 / lam_max, "Euler, Heun", "right", 0.96),
                             (2.785 / lam_max, "RK4", "left", 1.04)):
        ax.axvline(lim, color=pl.NEUTRAL, lw=0.8)
        ax.text(lim * dx, 1e-9, f"{lab}\nstability\nlimit", fontsize=7, color=pl.TEXT_2, ha=ha)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(STEPS, [f"{h:g}" for h in STEPS])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("step h (days)")
    ax.set_ylabel("max error at t = 2 years")
    ax.set_title("Global error against a DOP853 reference (dashed: slope = order)")
    ax.legend(loc="upper left")
    pl.save(fig, FIG / "model_convergence.png")

    orders = {n: np.round(np.diff(np.log(np.array(e)[-4:])) / np.diff(np.log(hs[-4:])), 2).tolist()
              for n, e in errors.items()}

    # error of monthly log-incidence for the step used in the inference
    edges = np.linspace(0, T, 25)
    inc_ref = np.diff(ref.sol(edges)[-1])
    month_err = {}
    for sub in (4, 8, 16, 32):
        h = T / 24 / sub
        path = np.asarray(solve(f, u0, 0.0, h, 24 * sub, "rk4"))
        inc = np.diff(path[::sub, -1])
        month_err[str(sub)] = float(np.max(np.abs(np.log(inc) - np.log(inc_ref))))
    return {"max_abs_eigenvalue_per_day": round(lam_max, 3),
            "stability_limit_days": {"euler": round(2 / lam_max, 2),
                                     "rk4": round(2.785 / lam_max, 2)},
            "errors": {n: [None if not np.isfinite(x) else float(f"{x:.2e}") for x in e]
                       for n, e in errors.items()},
            "steps_days": STEPS, "observed_orders_last_steps": orders,
            "rk4_monthly_log_incidence_error_by_substeps": {
                k: (float(f"{v:.1e}") if np.isfinite(v) else None)
                for k, v in month_err.items()}}


def threshold() -> dict:
    amps = np.linspace(0, 2, 9)
    q0 = BASE._replace(m_bar=0.1)
    bac, ngm_mean, ngm_bar = [], [], []
    for A in amps:
        q = q0._replace(amp=float(A))
        bac.append(macdonald_periodic_r0(q, h=1.0))
        ngm_mean.append(float(r0_ngm(q, mean_density(q))))
        ngm_bar.append(float(r0_ngm(q)))

    A = 1.5
    q = BASE._replace(amp=A)
    target = lambda R: brentq(lambda mb: macdonald_periodic_r0(q._replace(m_bar=mb), h=1.0) - R,
                              0.01, 0.1, xtol=1e-7)
    sims = {}
    years = 60
    for R in (0.99, 1.01):
        mb = target(R)
        qq = q._replace(m_bar=mb)
        u0 = jnp.zeros(K_STAGES + 3).at[0].set(1e-3)
        path = np.asarray(solve(jax.jit(lambda t, u: rhs(t, u, qq)), u0, 0.0, 1.0,
                                int(YEAR * years), "rk4"))
        x = path[:-1, 0].reshape(years, int(YEAR)).mean(1)
        sims[R] = {"m_bar": mb, "ngm_mean_m": float(r0_ngm(qq, mean_density(qq))),
                   "ngm_m_bar": float(r0_ngm(qq)), "x": x}

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    a.plot(amps, ngm_mean, color=pl.C2, marker="o", ms=3.5, label="NGM at the mean density")
    a.plot(amps, bac, color=pl.C1, marker="o", ms=3.5, label="periodic R0 (Bacaër)")
    a.plot(amps, ngm_bar, color=pl.NEUTRAL, marker="o", ms=3.5, label="NGM at the geometric mean")
    a.set_xlabel("amplitude of log m(t)")
    a.set_ylabel("R0 (one-generation scale)")
    a.set_title("Three candidate thresholds, same m(t)")
    a.legend(loc="upper left")
    yrs = np.arange(1, years + 1)
    for R, c in ((1.01, pl.C1), (0.99, pl.C2)):
        s = sims[R]
        b.plot(yrs, s["x"], color=c,
               label=f"periodic R0 = {R:.2f}  (NGM at mean density {s['ngm_mean_m']:.2f})")
    b.set_yscale("log")
    b.set_xlabel("year")
    b.set_ylabel("annual mean prevalence x")
    b.set_title("Nonlinear model started near the disease-free state")
    b.legend(loc="lower left")
    pl.save(fig, FIG / "model_threshold.png")
    return {"amplitudes": amps.round(2).tolist(),
            "periodic_r0": np.round(bac, 4).tolist(),
            "ngm_at_mean_density": np.round(ngm_mean, 4).tolist(),
            "ngm_at_geometric_mean": np.round(ngm_bar, 4).tolist(),
            "threshold_check": {f"{R:.2f}": {"m_bar": round(s["m_bar"], 6),
                                             "ngm_at_mean_density": round(s["ngm_mean_m"], 4),
                                             "x_year_1": float(f"{s['x'][0]:.3e}"),
                                             "x_year_60": float(f"{s['x'][-1]:.3e}")}
                                for R, s in sims.items()}}


def seasonal_amplitude() -> dict:
    A = 1.0
    q0 = BASE._replace(amp=A)
    years = 80

    @jax.jit
    def run(mb):
        q = q0._replace(m_bar=mb)
        u0 = jnp.zeros(K_STAGES + 3).at[0].set(0.05)
        return solve(lambda t, u: rhs(t, u, q), u0, 0.0, 1.0, int(YEAR * years), "rk4")

    m_bars = np.geomspace(0.04, 5.0, 14)
    R, ratio, prev = [], [], []
    for mb in m_bars:
        path = np.asarray(run(float(mb)))
        W = path[-int(YEAR) * 5 - 1:, -1]
        edges = np.round(np.arange(0, YEAR * 5 + 1e-9, YEAR / 12)).astype(int)
        prof = np.diff(W[edges]).reshape(5, 12).mean(0)
        ratio.append(prof.max() / prof.min())
        prev.append(path[-int(YEAR) * 5:, 0].mean())
        R.append(macdonald_periodic_r0(q0._replace(m_bar=float(mb)), h=1.0))

    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.plot(R, ratio, "o-", color=pl.C1, ms=4)
    ax.axhline(np.exp(2 * A), color=pl.NEUTRAL, lw=0.8, ls="--")
    ax.text(R[-1], np.exp(2 * A) * 0.93, "peak / trough of m(t)", ha="right", va="top",
            fontsize=7, color=pl.TEXT_2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(1, None)
    ax.set_xlabel("periodic R0")
    ax.set_ylabel("peak / trough of monthly incidence")
    ax.set_title("Same seasonal forcing, different transmission levels")
    pl.save(fig, FIG / "model_seasonal_amplitude.png")
    return {"amp": A, "m_peak_trough": round(float(np.exp(2 * A)), 2),
            "periodic_r0": np.round(R, 3).tolist(),
            "incidence_peak_trough": np.round(ratio, 2).tolist(),
            "mean_prevalence": np.round(prev, 3).tolist()}


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    pl.setup()
    out = {"illustrative_parameters": BASE._asdict(), "erlang_stages": K_STAGES,
           "convergence": convergence(), "threshold": threshold(),
           "seasonal_amplitude": seasonal_amplitude()}
    with open(RES / "model.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
