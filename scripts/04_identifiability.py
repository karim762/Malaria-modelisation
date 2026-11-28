"""Local identifiability before fitting (Ntcheu).

At parameter sets that already reproduce the data roughly (the 20 prior draws
closest to the observations), the sensitivity matrix J = d log(median cases) /
d phi gives the Fisher information J'J / sigma^2. Combined with the prior
precision it gives a Laplace approximation of the posterior, hence the
expected contraction of each parameter and of R0. Results in
results/identifiability.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from malaria import forced as fm
from malaria.data import load_panel
from malaria.inputs import district_inputs
from malaria.priors import sample

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DISTRICT, LAG, N_DRAWS, N_BEST, SIGMA = "Ntcheu", 0, 1000, 20, 0.16

NAMES = ["log alpha", "log R_ref", "log g", "log r", "log D", "beta", "logit rho",
         "log delay", "log tau"]
PRIOR_SD = np.array([np.hypot(0.35, 0.5), 1.5, 0.5, 0.45, 15 / 111, 0.5, 1.0, 3 / 14, 0.6])


def make_log_mu(inp, temp_ref):
    days, z, temp, pop = (jnp.asarray(v) for v in (inp.days, inp.z, inp.temp, inp.pop))
    clim = tuple(jnp.asarray(v) for v in (inp.clim_days, inp.clim_z, inp.clim_temp))

    def log_mu(phi):
        alpha, R_ref, g, r, D = (jnp.exp(phi[i]) for i in range(5))
        beta, rho, delay, tau = phi[5], jax.nn.sigmoid(phi[6]), jnp.exp(phi[7]), jnp.exp(phi[8])
        kap = fm.kappa(temp_ref, D)
        P = (kap / (kap + g)) ** fm.K
        lam = R_ref * r * g ** 2 / (alpha * P)
        th = fm.Theta(alpha=alpha, lam=lam, g=g, r=r, D=D, beta=beta, tau=tau)
        u0 = fm.spin_up(th, *clim)
        w, _ = fm.simulate_cumulative(th, days, z, temp, jnp.zeros_like(days), u0)
        reported = fm.delayed_incidence(w, days, delay)[1:]
        return jnp.log(rho * pop[1:] * reported)

    return log_mu


def main() -> None:
    inp = district_inputs(load_panel(), DISTRICT, lag=LAG)
    # fitted (main) variant: incubation period at the mean temperature (docs/inference.md, Section 10)
    t_mean = float(inp.clim_temp.mean())
    inp = inp._replace(temp=np.full(len(inp.temp), t_mean), clim_temp=np.full(12, t_mean))
    temp_ref = float(inp.clim_temp.mean())
    d = sample(N_DRAWS, temp_ref, np.random.default_rng(20261127))
    phi = np.column_stack([np.log(d["alpha"]), np.log(d["R_ref"]), np.log(d["g"]),
                           np.log(d["r"]), np.log(d["D"]), d["beta"],
                           special.logit(d["rho"]), np.log(d["delay"]), np.log(d["tau"])])
    log_mu = jax.jit(make_log_mu(inp, temp_ref))
    batch = jax.jit(jax.vmap(make_log_mu(inp, temp_ref)))
    lm = np.asarray(batch(jnp.asarray(phi)))
    y = np.log(inp.cases[1:])
    rmse = np.sqrt(np.nanmean((lm - y) ** 2, axis=1))
    rmse[~np.isfinite(rmse)] = np.inf
    best = np.argsort(rmse)[:N_BEST]

    jac = jax.jit(jax.jacfwd(log_mu))
    prior_prec = np.diag(1 / PRIOR_SD ** 2)
    rows = []
    for i in best:
        J = np.asarray(jac(jnp.asarray(phi[i]))) / SIGMA
        sv, Vt = np.linalg.svd(J, full_matrices=False)[1:]
        post_cov = np.linalg.inv(J.T @ J + prior_prec)
        post_sd = np.sqrt(np.diag(post_cov))
        rows.append({"rmse": float(rmse[i]), "singular_values": sv.round(3).tolist(),
                     "weakest_direction": dict(zip(NAMES, Vt[-1].round(3).tolist())),
                     "posterior_sd": post_sd.tolist()})

    sd = np.array([r["posterior_sd"] for r in rows])
    contraction = 1 - (sd / PRIOR_SD) ** 2
    sv = np.array([r["singular_values"] for r in rows])
    out = {
        "district": DISTRICT, "sigma_assumed": SIGMA, "n_points": N_BEST,
        "rmse_of_points": [round(r["rmse"], 3) for r in rows],
        "parameters": NAMES, "prior_sd": PRIOR_SD.round(3).tolist(),
        "laplace_posterior_sd_median": np.median(sd, 0).round(3).tolist(),
        "expected_contraction_median": dict(zip(NAMES, np.median(contraction, 0).round(2).tolist())),
        "expected_contraction_min_max": {n: [round(float(contraction[:, j].min()), 2),
                                             round(float(contraction[:, j].max()), 2)]
                                         for j, n in enumerate(NAMES)},
        "singular_values_median": np.median(sv, 0).round(3).tolist(),
        "condition_number_median": float(np.median(sv[:, 0] / sv[:, -1])),
        "weakest_direction_example": rows[0]["weakest_direction"],
    }
    with open(RES / "identifiability.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
