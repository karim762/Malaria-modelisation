"""Hand-written adaptive Metropolis on the same posterior as NUTS (Ntcheu),
to compare effective sample size per second. Results in results/mh.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

import arviz as az
import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import initialize_model

from malaria import fit
from malaria.data import load_panel
from malaria.inputs import district_inputs
from malaria.mh import adaptive_metropolis

ROOT = Path(__file__).resolve().parents[1]
RES, CACHE = ROOT / "results", ROOT / "results" / "cache"
N_ITER, N_CHAINS, THIN = 100_000, 2, 10
KEYS = ["log_R_ref", "log_g", "log_inv_r", "logit_rho", "log_tau", "sigma"]


def main() -> None:
    inp = district_inputs(load_panel(), "Ntcheu", lag=0)
    data = fit.make_data(inp, constant_temperature=True)
    info = initialize_model(jax.random.PRNGKey(0), fit.model, model_args=(data,))
    flat0, unravel = jax.flatten_util.ravel_pytree(info.param_info.z)
    log_density = jax.jit(lambda v: -info.potential_fn(unravel(v)))

    out, draws, seconds = {}, [], []
    for c in range(N_CHAINS):
        init = initialize_model(jax.random.PRNGKey(10 + c), fit.model, model_args=(data,))
        x0 = jax.flatten_util.ravel_pytree(init.param_info.z)[0]
        t0 = time.time()
        xs, lps, acc = adaptive_metropolis(log_density, x0, N_ITER, jax.random.PRNGKey(20 + c),
                                           t0=5000)
        xs = np.asarray(xs)
        seconds.append(time.time() - t0)
        out[f"acceptance_chain{c}"] = float(acc)
        keep = jnp.asarray(xs[N_ITER // 2::THIN])        # second half, thinned
        z = jax.vmap(unravel)(keep)
        # all kept sites are unconstrained reals except sigma (log scale)
        cols = [np.exp(z[k]) if k == "sigma" else np.asarray(z[k]) for k in KEYS]
        draws.append(np.column_stack(cols))
    post = {k: np.stack([d_[:, j] for d_ in draws]) for j, k in enumerate(KEYS)}
    summ = az.summary(az.from_dict({"posterior": post}), round_to="none")
    total = float(np.sum(seconds))
    out.update({
        "n_iter_per_chain": N_ITER, "chains": N_CHAINS, "kept": "second half, thinned by 10",
        "seconds_total": round(total),
        "r_hat": summ["r_hat"].round(3).to_dict(),
        "ess_bulk": summ["ess_bulk"].round(0).to_dict(),
        "ess_bulk_per_second": (summ["ess_bulk"] / total).round(4).to_dict(),
        "posterior_median": {k: float(np.median(v)) for k, v in post.items()},
    })
    np.savez_compressed(CACHE / "Ntcheu_mh.npz", **post)
    with open(RES / "mh.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
