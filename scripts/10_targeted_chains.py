"""NUTS chains started in the second region of the profile of 1/r (Ntcheu).

The profile of the log posterior density in 1/r has a second maximum near
12 days (docs/inference.md, Section 10). A maximum of a profile need not be a
mode of the posterior, and good R-hat and ESS do not exclude a region the
chains rarely visit. Here the other 31 coordinates are maximised at
1/r = 12 days, and NUTS chains (same settings as the main fit) start from that
point. Warm-up draws are kept, to see whether and when the chains leave.

    python scripts/10_targeted_chains.py --chain 0
    python scripts/10_targeted_chains.py --summarise
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS, init_to_value
from numpyro.infer.util import constrain_fn, initialize_model, unconstrain_fn
from scipy import optimize

from malaria import fit
from malaria.data import load_panel
from malaria.inputs import district_inputs

ROOT = Path(__file__).resolve().parents[1]
RES, CACHE = ROOT / "results", ROOT / "results" / "cache"
SITES = fit.GLOBALS + ["eps_year"]
START_INV_R = 12.0                          # days
SHORT = np.log(67.0)                        # 2.5% quantile of the prior on 1/r


def load_main():
    zs = [np.load(f) for f in sorted(CACHE.glob("Ntcheu_main_chain*.npz"))]
    return {k[2:]: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k.startswith("s_")}


def start_point(data):
    """Maximise the log posterior over all coordinates but log(1/r) = log 12,
    from the main-fit draw with the shortest infection."""
    post = load_main()
    i = int(np.argmin(post["log_inv_r"]))
    info = initialize_model(jax.random.PRNGKey(0), fit.model, model_args=(data,))
    vg = jax.jit(jax.value_and_grad(info.potential_fn))
    z0 = unconstrain_fn(fit.model, (data,), {}, {k: jnp.asarray(post[k][i]) for k in SITES})
    z0 = {**z0, "log_inv_r": jnp.asarray(np.log(START_INV_R))}
    flat0, unravel = jax.flatten_util.ravel_pytree(z0)
    mask = np.asarray(jax.flatten_util.ravel_pytree(
        {k: jnp.full(np.shape(v), k == "log_inv_r", float) for k, v in z0.items()})[0]) > 0
    free = ~mask

    def neg(vf):
        v = np.asarray(flat0).copy()
        v[free] = vf
        f, g = vg(unravel(jnp.asarray(v)))
        return float(f), np.asarray(jax.flatten_util.ravel_pytree(g)[0])[free]

    r = optimize.minimize(neg, np.asarray(flat0)[free], jac=True, method="L-BFGS-B",
                          options={"maxiter": 3000, "gtol": 1e-6})
    v = np.asarray(flat0).copy()
    v[free] = r.x
    z = unravel(jnp.asarray(v))
    params = constrain_fn(fit.model, (data,), {}, z)
    return {k: params[k] for k in SITES}, float(-r.fun)


def run(chain: int, data) -> None:
    init, lp = start_point(data)
    kernel = NUTS(fit.model, init_strategy=init_to_value(values=init), dense_mass=True,
                  max_tree_depth=8, target_accept_prob=0.85)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=1, progress_bar=False)
    t0 = time.time()
    key = jax.random.PRNGKey(5000 + chain)
    mcmc.warmup(key, data, collect_warmup=True, extra_fields=("num_steps", "diverging"))
    warm = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    warm_x = {k: np.asarray(v) for k, v in mcmc.get_extra_fields().items()}
    mcmc.run(mcmc.post_warmup_state.rng_key, data, extra_fields=("num_steps", "diverging"))
    samp = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    samp_x = {k: np.asarray(v) for k, v in mcmc.get_extra_fields().items()}
    np.savez_compressed(CACHE / f"Ntcheu_targeted_chain{chain}.npz", seconds=time.time() - t0,
                        start_log_density=lp,
                        **{f"w_{k}": warm[k] for k in ("log_inv_r", "logit_rho", "log_R_ref")},
                        w_divergences=warm_x["diverging"],
                        **{f"s_{k}": samp[k] for k in SITES},
                        x_divergences=samp_x["diverging"], x_num_steps=samp_x["num_steps"])
    print(f"chain {chain}: {time.time() - t0:.0f} s", flush=True)


def summarise(data) -> None:
    files = sorted(CACHE.glob("Ntcheu_targeted_chain*.npz"))
    main = load_main()
    info = initialize_model(jax.random.PRNGKey(0), fit.model, model_args=(data,))
    pot = jax.jit(info.potential_fn)

    def log_density(draws, i):
        z = unconstrain_fn(fit.model, (data,), {}, {k: jnp.asarray(draws[k][i]) for k in SITES})
        return -float(pot(z))

    rng = np.random.default_rng(0)
    main_lp = [log_density(main, i) for i in rng.choice(len(main["log_R_ref"]), 200, replace=False)]
    out = {"start_inv_r_days": START_INV_R, "chains": []}
    q = lambda v: np.percentile(v, [5, 50, 95]).round(3).tolist()
    for f in files:
        z = np.load(f)
        w = z["w_log_inv_r"]
        left = np.flatnonzero(w > SHORT)
        out["chains"].append({
            "file": f.name, "seconds": round(float(z["seconds"])),
            "start_log_density": round(float(z["start_log_density"]), 2),
            "first_warmup_iteration_with_inv_r_above_67_days": int(left[0]) if left.size else None,
            "share_warmup_inv_r_below_67_days": round(float(np.mean(w < SHORT)), 3),
            "share_kept_inv_r_below_67_days": round(float(np.mean(z["s_log_inv_r"] < SHORT)), 4),
            "divergences_kept": int(z["x_divergences"].sum()),
            "inv_r_days_q05_q50_q95": q(np.exp(z["s_log_inv_r"])),
            "R_ref_q05_q50_q95": q(np.exp(z["s_log_R_ref"])),
            "rho_q05_q50_q95": q(1 / (1 + np.exp(-z["s_logit_rho"]))),
        })
    out["main_fit"] = {"inv_r_days_q05_q50_q95": q(np.exp(main["log_inv_r"])),
                       "R_ref_q05_q50_q95": q(np.exp(main["log_R_ref"])),
                       "log_density_q05_q50_q95": q(np.array(main_lp))}
    with open(RES / "targeted_chains_ntcheu.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", type=int)
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    inp = district_inputs(load_panel(), "Ntcheu", lag=0)
    data = fit.make_data(inp, constant_temperature=True)
    if args.summarise:
        summarise(data)
    else:
        run(args.chain, data)


if __name__ == "__main__":
    main()
