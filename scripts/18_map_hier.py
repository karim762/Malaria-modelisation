"""Posterior mode (MAP) of the hierarchical model on the 27 districts.

Variants:
- g_common: mosquito death rate g common to all districts (docs/hierarchical.md,
  Section 7), other district parameters non-centred;
- g_district: g varies by district, as in the pilot;
- g_common_centred: as g_common with every district parameter in centred
  form, to show that the mode depends on the parameterisation;
- fixed_A, fixed_B: as g_common with the spreads between districts and the
  scale of the yearly random walk fixed at the pilot posterior medians of
  region A or B; the mode is then the same in centred and non-centred form.

Starts: the prior median, and the medians of regions A and B of the 5-district
pilot (results/pilot_modes.json) for the global parameters, with every
district at the mean (eta = 0) and no yearly deviation.

The log posterior density on the sampler's unconstrained scale is maximised
with L-BFGS, first with 16 ETDRK4 steps per month, then from that point with
32 (the accuracy used everywhere else).

    python scripts/18_map_hier.py g_common prior

Results: results/cache/map/<variant>_<start>.npz and .json; scripts/19_map_results.py
summarises them.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from jax.flatten_util import ravel_pytree
from numpyro.infer import init_to_median
from numpyro.infer.util import constrain_fn, initialize_model, unconstrain_fn
from scipy import optimize

from malaria import hier
from malaria.data import load_panel

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cache" / "map"
VARIANTS = {
    "g_common": {"common": ("log_g",), "centred": ()},
    "g_district": {"common": (), "centred": ()},
    "g_common_centred": {"common": ("log_g",),
                         "centred": tuple(k for k in hier.HYPER if k != "log_g")},
    # scales fixed at the pilot posterior medians of region A or B (g common)
    "fixed_A": {"common": ("log_g",), "centred": (), "fixed": "A"},
    "fixed_B": {"common": ("log_g",), "centred": (), "fixed": "B"},
}
SCALES = ["s_log_R_ref", "s_beta", "s_log_tau", "s_logit_rho", "s_log_sigma", "sigma_year"]


def fixed_scales(region: str) -> dict:
    """Spreads between districts and yearly random-walk scale: medians of the
    5-district NUTS pilot in one region (results/pilot_modes.json)."""
    med = json.loads((ROOT / "results" / "pilot_modes.json").read_text())["global_medians"]
    return {k: jnp.asarray(med[k][region]) for k in SCALES}
STARTS = ("prior", "A", "B")


def setup(variant: str, substeps: int):
    raw = load_panel()
    p = hier.make_panel(raw)
    opts = dict(VARIANTS[variant])
    region = opts.pop("fixed", None)
    model = partial(hier.model, **opts)
    if region:   # the scales become constants; the mode no longer depends on the form
        model = numpyro.handlers.condition(model, fixed_scales(region))
    info = initialize_model(jax.random.PRNGKey(0), model, model_args=(p, substeps),
                            init_strategy=init_to_median(num_samples=15))
    return p, model, info


def start_point(variant, start, p, model, info):
    """Unconstrained starting point as a dict of sites."""
    z0 = info.param_info.z
    if start == "prior":
        return z0
    med = json.loads((ROOT / "results" / "pilot_modes.json").read_text())["global_medians"]
    opts = VARIANTS[variant]
    vals = constrain_fn(model, (p, 16), {}, z0)
    vals = {k: v for k, v in vals.items() if k in z0}
    for k, m in med.items():
        if k in vals:
            vals[k] = jnp.asarray(m[start])
    if "eta" in vals:
        vals["eta"] = jnp.zeros_like(vals["eta"])
    if "theta" in vals:              # centred: every district at its mu
        cols = [k for k in hier.HYPER if k in opts["centred"] and k not in opts["common"]]
        vals["theta"] = jnp.tile(jnp.stack([vals[f"mu_{k}"] for k in cols]), (p.data.z.shape[0], 1))
    vals["eps_year"] = jnp.zeros_like(vals["eps_year"])
    return unconstrain_fn(model, (p, 16), {}, vals)


def maximise(info, z, maxiter):
    flat, unravel = ravel_pytree(z)
    vg = jax.jit(jax.value_and_grad(lambda v: info.potential_fn(unravel(v))))
    trace = []

    def f(v):
        val, g = vg(jnp.asarray(v))
        trace.append(float(val))
        return float(val), np.asarray(g)

    r = optimize.minimize(f, np.asarray(flat), jac=True, method="L-BFGS-B",
                          options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-13,
                                   "gtol": 1e-6})
    _, g = vg(jnp.asarray(r.x))
    return unravel(jnp.asarray(r.x)), {"log_density": -float(r.fun), "iterations": int(r.nit),
                                       "evaluations": int(r.nfev), "message": str(r.message),
                                       "grad_norm": float(np.linalg.norm(np.asarray(g))),
                                       "grad_max": float(np.max(np.abs(np.asarray(g)))),
                                       "trace": trace}


def descent_steps(info, z, n=30):
    """Gradient steps with backtracking from t = 1e-3. In a very stiff
    direction the first L-BFGS step (a unit step along the gradient) fails its
    line search and the call stops after one iteration; a few short steps give
    L-BFGS a point and curvature to start from."""
    flat, unravel = ravel_pytree(z)
    vg = jax.jit(jax.value_and_grad(lambda v: info.potential_fn(unravel(v))))
    f, g = vg(flat)
    for _ in range(n):
        t = 1e-3
        while t > 1e-9:
            f_new, g_new = vg(flat - t * g)
            if f_new < f:
                flat, f, g = flat - t * g, f_new, g_new
                break
            t /= 4
    return unravel(flat)


def polish(info, z, maxiter, restarts=4, tol=1e-2):
    """L-BFGS at 32 steps, restarted while the largest gradient component is
    above tol; when a call stops after at most one iteration, short gradient
    steps come first (descent_steps)."""
    total = 0
    for _ in range(restarts):
        z, r = maximise(info, z, maxiter)
        total += r["iterations"]
        if r["grad_max"] < tol:
            break
        if r["iterations"] <= 1:
            z = descent_steps(info, z)
    r["iterations"] = total
    return z, r


def repolish(variant: str, start: str, maxiter: int) -> None:
    """Restart the 32-step stage of a finished run from its saved mode."""
    p, model32, info32 = setup(variant, 32)
    old = np.load(OUT / f"{variant}_{start}.npz")
    z = {k[2:]: jnp.asarray(old[k]) for k in old.files if k.startswith("z_")}
    z, r32 = polish(info32, z, maxiter)
    vals = constrain_fn(model32, (p, 32), {}, z, return_deterministic=True)
    np.savez(OUT / f"{variant}_{start}.npz",
             **{f"z_{k}": np.asarray(v) for k, v in z.items()},
             **{f"v_{k}": np.asarray(v) for k, v in vals.items()})
    info = json.loads((OUT / f"{variant}_{start}.json").read_text())
    info["steps32"] = {k: v for k, v in r32.items() if k != "trace"}
    info["repolished"] = True
    (OUT / f"{variant}_{start}.json").write_text(json.dumps(info, indent=1))
    print(f"{variant} {start}: repolished, log density {r32['log_density']:.2f}, "
          f"gradient max {r32['grad_max']:.2e}", flush=True)


def run(variant: str, start: str, maxiter: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:                              # two queues may share the job list
        (OUT / f"{variant}_{start}.lock").open("x").close()
    except FileExistsError:
        print(f"{variant} {start}: already started elsewhere, skipped")
        return
    t0 = time.time()
    p, model16, info16 = setup(variant, 16)
    z = start_point(variant, start, p, model16, info16)
    z, r16 = maximise(info16, z, maxiter)
    t16 = time.time() - t0
    print(f"{variant} {start}: 16 steps, {r16['iterations']} iterations, "
          f"log density {r16['log_density']:.2f}, {t16:.0f} s", flush=True)
    p, model32, info32 = setup(variant, 32)
    z, r32 = polish(info32, z, maxiter)
    vals = constrain_fn(model32, (p, 32), {}, z, return_deterministic=True)
    np.savez(OUT / f"{variant}_{start}.npz",
             **{f"z_{k}": np.asarray(v) for k, v in z.items()},
             **{f"v_{k}": np.asarray(v) for k, v in vals.items()})
    info = {"variant": variant, "start": start, "seconds": time.time() - t0,
            "steps16": {k: v for k, v in r16.items() if k != "trace"},
            "steps32": {k: v for k, v in r32.items() if k != "trace"},
            "trace16": r16["trace"][::10], "trace32": r32["trace"][::10]}
    (OUT / f"{variant}_{start}.json").write_text(json.dumps(info, indent=1))
    print(f"{variant} {start}: 32 steps, {r32['iterations']} iterations, log density "
          f"{r32['log_density']:.2f}, gradient max {r32['grad_max']:.2e}, "
          f"{time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", choices=list(VARIANTS))
    ap.add_argument("start", choices=STARTS)
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--repolish", action="store_true",
                    help="restart the 32-step stage of a finished run")
    args = ap.parse_args()
    if args.repolish:
        repolish(args.variant, args.start, args.maxiter)
    else:
        run(args.variant, args.start, args.maxiter)


if __name__ == "__main__":
    main()
