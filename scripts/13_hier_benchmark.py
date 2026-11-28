"""Cost and numerical accuracy of the hierarchical log-posterior.

1. Time of one evaluation of the log-posterior and its gradient for 1, 5 and
   27 districts (vmap over districts), and the first-call compile time.
2. On draws from the hierarchical prior (27 districts): monthly log median
   cases and the gradient of the log-posterior with 16 and 32 ETDRK4 steps per
   month, against 128 steps.

Writes results/hier_benchmark.json, or the file given with --out (use another
name on another machine, e.g. results/hier_benchmark_m2.json). --timing-only
skips part 2, which does not depend on the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from jax.flatten_util import ravel_pytree
from numpyro.infer import Predictive, init_to_median
from numpyro.infer.util import initialize_model, unconstrain_fn

from malaria import hier
from malaria.data import load_panel

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SITES = hier.GLOBALS + ["eta", "eps_year"]
N_ACC = 10


def prior_draw(p, key, nu_m1=9.0):
    cond = numpyro.handlers.condition(hier.model, {"nu_m1": jnp.asarray(nu_m1)})
    dr = Predictive(cond, num_samples=1)(key, p)
    return {k: dr[k][0] for k in SITES if k in dr} | {"nu_m1": jnp.asarray(nu_m1)}


def value_and_grad_fn(p, substeps):
    # at the prior median: the default uniform initialisation in [-2, 2] on the
    # unconstrained scale gives district spreads s up to e^2 and fails
    info = initialize_model(jax.random.PRNGKey(0), hier.model, model_args=(p, substeps),
                            init_strategy=init_to_median(num_samples=15))
    _, unravel = ravel_pytree(info.param_info.z)
    vg = jax.jit(jax.value_and_grad(lambda v: info.potential_fn(unravel(v))))
    return vg, info


def timing(panel, n_districts):
    names = ("Ntcheu",) if n_districts == 1 else tuple(sorted(panel["name"].unique()))[:n_districts]
    p = hier.make_panel(panel, names)
    vg, info = value_and_grad_fn(p, 32)
    v, _ = ravel_pytree(info.param_info.z)
    t = time.time()
    jax.block_until_ready(vg(v))
    compile_s = time.time() - t
    times = []
    for _ in range(10):
        t = time.time()
        jax.block_until_ready(vg(v))
        times.append(time.time() - t)
    return {"districts": n_districts, "dimension": int(v.size),
            "compile_s": round(compile_s, 1),
            "value_and_grad_ms_median": round(1000 * float(np.median(times)), 1),
            "per_district_ms": round(1000 * float(np.median(times)) / n_districts, 1)}


def accuracy(panel):
    p = hier.make_panel(panel)
    fns = {s: value_and_grad_fn(p, s)[0] for s in (16, 32, 128)}
    rng = np.random.default_rng(3)
    out = {16: {"log_m": [], "grad": []}, 32: {"log_m": [], "grad": []}}
    draws, tried = 0, 0
    while draws < N_ACC and tried < 100:
        tried += 1
        params = prior_draw(p, jax.random.PRNGKey(int(rng.integers(1 << 30))))
        z = unconstrain_fn(hier.model, (p, 128), {}, params)
        v, _ = ravel_pytree(z)
        f128, g128 = fns[128](v)
        if not (np.isfinite(f128) and np.all(np.isfinite(g128))):
            continue                       # some district dies out under this draw
        lm = {s: np.asarray(hier.predict_log_m(params, p.data, s)) for s in (16, 32, 128)}
        for s in (16, 32):
            out[s]["log_m"].append(float(np.max(np.abs(lm[s] - lm[128]))))
            _, g = fns[s](v)
            out[s]["grad"].append(float(np.linalg.norm(g - g128) / np.linalg.norm(g128)))
        draws += 1
    res = {"draws": draws, "draws_tried": tried}
    for s in (16, 32):
        res[f"{s}_vs_128"] = {
            "max_abs_log_m_median": float(np.median(out[s]["log_m"])),
            "max_abs_log_m_max": float(np.max(out[s]["log_m"])),
            "grad_rel_median": float(np.median(out[s]["grad"])),
            "grad_rel_max": float(np.max(out[s]["grad"]))}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "hier_benchmark.json"))
    ap.add_argument("--timing-only", dest="timing_only", action="store_true")
    args = ap.parse_args()
    panel = load_panel()
    res = {"machine": platform.machine(), "platform": platform.platform(),
           "cpu_count": os.cpu_count(), "timing": [timing(panel, n) for n in (1, 5, 27)]}
    print(json.dumps(res, indent=2), flush=True)
    if not args.timing_only:
        res["accuracy_at_prior_draws_27_districts"] = accuracy(panel)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
