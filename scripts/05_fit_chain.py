"""Run one NUTS chain for one district and save it to results/cache/.

Chains are run as separate processes so that they can run in parallel and so
that each starts from its own draw from the prior (dispersed initialisation).

    python scripts/05_fit_chain.py --chain 0 [--district Ntcheu] [--variant main]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import numpy as np
from numpyro.infer import MCMC, NUTS, init_to_sample

from malaria import fit
from malaria.data import load_panel
from malaria.inputs import district_inputs

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"

VARIANTS = {
    # rainfall without lag (the breeding-site compartment carries the delay),
    # incubation period at the mean temperature
    "main": dict(lag=0, constant_temperature=True),
    # same, with the degree-day incubation period following monthly temperature
    "degree_days": dict(lag=0, constant_temperature=False),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", type=int, required=True)
    ap.add_argument("--district", default="Ntcheu")
    ap.add_argument("--variant", default="main", choices=list(VARIANTS))
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    args = ap.parse_args()

    v = VARIANTS[args.variant]
    inp = district_inputs(load_panel(), args.district, lag=v["lag"])
    data = fit.make_data(inp, constant_temperature=v["constant_temperature"])
    kernel = NUTS(fit.model, init_strategy=init_to_sample, dense_mass=True,
                  max_tree_depth=8, target_accept_prob=0.85)
    mcmc = MCMC(kernel, num_warmup=args.warmup, num_samples=args.samples,
                num_chains=1, progress_bar=False)
    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(1000 + args.chain), data,
             extra_fields=("num_steps", "diverging", "energy", "accept_prob"))
    samples = {k: np.asarray(x) for k, x in mcmc.get_samples().items()}
    extra = {k: np.asarray(x) for k, x in mcmc.get_extra_fields().items()}
    seconds = time.time() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{args.district}_{args.variant}_chain{args.chain}.npz"
    np.savez_compressed(out, seconds=seconds,
                        **{f"s_{k}": x for k, x in samples.items()},
                        **{f"x_{k}": x for k, x in extra.items()})
    print(f"chain {args.chain}: {seconds:.0f} s, steps {extra['num_steps'].mean():.0f}, "
          f"divergences {int(extra['diverging'].sum())}, saved {out.name}", flush=True)


if __name__ == "__main__":
    main()
