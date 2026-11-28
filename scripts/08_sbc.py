"""Simulation-based calibration (Talts et al., 2018) for the Ntcheu model.

Each replicate draws parameters from the prior, simulates monthly cases from
the full model (AR(1) Student-t residuals), refits with NUTS, and records the
rank of the true value among thinned posterior draws. If the inference is
calibrated, ranks are uniform. Replicates run as separate processes:

    python scripts/08_sbc.py run --start 0 --stop 10
    python scripts/08_sbc.py summarise
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
from numpyro.infer import MCMC, NUTS, Predictive, init_to_sample
from scipy import stats

from malaria import fit
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

ROOT = Path(__file__).resolve().parents[1]
FIG, RES, CACHE = ROOT / "figures", ROOT / "results", ROOT / "results" / "cache" / "sbc"
WARMUP, SAMPLES, THIN = 400, 400, 4          # 100 thinned draws: ranks 0..100
KEYS = ["log_R_ref", "log_g", "log_inv_r", "log_tau", "logit_rho", "beta", "sigma",
        "phi", "sigma_year"]


def data_and_truth(seed: int):
    inp = district_inputs(load_panel(), "Ntcheu", lag=0)
    data = fit.make_data(inp, constant_temperature=True)
    rng = np.random.default_rng(seed)
    # nu has an improper base measure in the model (truncated Gamma written as a
    # factor), so it is drawn here and the model is conditioned on it
    g = stats.gamma(a=2.0, scale=10.0)
    nu_m1 = g.ppf(rng.uniform(g.cdf(1.0), 1.0)) - 1.0
    conditioned = numpyro.handlers.condition(fit.model, {"nu_m1": jnp.asarray(nu_m1)})
    prior = Predictive(conditioned, num_samples=1)(jax.random.PRNGKey(seed), data)
    truth = {k: np.asarray(v[0]) for k, v in prior.items()}
    truth["nu_m1"] = np.asarray(nu_m1)
    T = truth["log_m"].shape[0]
    nu = 1 + float(truth["nu_m1"])
    innov = float(truth["sigma"]) * rng.standard_t(nu, size=T)
    e = np.zeros(T)
    e[0] = innov[0] / np.sqrt(1 - float(truth["phi"]) ** 2)
    for t in range(1, T):
        e[t] = float(truth["phi"]) * e[t - 1] + innov[t]
    sim = data._replace(log_y=jnp.asarray(truth["log_m"] + e))
    return sim, truth


def run(start: int, stop: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for rep in range(start, stop):
        out = CACHE / f"rep{rep:03d}.json"
        if out.exists():
            continue
        sim, truth = data_and_truth(10_000 + rep)
        if not np.all(np.isfinite(np.asarray(sim.log_y)[np.asarray(sim.mask)])):
            # infection dies out under these prior draws: no cases to fit
            out.write_text(json.dumps({"rep": rep, "skipped": "extinction"}))
            continue
        mcmc = MCMC(NUTS(fit.model, init_strategy=init_to_sample, dense_mass=True,
                         max_tree_depth=8, target_accept_prob=0.85),
                    num_warmup=WARMUP, num_samples=SAMPLES, progress_bar=False)
        mcmc.run(jax.random.PRNGKey(rep), sim, extra_fields=("diverging",))
        post = mcmc.get_samples()
        res = {"rep": rep, "divergences": int(mcmc.get_extra_fields()["diverging"].sum()),
               "ranks": {k: int(np.sum(np.asarray(post[k])[::THIN] < truth[k])) for k in KEYS},
               "covered_90": {k: bool(np.percentile(post[k], 5) <= truth[k]
                                      <= np.percentile(post[k], 95)) for k in KEYS},
               "truth": {k: float(truth[k]) for k in KEYS}}
        out.write_text(json.dumps(res))
        print(f"rep {rep}: divergences {res['divergences']}", flush=True)


def summarise() -> None:
    allreps = [json.loads(p.read_text()) for p in sorted(CACHE.glob("rep*.json"))]
    reps = [r for r in allreps if "skipped" not in r]
    n = len(reps)
    L = SAMPLES // THIN
    out = {"replicates": n, "skipped_extinct": len(allreps) - n, "ranks_out_of": L,
           "replicates_with_divergences": int(sum(r["divergences"] > 0 for r in reps))}
    fig, axes = plt.subplots(1, len(KEYS), figsize=(12, 2.2), constrained_layout=True, sharey=True)
    for ax, k in zip(axes, KEYS):
        ranks = np.array([r["ranks"][k] for r in reps])
        # uniformity on [0, L]: Kolmogorov-Smirnov on (rank + U) / (L + 1)
        u = (ranks + np.random.default_rng(0).uniform(size=n)) / (L + 1)
        out[k] = {"ks_p_value": float(stats.kstest(u, "uniform").pvalue),
                  "coverage_90": float(np.mean([r["covered_90"][k] for r in reps]))}
        ax.hist(ranks, bins=np.linspace(0, L + 1, 6), color=pl.C1, alpha=0.8)
        ax.axhline(n / 5, color=pl.NEUTRAL, lw=0.8)
        ax.set_title(k, fontsize=7)
        ax.set_xticks([])
    # pooled over parameters (not independent within a replicate): share of
    # 90% intervals that contain the truth, with a Clopper-Pearson 90% interval
    cov = np.array([[r["covered_90"][k] for k in KEYS] for r in reps]).ravel()
    ci = stats.binomtest(int(cov.sum()), cov.size).proportion_ci(0.9)
    out["pooled_coverage_90"] = {"covered": int(cov.sum()), "intervals": int(cov.size),
                                 "share": float(cov.mean()),
                                 "clopper_pearson_90": [float(ci.low), float(ci.high)]}
    axes[0].set_ylabel("replicates")
    fig.suptitle(f"SBC rank histograms, {n} replicates (line: uniform)", fontsize=9, x=0.01,
                 ha="left")
    pl.save(fig, FIG / "sbc_ntcheu.png")
    with open(RES / "sbc_ntcheu.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", type=int, required=True)
    r.add_argument("--stop", type=int, required=True)
    sub.add_parser("summarise")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.start, args.stop)
    else:
        summarise()


if __name__ == "__main__":
    main()
