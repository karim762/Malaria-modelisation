"""District fits with the biology common to all districts calibrated on Ntcheu.

The parameters that one district's data do not identify, or that describe the
parasite, the human host and the vectors (alpha = ac, the mosquito death rate
g, the duration of infection 1/r, the degree-days D, the reporting delay, phi,
nu and the scale of the yearly random walk), are fixed at the medians of the
full NUTS posterior for Ntcheu (docs/inference.md, Section 10). For each
district, the single-district model then has R_ref, beta, tau, rho, sigma and
the 19 yearly innovations free, with the priors of docs/inference.md,
Section 4, and its posterior mode is found with L-BFGS (32 ETDRK4 steps per
month). This replaces the hierarchical MAP, which did not give plausible
values (docs/hierarchical.md, Section 7).

Settings: 1/r at the Ntcheu median (177 days), and at 90 and 300 days for the
sensitivity of R0 along the (r, rho) ridge. In the main setting each district
is fitted from two starts.

    python scripts/20_district_fits.py run --part 0 --of 2
    python scripts/20_district_fits.py summarise

Writes results/ntcheu_common_medians.json (once), results/district_fits.json,
figures/r0_districts.png, figures/district_fits.png and, when
covariates/districts_malawi.geojson exists, figures/r0_map.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
from jax.flatten_util import ravel_pytree
from numpyro.infer import init_to_median
from numpyro.infer.util import constrain_fn, initialize_model
from scipy import optimize

from malaria import fit
from malaria import forced as fm
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"
OUT = CACHE / "district_fits"
MEDIANS = ROOT / "results" / "ntcheu_common_medians.json"
GEO = ROOT / "covariates" / "districts_malawi.geojson"
COMMON = ["log_alpha", "log_g", "log_inv_r", "D", "delay", "phi", "nu_m1", "sigma_year"]
SETTINGS = {"main": None, "inv_r_90": 90.0, "inv_r_300": 300.0}
FREE = ["log_R_ref", "beta", "log_tau", "logit_rho", "sigma"]


def common_medians() -> dict:
    """Medians of the Ntcheu posterior for the common parameters, from the saved
    chains if present (written once to results/), else from results/."""
    files = sorted(CACHE.glob("Ntcheu_main_chain*.npz"))
    if files:
        z = [np.load(f) for f in files]
        med = {k: float(np.median(np.concatenate([a[f"s_{k}"] for a in z]))) for k in COMMON}
        MEDIANS.write_text(json.dumps({"source": "NUTS posterior, Ntcheu, 4 x 1000 draws "
                                       "(docs/inference.md, Section 10)", "medians": med},
                                      indent=2))
    return json.loads(MEDIANS.read_text())["medians"]


def district_model(name: str, panel, inv_r: float | None, medians: dict | None = None):
    inp = district_inputs(panel, name, lag=0)
    d = fit.make_data(inp, constant_temperature=True)
    med = common_medians() if medians is None else medians
    fixed = {k: jnp.asarray(v) for k, v in med.items()}
    if inv_r is not None:
        fixed["log_inv_r"] = jnp.asarray(np.log(inv_r))
    model = numpyro.handlers.condition(fit.model, fixed)
    return d, model


def lbfgs(vg, x, maxiter=3000):
    r = optimize.minimize(lambda v: tuple(map(np.asarray, vg(jnp.asarray(v)))), x, jac=True,
                          method="L-BFGS-B", options={"maxiter": maxiter, "maxcor": 30,
                                                      "ftol": 1e-14, "gtol": 1e-7})
    return r


def fit_district(name, panel, setting, start, rng, medians=None):
    """Posterior mode for one district. `medians` replaces the Ntcheu calibration
    (used by the forecast evaluation, with a calibration on training months)."""
    med = common_medians() if medians is None else medians
    d, model = district_model(name, panel, SETTINGS[setting], med)
    info = initialize_model(jax.random.PRNGKey(0), model, model_args=(d,),
                            init_strategy=init_to_median(num_samples=15))
    z0 = info.param_info.z
    if start == "shifted":          # a second, distant start
        z0 = {**z0, "log_R_ref": z0["log_R_ref"] + 1.0, "logit_rho": z0["logit_rho"] - 1.0,
              "log_tau": z0["log_tau"] + 0.5,
              "eps_year": jnp.asarray(rng.normal(0, 0.5, z0["eps_year"].shape))}
    flat, unravel = ravel_pytree(z0)
    vg = jax.jit(jax.value_and_grad(lambda v: info.potential_fn(unravel(v))))
    t0 = time.time()
    x, nit = np.asarray(flat), 0
    for _ in range(4):                       # restart while not converged
        r = lbfgs(vg, x)
        x, nit = r.x, nit + r.nit
        g = np.asarray(vg(jnp.asarray(x))[1])
        if np.abs(g).max() < 1e-3:
            break
    z = unravel(jnp.asarray(x))
    vals = constrain_fn(model, (d,), {}, z, return_deterministic=True)
    # Conditioned sites are not returned by constrain_fn: take them from the
    # values the model was conditioned on, including 1/r of the setting, so that
    # lam is computed with the same r as in the fit.
    cur = {**med, **({"log_inv_r": np.log(SETTINGS[setting])} if SETTINGS[setting] else {})}
    th = fit.theta_from(*(float(vals[k]) if k in vals else float(cur[k])
                          for k in ("log_alpha", "log_R_ref", "log_g", "log_inv_r", "D", "beta",
                                    "log_tau")), d.temp_ref)
    th = fm.Theta(*(float(v) for v in th))
    r0 = fm.climatological_r0(th, np.asarray(d.clim_days), np.asarray(d.clim_z),
                              np.asarray(d.clim_temp), h=1.0)
    resid = np.asarray(d.log_y - vals["log_m"])[np.asarray(d.mask)]
    return {"district": name, "setting": setting, "start": start,
            "log_density": -float(r.fun), "iterations": int(nit),
            "grad_max": float(np.abs(g).max()), "seconds": round(time.time() - t0, 1),
            "R_ref": float(np.exp(vals["log_R_ref"])), "beta": float(vals["beta"]),
            "tau_days": float(np.exp(vals["log_tau"])),
            "rho": float(1 / (1 + np.exp(-vals["logit_rho"]))), "sigma": float(vals["sigma"]),
            "climatological_r0": float(r0), "rmse_log": float(np.sqrt(np.mean(resid ** 2))),
            "log_m": np.asarray(vals["log_m"]).round(5).tolist(),
            "params": {"eps_year": np.asarray(vals["eps_year"]).tolist(),
                       **{k: float(vals[k]) for k in ("log_R_ref", "beta", "log_tau",
                                                      "logit_rho", "sigma")}}}


def run(part: int, of: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    names = sorted(panel["name"].unique())[part::of]
    rng = np.random.default_rng(part)
    for name in names:
        for setting in SETTINGS:
            for start in (("median", "shifted") if setting == "main" else ("median",)):
                path = OUT / f"{name}_{setting}_{start}.json"
                if path.exists():
                    continue
                res = fit_district(name, panel, setting, start, rng)
                path.write_text(json.dumps(res))
                jax.clear_caches()          # each district compiles its own functions
                print(f"{name:11s} {setting:9s} {start:7s} R0 {res['climatological_r0']:.2f} "
                      f"logp {res['log_density']:.2f} grad {res['grad_max']:.1e} "
                      f"{res['seconds']:.0f} s", flush=True)


PRIOR = {"R_ref": (np.log(30.0), 1.5, np.log), "beta": (0.5, 0.5, lambda x: x),
         "tau_days": (np.log(14.0), 0.6, np.log), "rho": (np.log(0.25), 1.0, lambda p: np.log(p / (1 - p)))}


def summarise() -> None:
    pl.setup()
    panel = load_panel()
    names = sorted(panel["name"].unique())
    fits = {(n, s, st): json.loads((OUT / f"{n}_{s}_{st}.json").read_text())
            for n in names for s in SETTINGS
            for st in (("median", "shifted") if s == "main" else ("median",))}
    out = {"common_parameters_fixed_at": common_medians(), "districts": {}}
    for n in names:
        a, b = fits[n, "main", "median"], fits[n, "main", "shifted"]
        best = a if a["log_density"] >= b["log_density"] else b
        row = {k: round(best[k], 4) for k in ("R_ref", "beta", "tau_days", "rho", "sigma",
                                               "climatological_r0", "rmse_log", "grad_max")}
        row["starts_log_density_gap"] = round(abs(a["log_density"] - b["log_density"]), 4)
        row["starts_r0_gap"] = round(abs(a["climatological_r0"] - b["climatological_r0"]), 4)
        row["r0_inv_r_90"] = round(fits[n, "inv_r_90", "median"]["climatological_r0"], 4)
        row["r0_inv_r_300"] = round(fits[n, "inv_r_300", "median"]["climatological_r0"], 4)
        row["prior_z"] = {k: round(float((f(best[k]) - m) / s), 2) for k, (m, s, f) in PRIOR.items()}
        out["districts"][n] = row
    r0 = np.array([out["districts"][n]["climatological_r0"] for n in names])
    lo = np.array([min(out["districts"][n][k] for k in ("r0_inv_r_90", "r0_inv_r_300",
                                                         "climatological_r0")) for n in names])
    hi = np.array([max(out["districts"][n][k] for k in ("r0_inv_r_90", "r0_inv_r_300",
                                                         "climatological_r0")) for n in names])
    out["summary"] = {
        "r0_min_median_max": [float(r0.min()), float(np.median(r0)), float(r0.max())],
        "largest_relative_change_90_300": float(np.max((hi - lo) / r0)),
        "largest_start_gap_log_density": float(max(d["starts_log_density_gap"] for d in out["districts"].values())),
        "largest_grad_max": float(max(d["grad_max"] for d in out["districts"].values())),
        "districts_with_prior_z_above_2": {n: {k: z for k, z in d["prior_z"].items() if abs(z) > 2}
                                            for n, d in out["districts"].items()
                                            if any(abs(z) > 2 for z in d["prior_z"].values())}}
    (ROOT / "results" / "district_fits.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=1))

    order = np.argsort(r0)
    fig, ax = plt.subplots(figsize=(5.2, 6.4), constrained_layout=True)
    y = np.arange(len(names))
    ax.hlines(y, lo[order], hi[order], color=pl.NEUTRAL, lw=2.5)
    ax.plot(r0[order], y, "o", color=pl.C1, ms=5)
    ax.set_yticks(y, [names[i] for i in order], fontsize=8)
    ax.axvline(1, color=pl.TEXT_2, lw=0.6, ls="--")
    ax.set_xlim(left=0.8)
    ax.set_xlabel(r"climatological $R_0$ (one-generation scale)")
    ax.set_title("dot: 1/r = 177 days; bar: 1/r from 90 to 300 days", fontsize=9)
    pl.save(fig, ROOT / "figures" / "r0_districts.png")

    fig, axes = plt.subplots(5, 6, figsize=(12, 8.5), sharex=True, constrained_layout=True)
    for ax, n in zip(axes.flat, names):
        inp = district_inputs(panel, n, lag=0)
        d = fit.make_data(inp, constant_temperature=True)
        t = np.arange(1, d.z.shape[0])
        obs = np.where(np.asarray(d.mask), np.asarray(d.log_y), np.nan)
        best = fits[n, "main", "median"]
        ax.plot(t, obs, color=pl.NEUTRAL, lw=0.7)
        ax.plot(t, best["log_m"], color=pl.C1, lw=0.9)
        ax.set_title(n, fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(names):]:
        ax.set_axis_off()
    fig.suptitle("log monthly cases: data (grey) and median at the mode (colour), 2005-2023",
                 fontsize=9)
    pl.save(fig, ROOT / "figures" / "district_fits.png")

    if GEO.exists():
        import geopandas as gpd
        import pandas as pd
        gdf = gpd.read_file(GEO)
        ids = pd.read_csv(ROOT / "data" / "district_map.csv")[["district_id", "name"]]
        gdf = gdf.drop(columns=[c for c in ("name",) if c in gdf]).merge(ids, on="district_id")
        gdf["r0"] = gdf["name"].map(dict(zip(names, r0)))
        fig, ax = plt.subplots(figsize=(3.6, 6.4), constrained_layout=True)
        gdf.plot(column="r0", ax=ax, cmap="Blues", edgecolor="white", linewidth=0.5, legend=True,
                 legend_kwds={"label": r"climatological $R_0$", "shrink": 0.6})
        ax.set_axis_off()
        ax.set_title("Malawi, 27 districts\n(common biology calibrated on Ntcheu)", fontsize=9)
        pl.save(fig, ROOT / "figures" / "r0_map.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--of", type=int, default=1)
    sub.add_parser("summarise")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.part, args.of)
    else:
        summarise()


if __name__ == "__main__":
    main()
