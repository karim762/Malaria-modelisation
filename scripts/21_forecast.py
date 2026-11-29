"""Chronological evaluation of 1-12 month forecasts (docs/forecasting.md).

For each origin (January 2020, 2021, 2022, 2023), using only the months before
it (malaria.forecast.cut_panel: also the population from the 2008 and 2018
censuses only):

1. the common biology is recalibrated: NUTS on Ntcheu (2 chains, 500 warm-up
   and 500 kept iterations), posterior medians of the common parameters, with
   R-hat, ESS and divergences recorded;
2. each district is fitted at its mode with that calibration
   (scripts/20_district_fits.py);
3. forecasts for the next 12 months: rainfall at the training climatology
   (the forecast) or at its observed value (the "oracle" comparison); future
   yearly levels drawn from the random walk; AR(1) Student-t residuals
   continued from the last observed month; parameters fixed at the mode;
4. baselines on log(1 + Y): seasonal naive and SARIMA (order by AIC);
5. scores against the observed months: CRPS of log(1 + Y), absolute error of
   the predictive median, coverage of the central 80% interval.

    python scripts/21_forecast.py run 2020
    python scripts/21_forecast.py summarise
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_sample

from malaria import fit
from malaria import forecast as fc
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cache" / "forecast"
ORIGINS = ("2020", "2021", "2022", "2023")
HORIZON, N_DRAWS = 12, 500
COMMON = ["log_alpha", "log_g", "log_inv_r", "D", "delay", "phi", "nu_m1", "sigma_year"]

_spec = importlib.util.spec_from_file_location("district_fits",
                                               ROOT / "scripts" / "20_district_fits.py")
df = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(df)


def calibrate(cut: pd.DataFrame, origin: str) -> dict:
    inp = district_inputs(cut, "Ntcheu", lag=0)
    d = fit.make_data(inp, constant_temperature=True)
    t0 = time.time()
    mcmc = MCMC(NUTS(fit.model, dense_mass=True, init_strategy=init_to_sample,
                     max_tree_depth=8, target_accept_prob=0.85),
                num_warmup=500, num_samples=500, num_chains=2, chain_method="sequential",
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(int(origin)), d, extra_fields=("diverging",))
    s = mcmc.get_samples(group_by_chain=True)
    idata = az.from_dict({"posterior": {k: np.asarray(s[k]) for k in COMMON + ["log_R_ref"]}})
    summ = az.summary(idata, round_to="none")
    return {"medians": {k: float(np.median(np.asarray(s[k]))) for k in COMMON},
            "max_rhat": float(summ["r_hat"].max()),
            "min_ess_bulk": float(summ["ess_bulk"].min()),
            "min_ess_tail": float(summ["ess_tail"].min()),
            "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
            "seconds": round(time.time() - t0), "summary": summ[["mean", "r_hat", "ess_bulk"]]
            .round(4).to_dict(orient="index")}


def score(samples_log1p: np.ndarray, y_obs: np.ndarray) -> dict:
    x = np.log1p(y_obs)
    q10, q50, q90 = np.percentile(samples_log1p, [10, 50, 90], axis=0)
    return {"crps": [fc.crps_samples(samples_log1p[:, h], x[h]) for h in range(len(x))],
            "abs_error": np.abs(q50 - x).tolist(),
            "covered_80": ((x >= q10) & (x <= q90)).astype(int).tolist(),
            "median": q50.tolist(), "q10": q10.tolist(), "q90": q90.tolist()}


def run(origin_year: str) -> None:
    origin = f"{origin_year}-01-01"
    odir = OUT / origin_year
    odir.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    cut = fc.cut_panel(panel, origin)
    assert cut["date"].max() < pd.Timestamp(origin)
    names = sorted(cut["name"].unique())
    calib_path = odir / "calibration.json"
    if not calib_path.exists():
        calib_path.write_text(json.dumps(calibrate(cut, origin_year), indent=1))
    calib = json.loads(calib_path.read_text())
    print(f"{origin_year}: calibration R-hat {calib['max_rhat']:.3f}, ESS "
          f"{calib['min_ess_bulk']:.0f}, divergences {calib['divergences']}", flush=True)
    med = calib["medians"]
    rng = np.random.default_rng(int(origin_year))
    future = panel[(panel["date"] >= pd.Timestamp(origin)) &
                   (panel["date"] < pd.Timestamp(origin) + pd.DateOffset(months=HORIZON))]
    for name in names:
        path = odir / f"{name}.json"
        if path.exists():
            continue
        res = df.fit_district(name, cut, "main", "median", rng, medians=med)
        inp = district_inputs(cut, name, lag=0)
        d = fit.make_data(inp, constant_temperature=True)
        n_train = int(d.days.shape[0])
        obs = future[future["name"] == name].sort_values("date")
        months = obs["month"].to_numpy()
        pop_f = fc.future_population(cut, name, HORIZON)
        # oracle rainfall: observed, standardised with the training mean and sd
        g = cut[cut["name"] == name]
        lr = np.log1p(g["rain_chirps_mm"].to_numpy())
        z_obs = (np.log1p(obs["rain_chirps_mm"].to_numpy()) - lr.mean()) / lr.std()
        prm = res["params"]
        th = fit.theta_from(med["log_alpha"], prm["log_R_ref"], med["log_g"], med["log_inv_r"],
                            med["D"], prm["beta"], prm["log_tau"], d.temp_ref)
        last_resid = float(d.log_y[-1] - res["log_m"][-1])
        out = {"district": name, "fit": {k: v for k, v in res.items()
                                         if k not in ("log_m", "params")}}
        y_obs = obs["cases"].to_numpy(float)
        for variant, z_f in (("model", None), ("model_oracle_rain", z_obs)):
            d_ext = fc.extend_data(d, months, pop_f, z_f)
            draws = fc.simulate_paths(th, jnp.asarray(prm["eps_year"]), med["sigma_year"],
                                      float(1 / (1 + np.exp(-prm["logit_rho"]))), med["delay"],
                                      d_ext, n_train, last_resid, med["phi"], prm["sigma"],
                                      1 + med["nu_m1"], N_DRAWS,
                                      jax.random.PRNGKey(rng.integers(1 << 30)))
            out[variant] = score(np.log1p(np.exp(draws)), y_obs)
        y_train = np.where(g["adjusted"].to_numpy(), np.nan, g["cases"].to_numpy(float))
        out["seasonal_naive"] = score(fc.seasonal_naive(y_train, HORIZON, N_DRAWS, rng), y_obs)
        mu, sd, order = fc.sarima(y_train, HORIZON)
        x = np.log1p(y_obs)
        out["sarima"] = {"crps": [fc.crps_gaussian(mu[h], sd[h], x[h]) for h in range(HORIZON)],
                         "abs_error": np.abs(mu - x).tolist(),
                         "covered_80": ((x >= mu - 1.2816 * sd) & (x <= mu + 1.2816 * sd))
                         .astype(int).tolist(),
                         "median": mu.tolist(), "q10": (mu - 1.2816 * sd).tolist(),
                         "q90": (mu + 1.2816 * sd).tolist(), "order": str(order)}
        out["observed_log1p"] = x.tolist()
        path.write_text(json.dumps(out))
        jax.clear_caches()
        print(f"{origin_year} {name:11s} CRPS model {np.mean(out['model']['crps']):.3f} "
              f"naive {np.mean(out['seasonal_naive']['crps']):.3f} "
              f"sarima {np.mean(out['sarima']['crps']):.3f}", flush=True)


METHODS = ("model", "model_oracle_rain", "sarima", "seasonal_naive")


def summarise() -> None:
    pl.setup()
    rows, calib = [], {}
    for o in ORIGINS:
        calib[o] = {k: v for k, v in json.loads((OUT / o / "calibration.json").read_text()).items()
                    if k != "summary"}
        for f in sorted((OUT / o).glob("*.json")):
            if f.name == "calibration.json":
                continue
            r = json.loads(f.read_text())
            for m in METHODS:
                for h in range(HORIZON):
                    rows.append({"origin": o, "district": r["district"], "method": m,
                                 "horizon": h + 1, "crps": r[m]["crps"][h],
                                 "abs_error": r[m]["abs_error"][h],
                                 "covered_80": r[m]["covered_80"][h]})
    t = pd.DataFrame(rows)
    overall = t.groupby("method")[["crps", "abs_error", "covered_80"]].mean()
    by_h = t.groupby(["method", "horizon"])["crps"].mean().unstack(0)
    by_o = t.groupby(["origin", "method"])["crps"].mean().unstack(1)
    # paired comparison: share of (origin, district) pairs where the model beats each baseline
    pair = t.groupby(["origin", "district", "method"])["crps"].mean().unstack(2)
    wins = {b: float(np.mean(pair["model"] < pair[b])) for b in ("sarima", "seasonal_naive")}
    res = {"calibration": calib, "n_forecasts_per_method": int(len(t) / len(METHODS)),
           "overall": overall.round(4).to_dict(orient="index"),
           "crps_by_horizon": by_h.round(4).to_dict(),
           "crps_by_origin": by_o.round(4).to_dict(orient="index"),
           "share_of_district_origins_where_model_has_lower_mean_crps": wins}
    (ROOT / "results" / "forecast_evaluation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "crps_by_horizon"}, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True)
    style = {"model": (pl.C1, "-", "model"), "model_oracle_rain": (pl.C1, ":", "model, observed rain (oracle)"),
             "sarima": (pl.TEXT, "-", "SARIMA"), "seasonal_naive": (pl.NEUTRAL, "-", "seasonal naive")}
    for m, (c, ls, lab) in style.items():
        axes[0].plot(by_h.index, by_h[m], color=c, ls=ls, marker="o", ms=3, label=lab)
    axes[0].set_xlabel("horizon (months)")
    axes[0].set_ylabel(r"mean CRPS of $\log(1+Y)$")
    axes[0].set_title("27 districts x 4 origins")
    axes[0].legend(fontsize=7)
    ax = axes[1]
    r = json.loads((OUT / "2022" / "Ntcheu.json").read_text())
    x = np.arange(1, HORIZON + 1)
    ax.fill_between(x, r["model"]["q10"], r["model"]["q90"], color=pl.C1, alpha=0.2, lw=0)
    ax.plot(x, r["model"]["median"], color=pl.C1, label="model, median and 80%")
    ax.plot(x, r["sarima"]["median"], color=pl.TEXT, lw=1, label="SARIMA mean")
    ax.plot(x, r["observed_log1p"], "o", color=pl.TEXT, ms=3, label="observed")
    ax.set_xlabel("month of 2022 (1 = January)")
    ax.set_ylabel(r"$\log(1+Y)$")
    ax.set_title("example: Ntcheu, origin January 2022")
    ax.legend(fontsize=7)
    pl.save(fig, ROOT / "figures" / "forecast_evaluation.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("origin", choices=ORIGINS)
    sub.add_parser("summarise")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.origin)
    else:
        summarise()


if __name__ == "__main__":
    main()
