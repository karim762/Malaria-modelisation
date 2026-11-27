"""Exploratory analysis: figures in figures/, numbers in results/eda.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from malaria import explore as ex
from malaria import plotting as pl
from malaria.data import load_panel

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
MONTHS = "JFMAMJJASOND"


def overview(p: pd.DataFrame) -> dict:
    nat = p.groupby("date").agg(cases=("cases", "sum"), pop=("pop", "sum"))
    nat["inc"] = 1000 * nat["cases"] / nat["pop"]
    order = p.groupby("name")["lat"].first().sort_values(ascending=False).index
    wide = p.pivot(index="name", columns="date", values="incidence").loc[order]

    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7.2), height_ratios=[1, 2.2],
                               sharex=True, constrained_layout=True)
    a.axvspan(pd.Timestamp("2013-01-01"), pd.Timestamp("2014-12-31"), color=pl.SHADE, lw=0)
    a.text(pd.Timestamp("2013-02-01"), nat["inc"].max() * 0.97,
           "2013-14\nadjusted\nby providers", va="top", fontsize=7, color=pl.TEXT_2)
    a.plot(nat.index, nat["inc"], color=pl.C1)
    a.set_ylabel("cases per 1,000\nper month")
    a.set_title("Malawi, confirmed outpatient malaria cases (27 districts)")
    a.set_ylim(0, None)

    x = mdates.date2num(wide.columns.to_pydatetime())
    lw = np.log10(wide.to_numpy())
    lo, hi = np.percentile(lw, [2, 98])
    im = b.imshow(lw, aspect="auto", cmap=pl.SEQ, vmin=lo, vmax=hi,
                  extent=[x[0], x[-1] + 30, len(wide) - 0.5, -0.5], interpolation="nearest")
    b.set_yticks(range(len(wide)), wide.index, fontsize=7)
    b.grid(False)
    b.set_title("Incidence by district, north (top) to south")
    b.xaxis_date()
    cb = fig.colorbar(im, ax=b, shrink=0.6, pad=0.01)
    cb.set_label("cases per 1,000 per month", color=pl.TEXT_2)
    ticks = [t for t in (5, 10, 20, 50, 100) if lo <= np.log10(t) <= hi]
    cb.set_ticks(np.log10(ticks), labels=[str(t) for t in ticks])
    cb.outline.set_visible(False)
    pl.save(fig, FIG / "eda_overview.png")

    annual = p.groupby("year").agg(cases=("cases", "sum"), pop=("pop", "mean"))
    annual = 1000 * annual["cases"] / (annual["pop"] * 27)
    return {"national_annual_incidence_per_1000": annual.round(1).to_dict(),
            "national_monthly_incidence_range": [round(nat["inc"].min(), 1),
                                                 round(nat["inc"].max(), 1)]}


def seasonality(p: pd.DataFrame) -> dict:
    summ = ex.seasonal_summary(p)
    periods = [(2005, 2011), (2012, 2016), (2017, 2023)]
    prof = ex.national_profiles(p, periods)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8), width_ratios=[1.2, 1],
                               constrained_layout=True)
    for col, c in zip(prof.columns, (pl.NEUTRAL, pl.C2, pl.C1)):
        a.plot(range(1, 13), prof[col], color=c, marker="o", ms=3.5, label=col)
        a.text(12.25, prof[col].iloc[-1], col, color=pl.TEXT_2, fontsize=7, va="center")
    a.axhline(1, color=pl.NEUTRAL, lw=0.6)
    a.set_xticks(range(1, 13), list(MONTHS))
    a.set_xlim(0.6, 13.6)
    a.set_ylabel("ratio to the annual mean")
    a.set_title("National seasonal profile, by period")
    a.legend(loc="upper right")

    s = summ.sort_values("lat", ascending=False)
    y = np.arange(len(s))
    b.hlines(y, s["ratio_2005_2011"], s["ratio_2017_2023"], color=pl.GRID, lw=2)
    b.plot(s["ratio_2005_2011"], y, "o", color=pl.NEUTRAL, ms=4, label="2005-2011")
    b.plot(s["ratio_2017_2023"], y, "o", color=pl.C1, ms=4, label="2017-2023")
    b.set_yticks(y, s["name"], fontsize=7)
    b.set_xscale("log")
    b.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    b.xaxis.set_minor_formatter(plt.NullFormatter())
    b.set_xlabel("peak / trough ratio of the seasonal profile")
    b.set_title("Seasonal amplitude by district (north at top)")
    b.invert_yaxis()
    b.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    pl.save(fig, FIG / "eda_seasonality.png")

    grew = (summ["ratio_2017_2023"] > summ["ratio_2005_2011"]).sum()
    return {
        "seasonal_strength": summ["seasonal_strength"].describe().round(2).to_dict(),
        "seasonal_strength_by_district": summ.set_index("name")["seasonal_strength"].round(2).to_dict(),
        "peak_month_counts": summ["peak_month"].value_counts().sort_index().to_dict(),
        "national_peak_trough_ratio": {c: round(float(prof[c].max() / prof[c].min()), 2)
                                       for c in prof.columns},
        "districts_with_larger_amplitude_2017_2023": int(grew),
        "median_ratio_2005_2011": round(float(summ["ratio_2005_2011"].median()), 2),
        "median_ratio_2017_2023": round(float(summ["ratio_2017_2023"].median()), 2),
    }


def climate_timing(p: pd.DataFrame) -> dict:
    p = p.assign(lr=np.log(p["incidence"]), lrain=np.log1p(p["rain_chirps_mm"]))
    variables = {"rainfall": "lrain", "soil wetness (surface)": "soilwet_top",
                 "temperature": "t2m_c"}
    phase, ccf = {}, {}
    for label, col in variables.items():
        phase[label], ccf[label] = [], []
        for _, g in p.groupby("district_id"):
            m = g["month"].to_numpy()
            phase[label].append(ex.seasonal_phase_lag(g[col], g["lr"], m))
            ccf[label].append(ex.prewhitened_ccf(g[col], g["lr"], m))
        ccf[label] = np.array(ccf[label])
    n_eff = len(p) // p["district_id"].nunique() - 7
    band = 2 / np.sqrt(n_eff)

    z = lambda v: (v - v.mean()) / v.std()
    clim = p.groupby("month").agg(lr=("lr", "mean"), rain=("lrain", "mean"),
                                  soil=("soilwet_top", "mean"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for col, c, lab in (("rain", pl.C2, "rainfall"), ("soil", pl.C3, "soil wetness"),
                        ("lr", pl.C1, "incidence")):
        a.plot(range(1, 13), z(clim[col]), color=c, marker="o", ms=3.5, label=lab)
    a.set_xticks(range(1, 13), list(MONTHS))
    a.set_ylabel("standardised monthly mean")
    a.set_title("Seasonal cycles, national mean")
    a.legend(loc="lower left")

    lags = np.arange(7)
    for (label, arr), c, off in zip(ccf.items(), (pl.C2, pl.C3, pl.C1), (-0.15, 0, 0.15)):
        q25, q50, q75 = np.percentile(arr, [25, 50, 75], axis=0)
        b.vlines(lags + off, q25, q75, color=c, lw=2)
        b.plot(lags + off, q50, "o", color=c, ms=4, label=label)
    b.axhspan(-band, band, color=pl.SHADE, lw=0)
    b.axhline(0, color=pl.NEUTRAL, lw=0.6)
    b.set_xticks(lags)
    b.set_xlabel("lag (months), covariate leading incidence")
    b.set_ylabel("cross-correlation of anomalies")
    b.set_title("Prewhitened anomalies: median and IQR over districts")
    b.legend(loc="lower right")
    pl.save(fig, FIG / "eda_climate_timing.png")

    out = {"phase_lag_counts": {
               k: {str(int(i)): int(j) for i, j in zip(*np.unique(v, return_counts=True))}
               for k, v in phase.items()},
           "ccf_band": round(band, 3)}
    for label, arr in ccf.items():
        out[f"ccf_median_{label}"] = np.round(np.median(arr, 0), 3).tolist()
        out[f"ccf_n_districts_above_band_{label}"] = (arr > band).sum(0).tolist()
    inter = {}
    for label, col, agg in (("rainfall", "rain_chirps_mm", "sum"),
                            ("soil wetness (surface)", "soilwet_top", "mean"),
                            ("soil wetness (root zone)", "soilwet_root", "mean"),
                            ("temperature", "t2m_c", "mean")):
        r = ex.interannual_correlation(p, col, agg)
        inter[label] = {"median_r": round(float(np.median(r)), 2),
                        "n_positive_significant": int((r > 0.514).sum()),
                        "n_negative_significant": int((r < -0.514).sum())}
    out["interannual_season_correlation"] = inter
    out["interannual_note"] = ("15 seasons per district (2006-2023 without 2013-2015); "
                               "|r| > 0.514 is p < 0.05 two-sided")
    return out


def residuals(p: pd.DataFrame) -> dict:
    R, meta = ex.remainders(p)
    rs = ex.residual_structure(R, meta)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    k = np.arange(1, 25)
    q25, q50, q75 = np.percentile(rs["acf"][:, 1:], [25, 50, 75], axis=0)
    a.fill_between(k, q25, q75, color=pl.C1, alpha=0.2, lw=0)
    a.plot(k, q50, color=pl.C1, marker="o", ms=3)
    a.axhline(0, color=pl.NEUTRAL, lw=0.6)
    a.set_xlabel("lag (months)")
    a.set_ylabel("autocorrelation")
    a.set_title("STL remainder: median ACF and IQR over districts")

    b.plot(rs["dist"], rs["corr"], "o", color=pl.NEUTRAL, ms=2.5, alpha=0.6)
    dd = np.linspace(0, rs["dist"].max(), 200)
    amp, ell = rs["exp_fit"]
    b.plot(dd, amp * np.exp(-dd / ell), color=pl.C1)
    b.text(dd[-1], amp * np.exp(-dd[-1] / ell) - 0.08,
           f"{amp:.2f} exp(-d / {ell:.0f} km)", ha="right", fontsize=7, color=pl.TEXT_2)
    b.axhline(0, color=pl.NEUTRAL, lw=0.6)
    b.set_xlabel("distance between districts (km)")
    b.set_ylabel("correlation of remainders")
    b.set_title("Spatial dependence of remainders (351 pairs)")
    pl.save(fig, FIG / "eda_residuals.png")
    return {"acf_median_lags_1_6_12": np.round(np.median(rs["acf"], 0)[[1, 2, 3, 4, 5, 6, 12]], 2).tolist(),
            "pacf_median_lags_1_3": np.round(np.median(rs["pacf"], 0)[1:4], 2).tolist(),
            "spatial_exp_fit": {"amplitude": round(amp, 2), "range_km": round(ell)},
            "remainder_pc1_share": round(rs["pc1_share"], 2)}


def noise(p: pd.DataFrame) -> dict:
    summ, z = ex.noise_summary(p)
    nu = ex.student_t_df(z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    zs = np.sort(z)
    q = stats.norm.ppf((np.arange(1, len(zs) + 1) - 0.5) / len(zs))
    a.plot(q, zs, "o", color=pl.C1, ms=2)
    a.plot([-4, 4], [-4, 4], color=pl.NEUTRAL, lw=0.8)
    a.set_xlabel("normal quantile")
    a.set_ylabel("log residual / district MAD")
    a.set_title("Log-scale residuals: heavy tails, mostly downward")

    mu = np.geomspace(summ["mean_cases"].min() * 0.8, summ["mean_cases"].max() * 1.2, 50)
    b.plot(summ["mean_cases"], summ["mad_log"], "o", color=pl.C1, ms=4)
    b.plot(mu, 1 / np.sqrt(mu), color=pl.NEUTRAL, lw=1)
    b.text(mu[-1], 1 / np.sqrt(mu[-1]) * 1.4, "Poisson", ha="right", fontsize=7, color=pl.TEXT_2)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks([3000, 10000, 30000], ["3,000", "10,000", "30,000"])
    b.set_yticks([0.005, 0.01, 0.03, 0.1, 0.3], ["0.005", "0.01", "0.03", "0.1", "0.3"])
    b.xaxis.set_minor_formatter(plt.NullFormatter())
    b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.set_xlabel("mean monthly cases in the district")
    b.set_ylabel("robust sd of log residuals")
    b.set_title("Noise scale does not shrink with size")
    pl.save(fig, FIG / "eda_noise.png")
    r = np.corrcoef(np.log(summ["mean_cases"]), summ["mad_log"])[0, 1]
    return {"mad_log": summ["mad_log"].describe().round(3).to_dict(),
            "corr_log_mean_vs_mad": round(float(r), 2),
            "poisson_sd_at_median_count": round(float(1 / np.sqrt(summ["mean_cases"].median())), 4),
            "share_beyond_4mad": round(float(np.mean(np.abs(z) > 4)), 3),
            "share_beyond_4mad_normal": float(f"{2 * stats.norm.sf(4):.1e}"),
            "share_of_extremes_that_are_low": round(float(np.mean(z[np.abs(z) > 4] < 0)), 2),
            "student_t_df": round(nu, 1)}


def population(p: pd.DataFrame) -> dict:
    names = ["Lilongwe", "Mwanza", "Mzimba"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), constrained_layout=True)
    for ax, n in zip(axes, names):
        g = p[p["name"] == n]
        ax.plot(g["date"], g["population"] / 1e6, color=pl.C2, label="provider file")
        ax.plot(g["date"], g["pop"] / 1e6, color=pl.C1, label="census-based")
        ax.set_title(n)
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(mdates.YearLocator(6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("population (millions)")
    axes[0].legend(loc="lower left")
    pl.save(fig, FIG / "eda_population.png")
    ratio = (p["population"] / p["pop"])
    worst = p.assign(r=ratio).groupby("name")["r"].agg(["min", "max"]).round(2)
    off = worst[(worst["min"] < 0.85) | (worst["max"] > 1.15)]
    return {"provider_over_census_ratio_extremes": off.to_dict(orient="index"),
            "share_district_months_within_10pct": round(float(((ratio - 1).abs() < 0.10).mean()), 3)}


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    pl.setup()
    p = load_panel()
    out = {"overview": overview(p), "seasonality": seasonality(p),
           "climate_timing": climate_timing(p), "residuals": residuals(p),
           "noise": noise(p), "population": population(p)}
    with open(RES / "eda.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
