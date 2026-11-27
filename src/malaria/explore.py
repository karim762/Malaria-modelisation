"""Exploratory analysis of the district-month panel.

Every function takes the panel from `malaria.data.load_panel` (or arrays from
it) and returns plain numbers or data frames; plotting lives in
`scripts/01_explore.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf

PERIOD = 12


def stl_log(y: np.ndarray, **kw):
    """Robust STL of a monthly series on the log scale."""
    return STL(np.log(y), period=PERIOD, robust=True, **kw).fit()


def strength(component: np.ndarray, resid: np.ndarray) -> float:
    """Wang-Smith-Hyndman strength: 1 - Var(R) / Var(C + R), floored at 0."""
    return max(0.0, 1.0 - np.var(resid) / np.var(component + resid))


def detrended_profile(lr: np.ndarray, month: np.ndarray, year: np.ndarray) -> pd.Series:
    """Mean of log values by calendar month after removing each year's mean."""
    df = pd.DataFrame({"lr": lr, "month": month, "year": year})
    df["d"] = df["lr"] - df.groupby("year")["lr"].transform("mean")
    return df.groupby("month")["d"].mean()


# ------------------------------------------------------------- seasonality


def seasonal_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, g in panel.groupby("district_id"):
        fit = stl_log(g["incidence"].to_numpy())
        early = g["year"].between(2005, 2011)
        late = g["year"].between(2017, 2023)
        lr = np.log(g["incidence"].to_numpy())
        pe = detrended_profile(lr[early], g["month"][early], g["year"][early])
        pl = detrended_profile(lr[late], g["month"][late], g["year"][late])
        prof = detrended_profile(lr, g["month"], g["year"])
        rows.append({
            "district_id": d, "name": g["name"].iloc[0], "lat": g["lat"].iloc[0],
            "seasonal_strength": strength(fit.seasonal, fit.resid),
            "trend_strength": strength(fit.trend, fit.resid),
            "peak_month": int(prof.idxmax()), "trough_month": int(prof.idxmin()),
            "peak_trough_ratio": float(np.exp(prof.max() - prof.min())),
            "ratio_2005_2011": float(np.exp(pe.max() - pe.min())),
            "ratio_2017_2023": float(np.exp(pl.max() - pl.min())),
            "profile_corr_early_late": float(np.corrcoef(pe, pl)[0, 1]),
        })
    return pd.DataFrame(rows)


def national_profiles(panel: pd.DataFrame, periods) -> pd.DataFrame:
    """Seasonal profile of national cases (ratio to the annual mean) by period."""
    nat = panel.groupby(["year", "month"])["cases"].sum().reset_index()
    out = {}
    for lo, hi in periods:
        h = nat[nat["year"].between(lo, hi)]
        prof = detrended_profile(np.log(h["cases"].to_numpy()), h["month"], h["year"])
        out[f"{lo}-{hi}"] = np.exp(prof)
    return pd.DataFrame(out)


# ----------------------------------------------------- climate-case timing


def climatology(x: np.ndarray, month: np.ndarray) -> np.ndarray:
    return pd.Series(x).groupby(np.asarray(month)).mean().to_numpy()


def seasonal_phase_lag(x, y, month) -> int:
    """Lag k (months, 0-11) maximising corr(clim_x shifted by k, clim_y)."""
    cx, cy = climatology(x, month), climatology(y, month)
    corr = [np.corrcoef(np.roll(cx, k), cy)[0, 1] for k in range(PERIOD)]
    return int(np.argmax(corr))


def prewhitened_ccf(x, y, month, max_lag: int = 6, max_ar: int = 6) -> np.ndarray:
    """Cross-correlation of monthly anomalies, x leading y by 0..max_lag.

    Both series lose their monthly climatology; y also loses a 25-month centred
    moving average (slow trends from interventions and reporting). An AR model
    selected by AIC on the x anomalies is then applied to both series
    (Box-Jenkins prewhitening), so that autocorrelation in x cannot create
    spurious cross-correlation.
    """
    x, y, month = np.asarray(x, float), np.asarray(y, float), np.asarray(month)
    xa = x - climatology(x, month)[month - 1]
    ya = y - climatology(y, month)[month - 1]
    ya = ya - pd.Series(ya).rolling(25, center=True, min_periods=12).mean().to_numpy()
    lags = ar_select_order(xa, maxlag=max_ar, ic="aic", trend="c").ar_lags or []
    if lags:
        phi = AutoReg(xa, lags=lags, trend="c").fit().params[1:]
        L = max(lags)

        def filt(z):
            out = z[L:].copy()
            for coef, lag in zip(phi, lags):
                out -= coef * z[L - lag:len(z) - lag]
            return out

        xa, ya = filt(xa), filt(ya)
    xa, ya = xa - xa.mean(), ya - ya.mean()
    n = len(xa)
    denom = np.sqrt(np.sum(xa ** 2) * np.sum(ya ** 2))
    return np.array([np.sum(xa[:n - k] * ya[k:]) / denom for k in range(max_lag + 1)])


def interannual_correlation(panel: pd.DataFrame, column: str, agg: str,
                            exclude=(2013, 2014, 2015)) -> np.ndarray:
    """Per-district correlation between linearly detrended season totals.

    A season runs July to June and is labelled by the June year. Seasons that
    contain adjusted months (2013-2014) are excluded.
    """
    p = panel.assign(season=np.where(panel["month"] >= 7, panel["year"] + 1, panel["year"]))
    p = p[p["season"].between(2006, 2023) & ~p["season"].isin(exclude)]
    s = p.groupby(["district_id", "season"]).agg(
        cases=("cases", "sum"), pop=("pop", "mean"), x=(column, agg)).reset_index()
    r = []
    for _, g in s.groupby("district_id"):
        t = g["season"].to_numpy(float)
        a = np.log(g["cases"] / g["pop"]).to_numpy()
        b = g["x"].to_numpy()
        a = a - np.polyval(np.polyfit(t, a, 1), t)
        b = b - np.polyval(np.polyfit(t, b, 1), t)
        r.append(np.corrcoef(a, b)[0, 1])
    return np.array(r)


# ------------------------------------------------------- residual structure


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def remainders(panel: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """STL remainders of log incidence, shape (n_districts, n_months)."""
    rows, meta = [], []
    for d, g in panel.groupby("district_id"):
        rows.append(stl_log(g["incidence"].to_numpy()).resid)
        meta.append((d, g["lon"].iloc[0], g["lat"].iloc[0]))
    return np.array(rows), pd.DataFrame(meta, columns=["district_id", "lon", "lat"])


def residual_structure(R: np.ndarray, meta: pd.DataFrame, nlags: int = 24) -> dict:
    A = np.array([acf(r, nlags=nlags, fft=True) for r in R])
    P = np.array([pacf(r, nlags=12) for r in R])
    C = np.corrcoef(R)
    iu = np.triu_indices(len(R), 1)
    lon, lat = meta["lon"].to_numpy(), meta["lat"].to_numpy()
    D = haversine_km(lon[:, None], lat[:, None], lon[None, :], lat[None, :])
    dist, corr = D[iu], C[iu]
    (a, ell), _ = optimize.curve_fit(lambda d, a, l: a * np.exp(-d / l), dist, corr,
                                     p0=(0.3, 200.0))
    Rc = R - R.mean(axis=1, keepdims=True)
    s = np.linalg.svd(Rc, compute_uv=False)
    return {"acf": A, "pacf": P, "dist": dist, "corr": corr,
            "exp_fit": (float(a), float(ell)),
            "pc1_share": float(s[0] ** 2 / np.sum(s ** 2))}


# ------------------------------------------------------------------- noise


def noise_summary(panel: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Log-scale residuals of counts around a smooth STL fit (adjusted years out).

    Returns per-district robust scale and the pooled residuals standardised by
    each district's MAD.
    """
    rows, z = [], []
    for d, g in panel.groupby("district_id"):
        y = g["cases"].to_numpy()
        fit = stl_log(y, seasonal=13, trend=25)
        e = (np.log(y) - (fit.trend + fit.seasonal))[~g["adjusted"].to_numpy()]
        mad = 1.4826 * np.median(np.abs(e - np.median(e)))
        zd = (e - np.median(e)) / mad
        rows.append({"district_id": d, "name": g["name"].iloc[0],
                     "mean_cases": y.mean(), "mad_log": mad, "sd_log": e.std(),
                     "share_beyond_4mad": float(np.mean(np.abs(zd) > 4)),
                     "share_low_beyond_4mad": float(np.mean(zd < -4))})
        z.append(zd)
    return pd.DataFrame(rows), np.concatenate(z)


def student_t_df(z: np.ndarray) -> float:
    nu, _, _ = stats.t.fit(z)
    return float(nu)
