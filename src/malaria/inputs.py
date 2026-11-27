"""Model inputs for one district: calendar, covariates and climatology."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd


class Inputs(NamedTuple):
    days: np.ndarray        # days in each month
    z: np.ndarray           # standardised log rainfall, lagged
    temp: np.ndarray        # monthly mean temperature (deg C)
    pop: np.ndarray         # census-based population
    cases: np.ndarray       # reported cases
    adjusted: np.ndarray    # months adjusted by the data providers
    clim_days: np.ndarray   # climatological year used for the spin-up
    clim_z: np.ndarray
    clim_temp: np.ndarray
    dates: np.ndarray


def district_inputs(panel: pd.DataFrame, name: str, lag: int = 1,
                    train_end: str | None = None) -> Inputs:
    """Inputs for one district.

    Rainfall enters as z = standardised log(1 + rain), shifted by `lag` months.
    The standardisation and the climatology use only months up to `train_end`
    (default: all months), so that forecasts can be evaluated without leakage.
    """
    g = panel[panel["name"] == name].sort_values("date").reset_index(drop=True)
    train = g if train_end is None else g[g["date"] <= pd.Timestamp(train_end)]
    lr = np.log1p(g["rain_chirps_mm"].to_numpy())
    lr_train = np.log1p(train["rain_chirps_mm"].to_numpy())
    zr = (lr - lr_train.mean()) / lr_train.std()
    month = g["month"].to_numpy()
    clim_zr = pd.Series(zr[: len(train)]).groupby(month[: len(train)]).mean().to_numpy()
    # lagged covariate; the first `lag` months take the climatological value
    z = np.concatenate([clim_zr[(month[:lag] - 1 - lag) % 12], zr[: len(zr) - lag]]) \
        if lag > 0 else zr
    clim_z = np.roll(clim_zr, lag)
    clim_temp = train.groupby("month")["t2m_c"].mean().to_numpy()
    clim_days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    return Inputs(days=g["date"].dt.days_in_month.to_numpy(float), z=z,
                  temp=g["t2m_c"].to_numpy(), pop=g["pop"].to_numpy(),
                  cases=g["cases"].to_numpy(), adjusted=g["adjusted"].to_numpy(),
                  clim_days=clim_days, clim_z=clim_z, clim_temp=clim_temp,
                  dates=g["date"].to_numpy())


def delayed(inc: np.ndarray, delay_days, days: np.ndarray) -> np.ndarray:
    """Cases appear `delay` days after infection: a fraction delay/days of each
    month's infections is reported in the next month (requires delay < 28)."""
    q = np.clip(delay_days / days, 0.0, 1.0)
    prev = np.concatenate([inc[..., :1], inc[..., :-1]], axis=-1)
    return (1 - q) * inc + q * prev
