"""Load the Malawi district-month panel: cases, population and climate covariates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CASES_FILE = "raw/malawi_malaria_incidence_mte2025_2023-2025.csv"

N_DISTRICTS = 27
START, END = "2005-01", "2023-12"
N_MONTHS = 228

# Years adjusted by the data providers for under-reporting (DHIS2 migration).
ADJUSTED_YEARS = (2013, 2014)


def load_cases(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = pd.read_csv(data_dir / CASES_FILE, index_col=0)
    df = pd.DataFrame({
        "district_id": raw["DISTRICT"].astype(int),
        "year": raw["CALYEAR"].astype(int),
        "month": raw["CALMONTH"].astype(int),
        "cases": raw["CASES"].astype(float),
        "population": raw["TOTALPOP"].astype(float),
        "lon": raw["LON"],
        "lat": raw["LAT"],
    })
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    return df


def load_covariates(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "covariates_malawi.csv")


def load_panel(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per district and month, sorted by district then date."""
    cases = load_cases(data_dir)
    cov = load_covariates(data_dir)
    panel = cases.merge(cov, on=["district_id", "year", "month"], how="left",
                        validate="one_to_one")
    panel["adjusted"] = panel["year"].isin(ADJUSTED_YEARS)
    panel["t"] = (panel["year"] - 2005) * 12 + panel["month"] - 1
    panel = panel.sort_values(["district_id", "date"]).reset_index(drop=True)
    validate(panel)
    return panel


def validate(panel: pd.DataFrame) -> None:
    keys = ["district_id", "date"]
    if panel.duplicated(keys).any():
        raise ValueError("duplicated district-month rows")
    if panel["district_id"].nunique() != N_DISTRICTS:
        raise ValueError("unexpected number of districts")
    expected = pd.period_range(START, END, freq="M")
    for d, g in panel.groupby("district_id"):
        if not g["date"].dt.to_period("M").reset_index(drop=True).equals(
                pd.Series(expected)):
            raise ValueError(f"district {d}: months missing or out of order")
    if panel.isna().any().any():
        cols = panel.columns[panel.isna().any()].tolist()
        raise ValueError(f"missing values in {cols}")
    if (panel["cases"] <= 0).any() or (panel["population"] <= 0).any():
        raise ValueError("non-positive cases or population")


def to_matrix(panel: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (district_ids, array of shape (n_districts, n_months))."""
    wide = panel.pivot(index="district_id", columns="t", values=column)
    return wide.index.to_numpy(), wide.to_numpy()
