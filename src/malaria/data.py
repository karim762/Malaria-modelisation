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


# Cities are separate census units; malaria cases are reported by district,
# so each city is added to the district that contains it.
CITY_OF = {"Lilongwe City": "Lilongwe", "Blantyre City": "Blantyre",
           "Mzuzu City": "Mzimba", "Zomba City": "Zomba"}
CENSUS_DATES = {"census_2008": "2008-06-08", "census_2018": "2018-09-03",
                "projection_2023": "2023-09-03"}


def load_census(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """NSO census counts (2008, 2018) and projection (2023), cities merged."""
    c = pd.read_csv(data_dir / "population_census.csv")
    c["district"] = c["name"].replace(CITY_OF).str.replace(" ", "")
    return c.groupby("district")[list(CENSUS_DATES)].sum()


def census_population(dates: pd.Series, names: pd.Series, data_dir: Path = DATA_DIR,
                      anchors: tuple = tuple(CENSUS_DATES)) -> np.ndarray:
    """Population at each date, log-linear between census anchors.

    Before the first anchor the growth rate between the first two is extrapolated
    backwards (the 1998 district figures do not add up to the 1998 national
    total, because Neno was split from Mwanza after that census); after the last
    anchor the growth rate between the last two is extrapolated forwards.
    `anchors` selects the anchors, e.g. ("census_2008", "census_2018") for what
    was known before the 2023 projection was published.
    """
    census = load_census(data_dir)[list(anchors)]
    t_anchor = np.array([pd.Timestamp(CENSUS_DATES[a]).toordinal() for a in anchors],
                        dtype=float)
    t = np.array([d.toordinal() for d in dates + pd.Timedelta(days=14)], dtype=float)
    out = np.empty(len(t))
    for name in names.unique():
        k = (names == name).to_numpy()
        logp = np.log(census.loc[name].to_numpy(dtype=float))
        slope0 = (logp[1] - logp[0]) / (t_anchor[1] - t_anchor[0])
        slope1 = (logp[-1] - logp[-2]) / (t_anchor[-1] - t_anchor[-2])
        tk = t[k]
        val = np.interp(tk, t_anchor, logp)
        early = tk < t_anchor[0]
        val[early] = logp[0] + slope0 * (tk[early] - t_anchor[0])
        late = tk > t_anchor[-1]
        val[late] = logp[-1] + slope1 * (tk[late] - t_anchor[-1])
        out[k] = np.exp(val)
    return out


def load_panel(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per district and month, sorted by district then date."""
    cases = load_cases(data_dir)
    cov = load_covariates(data_dir)
    panel = cases.merge(cov, on=["district_id", "year", "month"], how="left",
                        validate="one_to_one")
    panel["adjusted"] = panel["year"].isin(ADJUSTED_YEARS)
    # `population` is the providers' column; `pop` is the census-based
    # denominator used for rates (see data/README.md).
    panel["pop"] = census_population(panel["date"], panel["name"], data_dir)
    panel["incidence"] = 1000 * panel["cases"] / panel["pop"]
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
