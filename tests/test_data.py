import numpy as np
import pandas as pd

from malaria.data import DATA_DIR, N_DISTRICTS, N_MONTHS, load_panel, to_matrix


def test_panel_shape_and_keys():
    panel = load_panel()
    assert len(panel) == N_DISTRICTS * N_MONTHS
    assert panel["t"].min() == 0 and panel["t"].max() == N_MONTHS - 1


def test_case_rate_matches_source():
    raw = pd.read_csv(DATA_DIR / "raw/malawi_malaria_incidence_mte2025_2023-2025.csv")
    rate = 1000 * raw["CASES"] / raw["TOTALPOP"]
    assert np.allclose(rate, raw["CASERATE1000"])


def test_district_names():
    panel = load_panel()
    names = panel.groupby("district_id")["name"].first()
    assert names.is_unique
    assert names[5] == "Chitipa" and names[8] == "Karonga" and names[11] == "Lilongwe"


def test_adjusted_years_are_the_non_integer_block():
    panel = load_panel()
    non_integer = panel["cases"] % 1 != 0
    assert non_integer[panel["adjusted"]].all()
    assert non_integer[~panel["adjusted"]].sum() == 42


def test_rainfall_sources_agree():
    panel = load_panel()
    days = panel["date"].dt.days_in_month
    r = np.corrcoef(panel["rain_chirps_mm"], panel["prec_power_mm_day"] * days)[0, 1]
    assert r > 0.8


def test_to_matrix():
    panel = load_panel()
    ids, cases = to_matrix(panel, "cases")
    assert cases.shape == (N_DISTRICTS, N_MONTHS)
    assert list(ids) == sorted(ids)


def test_census_population_hits_the_census_counts():
    from malaria.data import census_population, load_census
    census = load_census()
    dates = pd.Series(pd.to_datetime(["2008-05-25", "2018-08-20", "2023-08-20"]))
    for name in ["Lilongwe", "Mzimba", "Neno"]:
        pop = census_population(dates, pd.Series([name] * 3))
        assert np.allclose(pop, census.loc[name].to_numpy(), rtol=1e-3)


def test_census_totals_match_national_counts():
    raw = pd.read_csv(DATA_DIR / "population_census.csv")
    assert raw["census_2008"].sum() == 13_029_498
    assert raw["census_2018"].sum() == 17_563_749
