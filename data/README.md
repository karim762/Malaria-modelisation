# Data

All series are monthly, for 27 of Malawi's 28 districts, January 2005 to December 2023
(228 months, 6,156 district-months).

## `raw/malawi_malaria_incidence_mte2025_2023-2025.csv`

Malaria case counts from Elling et al. (2026), downloaded unchanged from Zenodo
([10.5281/zenodo.17161438](https://doi.org/10.5281/zenodo.17161438), CC BY 4.0,
MD5 `5751450fb5d1fe49bf3f2934763eddac`). Despite the file name, it covers 2005-2023.

| column | meaning |
|---|---|
| `DISTRICT` | anonymous district ID (1-28, no 10); names in `district_map.csv` |
| `DATETIME`, `CALYEAR`, `CALMONTH` | month (day set to 15) |
| `CASES` | confirmed (RDT or microscopy) outpatient malaria cases, all ages |
| `TOTALPOP` | district population used by the authors |
| `CASERATE1000` | `1000 * CASES / TOTALPOP` |
| `LON`, `LAT` | district reference point |

How the series was built, according to the paper (Section 2.1):

- three sources are combined: DHIS2 (2018-2023), the National Malaria Control
  Programme (2015-2023) and the dataset of Chirombo et al. (2020) (2004-2017);
  overlapping values are averaged;
- 2013-2014 were adjusted by the authors for under-reporting during the move to the
  web-based DHIS2, using spatial relationships with incidence in neighbouring
  Mozambique;
- Likoma (district 10) is excluded for its small population.

What we observed in the file:

- 690 values are not integers: all of 2013-2014 (648) and 42 in 2005-2012, which is
  consistent with the averaging and the adjustment above. They are kept as they are.
- Even after adjustment, national cases from May to December 2013 are about 40% below
  the average of the same months in 2012 and 2014, while 2013 rainfall is normal.
  2013-2014 are therefore treated as less reliable (see the main README).
- `TOTALPOP` jumps at the 2008 and 2018 censuses (e.g. Blantyre, -9% in 2018), and is
  inconsistent with the case counts in three districts, compared with the census
  (`population_census.csv`): from 2018 Lilongwe counts only Lilongwe City (ratio 0.37)
  while its cases still cover the whole district; before mid-2008 Mwanza is about twice
  its census population (it appears to include Neno, split from it); and Mzimba is
  13-26% low from 2005 to 2015. Rates are therefore computed with a census-based
  denominator instead (below).
- Districts 6 (Dedza) and 7 (Dowa) have the same population in 2005 (602,696).

## `population_census.csv`

Census counts of the National Statistical Office of Malawi for 2008 and 2018, the NSO
projection for 2023, and the 1998 census, by district and city, as tabulated by
[citypopulation.de](https://www.citypopulation.de/en/malawi/admin) (de jure figures).
The 2008, 2018 and 2023 columns add up to the national totals (13,029,498;
17,563,749; 19,809,511).

`malaria.data.census_population` adds each city to its district (Lilongwe City,
Blantyre City, Mzuzu City to Mzimba, Zomba City) and interpolates log-linearly
between the census dates (8 June 2008, 3 September 2018) and the 2023 projection;
before 2008 the 2008-2018 growth rate is extended backwards. The 1998 column is not
used: its district figures add up to 10,020,833, not to the national 9,933,868,
because Neno was created from Mwanza after that census. Outside the three districts
above, the providers' population is within 10% of this denominator in 96% of
district-months.

## `district_map.csv`

Names for the anonymous IDs, found by placing each `LON`/`LAT` point in the GADM 4.1
level-1 boundaries with a one-to-one assignment (`scripts/fetch_covariates.py`).
26 points fall inside their polygon. The point for ID 5 lies 0.9 km outside Chitipa,
inside Karonga, which is already ID 8; its 2005 population (157,872) matches Chitipa.
The only polygon left without an ID is Likoma.

## `covariates_malawi.csv`

Produced by `scripts/fetch_covariates.py`.

| column | unit | source |
|---|---|---|
| `rain_chirps_mm` | mm per month | CHIRPS v3.0 monthly (Africa, 0.05°), mean over the district polygon |
| `t2m_c`, `t2m_max_c`, `t2m_min_c` | °C | NASA POWER monthly, at the district point |
| `rh2m_pct` | % | NASA POWER, relative humidity at 2 m |
| `prec_power_mm_day` | mm per day | NASA POWER (MERRA-2), used only as a check on CHIRPS |
| `soilwet_top`, `soilwet_root` | fraction (0-1) | NASA POWER (MERRA-2), surface and root-zone soil wetness |

Checks: no missing values; correlation between CHIRPS and POWER precipitation 0.85.

Limits:

- NASA POWER values are grid-cell values (about 0.5° × 0.625°) at one point per
  district, not district averages. Several districts share a cell: there are 20 distinct
  soil wetness series for 27 districts. Lakeshore districts (Salima, Nkhotakota) mix
  land and lake.
- Elling et al. used GRACE-DA-DM soil moisture percentiles; `soilwet_*` is a different
  product (MERRA-2) and is used here as a proxy.

The GADM boundaries are not redistributed (GADM licence); the script downloads them.

## Sources

- Elling, M. T. et al. (2026). Tropical oceans drive variability in soil moisture and
  malaria in Malawi. *Communications Medicine*.
  https://doi.org/10.1038/s43856-026-01681-9
- CHIRPS v3.0, Climate Hazards Center, UC Santa Barbara. https://www.chc.ucsb.edu/data/chirps3
- NASA POWER. These data were obtained from the NASA Langley Research Center (LaRC)
  POWER Project funded through the NASA Earth Science/Applied Science Program.
  https://power.larc.nasa.gov
- GADM 4.1. https://gadm.org

## Licences

The MIT licence in `LICENSE` covers the code of this repository only. The data files
keep the terms of their providers:

- `raw/malawi_malaria_incidence_mte2025_2023-2025.csv`: CC BY 4.0, Elling et al. (2026);
- `covariates_malawi.csv`: values derived from CHIRPS and NASA POWER, under the terms
  of use of those providers (acknowledgement above);
- `district_map.csv`: district names from GADM 4.1, whose boundaries are free for
  academic and non-commercial use and are not redistributed here.
