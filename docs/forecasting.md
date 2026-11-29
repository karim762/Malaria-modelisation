# Chronological evaluation of forecasts

Do the district fits of `docs/districts.md` forecast the next months better than
standard time-series baselines? Code: `src/malaria/forecast.py`,
`scripts/21_forecast.py`; results: `results/forecast_evaluation.json`,
`figures/forecast_evaluation.png`.

## 1. Design

**Origins.** January 2020, 2021, 2022 and 2023; at each origin, forecasts of the 12
following months for the 27 districts (1,296 forecasts per method). Earlier origins
are not used: the 2018 census, which the population denominator needs, was not
published before 2019.

**Everything is refitted at each origin, from the months before it only.**

1. The panel is cut at the origin before any computation (`forecast.cut_panel`), so
   no function receives a later month.
2. Population: log-linear between the 2008 and 2018 censuses and extrapolated after
   2018 with their growth rate; the 2023 projection used elsewhere is left out
   because it was published later. Before September 2018 the two denominators are
   identical; in 2023 they differ by up to 5.7%.
3. Rainfall: standardisation and monthly climatology from the training months.
4. Common biology: NUTS on Ntcheu's training months (2 chains, 500 warm-up and 500
   kept iterations, dense mass matrix, starts drawn from the prior); the posterior
   medians of the common parameters replace the full-data calibration of
   `docs/districts.md`.
5. Each district is fitted at its posterior mode with that calibration.
6. Yearly latent level: the knots of the random walk are centred over the training
   years only, as in the fit; future knots continue the walk from the last training
   knot and are not centred again; the forecast months interpolate from the last
   training month to these knots.
7. Future rainfall is not known at the origin: the forecast uses the training
   climatology. A second version with the observed rainfall ("oracle", standardised
   with the training mean and standard deviation) measures what perfect weather
   information would add; it is not a forecast.
8. Temperature: the incubation period at the training mean temperature.

**Predictive distribution of the model.** 500 draws: future yearly innovations from
$\mathcal N(0, 1)$, AR(1) Student-$t$ residuals continued from the residual of the last
training month, with the fitted $\phi$, $\sigma$ and $\nu$. The parameters are fixed at
the mode: their uncertainty, and that of the calibration, is not propagated, so the
predictive distribution is expected to be too narrow.

**Baselines**, fitted on the same training months, on $\log(1+Y)$, with the
provider-adjusted months of 2013-2014 treated as missing:

- seasonal naive: the same month of the last training year, plus a year-on-year
  change resampled from the training months;
- SARIMA: order chosen by AIC among $(1,0,0)(0,1,1)_{12}$, $(1,0,1)(0,1,1)_{12}$,
  $(2,0,0)(0,1,1)_{12}$ and $(1,0,0)(1,1,0)_{12}$, Gaussian predictive distribution.

**Scores**, on $\log(1+Y)$ (`docs/inference.md`, Section 2): CRPS (exact for the
ensembles, closed form for the Gaussian), absolute error of the predictive median,
and the share of observations inside the central 80% interval.

## 2. Calibration at each origin

| origin | largest $\hat R$ | smallest bulk ESS | divergences | median $1/r$ (days) | median mosquito lifetime $1/g$ (days) | minutes |
|---|---|---|---|---|---|---|
| January 2020 | 1.006 | 501 | 1 | 156 | 11.2 | 23 |
| January 2021 | 1.007 | 651 | 0 | 178 | 11.7 | 25 |
| January 2022 | 1.003 | 550 | 0 | 179 | 11.7 | 27 |
| January 2023 | 1.004 | 585 | 0 | 180 | 11.0 | 32 |

Over the common parameters and $\log R_{\text{ref}}$ the short chains agree ($\hat R \le 1.007$,
bulk ESS at least 501, one divergent transition in 4,000). The calibration moves little
between origins and stays close to the full-data one (177 days, 11.2 days).

## 3. Results

Mean over 27 districts, 4 origins and 12 horizons (1,296 forecasts per method):

| method | CRPS of $\log(1+Y)$ | absolute error of the median | share inside the 80% interval |
|---|---|---|---|
| SARIMA | **0.288** | **0.395** | **0.70** |
| model | 0.356 | 0.484 | 0.56 |
| model, observed rainfall (oracle) | 0.362 | 0.492 | 0.54 |
| seasonal naive | 0.421 | 0.559 | 0.55 |

By origin (mean CRPS): SARIMA 0.225, 0.201, 0.445, 0.280; model 0.308, 0.278, 0.457, 0.379;
seasonal naive 0.393, 0.255, 0.568, 0.470 for 2020 to 2023. By horizon the model's CRPS
stays between 0.27 and 0.39, SARIMA's between 0.20 and 0.34 (`figures/forecast_evaluation.png`).
Comparing district by district and origin by origin, the model has the lower mean CRPS
in 22% of the 108 cases against SARIMA and in 60% against the seasonal naive forecast.

- **SARIMA forecasts better than the mechanistic model**, at every horizon and every
  origin; the model is better than the seasonal naive forecast overall and at most
  horizons, but not at 8 and 12 months (equal at 10), nor in 2021.
- **The model's predictive distribution is too narrow**: 56% of observations fall in
  its 80% intervals. Part of this was expected: parameters and calibration are fixed,
  and only the future yearly levels and the residuals are random. Part may also come
  from the specification itself (a single transmission class without immunity,
  rainfall as the only seasonal driver, AR(1) residuals), which no change of interval
  width would correct. SARIMA's Gaussian intervals cover 70%, also short of 80%.
- **Observed rainfall does not improve the forecasts** (CRPS 0.362 against 0.356): the
  model's month-to-month variations are driven by the seasonal cycle more than by the
  rainfall anomaly of the year. Within this model, knowing the year's rainfall in
  advance would not help forecast cases. This is a statement about the model, not
  about malaria: it does not show that rainfall anomalies have no effect on
  transmission in reality, only that this model, with rainfall entering through
  one breeding-site index, does not turn them into better forecasts.

## 4. What this evaluation does and does not show

- The question here is forecasting accuracy; the mechanistic model is built to
  estimate transmission and to compare interventions, which SARIMA cannot do.
  Losing to SARIMA on forecasts does not invalidate the $R_0$ estimates, but it
  shows that the model leaves predictable structure in the data unused. SARIMA's
  advantage in CRPS is largest at horizon 1 (0.10) and at 8 and 10 months (0.11 and
  0.09); which structure that is was not investigated.
- Four origins and 27 districts give 108 forecast trajectories, correlated across
  districts within a year (2022 was hard for every method). The differences between
  methods are consistent across origins, but no test of significance is made.
- The model's intervals ignore parameter and calibration uncertainty; a full
  posterior (`docs/hierarchical.md`) would widen them.
- No information after the origin is used, including the population denominator;
  the leak-prone steps are listed in Section 1.


## 5. Perspectives for a second version

- Full NUTS inference of the hierarchical model on the 27 districts
  (`docs/hierarchical.md`), which would also carry parameter uncertainty into the
  forecasts.
- Further climate and health covariates (seasonal temperature, vegetation, treatment
  access, vector control history).
- A hybrid model: the mechanistic model for transmission, with a SARIMA-type
  component for the temporal structure it leaves in the residuals.
- Spatial dependence between neighbouring districts.

## References

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction,
  and estimation. *Journal of the American Statistical Association* 102:359-378.
- Hyndman, R. J. and Athanasopoulos, G. (2021). *Forecasting: Principles and
  Practice*, 3rd edition. OTexts.
