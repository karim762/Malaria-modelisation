# Malaria transmission in Malawi: a Ross–Macdonald model fitted to district data

What do 19 years of monthly malaria cases in Malawi say about the basic reproduction number $R_0$, and how much bed-net use would it take to bring it below 1? This repository answers with a mechanistic model, a Ross–Macdonald model with mosquito incubation and rainfall-driven emergence, fitted to confirmed cases in 27 districts (2005–2023) with Bayesian methods, then checked against simple statistical forecasts and used for intervention scenarios.

Under this model and average climate, **every district is above the transmission threshold**: the climatological $R_0$ ranges from 1.35 (Nsanje) to 5.66 (Chitipa), median 2.14, and stays above 1 whether infections last 90, 177 or 300 days. For Ntcheu, the district fitted with full NUTS, $R_0$ is 2.42 (90% interval 1.86–3.56) and none of 800 posterior draws falls below 1. In net-use scenarios with moderate pyrethroid resistance, $R_0$ falls below 1 before universal use in 23 of 27 districts, at a median of 89% of people sleeping under a net, against 44–63% estimated by region for 2017. These are model scenarios under stated assumptions, not causal estimates or health recommendations.

![Climatological R0 by district and net use needed to bring it below 1](figures/readme_maps.png)

## Overview

| Part | Question | Main result |
|---|---|---|
| [Data](data/README.md) | what the case series can and cannot support | 2013–2014 adjusted by the providers and left out of the likelihood; the season became sharper in 26 of 27 districts between 2005–2011 and 2017–2023 |
| [1. Model](docs/model.md) | well-posedness, threshold, numerics | invariant region, periodic $R_0$ (Bacaër), seasonality grows as transmission falls; RK4 order 4.08 measured |
| [2. Inference for one district](docs/inference.md) | priors, identifiability, NUTS, calibration | $R_0$ = 2.42 [1.86, 3.56] in Ntcheu, robust to the prior on $R_{\text{ref}}$; duration of infection and reporting identified only jointly |
| [3. Hierarchical model](docs/hierarchical.md) | can 27 districts be pooled? | a 5-district pilot shows two competing explanations that NUTS rarely moves between; posterior modes are not credible (what did not work) |
| [4. 27 districts](docs/districts.md) | $R_0$ by district | 1.35–5.66: posterior modes (MAP) conditional on the biology calibrated on Ntcheu; rank correlation −0.65 with the reporting fraction |
| [5. Forecasting](docs/forecasting.md) | does the model forecast cases? | no better than SARIMA: CRPS 0.356 against 0.288, better than a seasonal naive forecast (0.421) |
| [6. Bed nets](docs/itn.md) | which use brings $R_0$ below 1? | 23 of 27 districts with moderate resistance, 6 with high resistance, 27 with susceptible vectors |

## Setup

**Data.** Monthly confirmed outpatient malaria cases for 27 of Malawi's 28 districts, January 2005 to December 2023 (Elling et al., 2026), with CHIRPS rainfall, NASA POWER temperature and census populations (`data/README.md`). A second public dataset, for Kenya, was considered and set aside: it failed basic consistency checks against known geography (coastal counties such as Mombasa, Kilifi and Kwale given elevations above 1,100 m, against the SRTM source it cites; the same mean temperature, 27.0 °C, and about 101 mm of rain per month in all 47 counties, with a single rainy season where Kenya has two; incidence correlated at −0.987 with elevation across counties; net coverage averaging 0.6 in every county and capped at exactly 0.9).

**Model.** Humans are infected ($x$) or not; mosquitoes go through four incubation stages before becoming infectious, so that a share of them dies first. Rainfall fills a breeding-site index $H$ with memory $\tau$, which drives emergence; a yearly random walk $u(t)$ absorbs slow changes in level:

$$
\dot x = Y(1-x) - r x, \qquad \dot M = \Lambda(t) - g M, \qquad \dot H = \frac{z(t) - H}{\tau}, \qquad \Lambda(t) = \lambda\, e^{\beta H(t) + u(t)} ,
$$

with mosquito quantities scaled by the biting rate, so that only identifiable products enter (`docs/inference.md`, Section 3). Cases reported in month $t$ are $\rho N_t \tilde I_t$ times a log-scale error, where $\tilde I_t$ counts infections shifted by a reporting delay $d$ and the errors follow an AR(1) with Student-$t$ innovations. The equations are integrated with a fourth-order exponential integrator (ETDRK4, 32 steps per month), which stays stable over the whole prior where classical RK4 does not, and differentiated with JAX for NUTS (NumPyro).

$R_0$ is the threshold of the periodic system obtained by repeating the average climatological year (Bacaër, 2007), on the one-generation scale: below 1, infection dies out.

## Results

**One district, full posterior.** For Ntcheu, 4 NUTS chains of 1,000 draws, no divergent transition, $\hat R \le 1.003$, bulk ESS $\ge$ 1,523. The data determine $R_{\text{ref}}$ (prior contraction 0.94), the rainfall effect $\beta$ (0.97) and the reporting fraction (0.82); the duration of infection and the reporting fraction trade along a ridge, and only their product is identified. In the runs made, $R_0$ was only moderately sensitive to the position on this ridge: with the duration of infection fixed at 90, 177 or 300 days, the district fit gives 1.92, 2.31 and 2.75 for Ntcheu, all above 1, and chains started in the short-infection region returned to the main mode. It moves by 7% when the prior on $R_{\text{ref}}$ is centred ten times lower. The 95% predictive intervals cover 97.5% of the fitted months.

![Posterior predictive check, Ntcheu](figures/fit_ntcheu_main_ppc.png)

**27 districts.** Parameters that one district does not identify (mosquito death rate, duration of infection, incubation, reporting delay, noise parameters) are fixed at the Ntcheu posterior medians, and each district is fitted alone. The results are posterior modes (MAP estimates) conditional on this calibration, without posterior uncertainty; two distant starts reach the same mode in every district. The highest values (Chitipa 5.7, Lilongwe 4.1) go with the lowest reporting fractions (0.13 and 0.11), so part of the differences between districts may be reporting rather than transmission.

![R0 by district](figures/r0_districts.png)

**Forecasts.** With rolling origins from 2020 to 2023 and no information after the origin, SARIMA forecasts better than the mechanistic model at every horizon and every origin. The model is better than a seasonal naive forecast overall, and its predictive intervals are too narrow (56% coverage for 80% intervals). Giving the model the observed rainfall of the year does not help (CRPS 0.362 against 0.356); this is a statement about the model, not evidence that rainfall anomalies have no effect.

![Forecast evaluation](figures/forecast_evaluation.png)

**Bed nets.** Net use enters through three separate quantities: coverage and use measured by the 2017 Malaria Indicator Survey (by region only), the share of bites taken in bed (79%, Sherrard-Smith et al., 2019), and the outcome of a mosquito's encounter with a net (killed, repelled, or fed), which is set by three scenarios rather than estimated. Under the reference scenario (moderate resistance), long-run infections relative to the fitted state have median 0.78 at 70% use and 0.36 at 80%. The number of districts that can pass below 1 ranges from 6 to 27 across the assumptions, mostly with net efficacy and the share of bites in bed. Within the model, nets that kill half of the mosquitoes they meet are incompatible with the fitted mosquito death rate at the 2017 use; this is a conflict between assumptions, not evidence of resistance.

![R0 against net use](figures/itn_r0_use.png)

## What did not work

- **A hierarchical model over the 27 districts.** On a 5-district pilot (three runs of two chains, about 10 hours per run), the posterior has two regions, one where districts differ by mosquito death rate and rainfall sensitivity, the other by breeding-site memory, and chains rarely move between them (one lasting transition in six chains of 1,500 iterations); pooling also pulls the duration of infection to 35–57 days, well below its prior. A full run on 27 districts was out of reach on a laptop (0.56 s per gradient).
- **Posterior modes instead of sampling.** Maximising the hierarchical posterior gave district spreads that inflate (non-centred form, year-to-year scale 2.65 against a prior scale of 0.3) or collapse (centred form), and with fixed scales a corner where mosquitoes live 7 hours and infections last 2.4 days. The modes follow the identifiability ridges to where the prior puts little mass.
- **A monthly random effect inside the dynamics.** NUTS hit its tree-depth limit at every iteration, about 3 hours per chain; the monthly term was moved to the observation scale.
- **Temperature-dependent incubation.** With the degree-day model the incubation period reaches 57 days in July, and the posterior asked for mosquitoes living 27 to 37 days, a death rate below the 95% range of a prior built from field estimates; the fitted model keeps the incubation at the mean temperature.
- **Classical RK4.** Accurate for typical parameters, unstable or inaccurate over parts of the prior where infection is fast; replaced by ETDRK4.
- **A seasonal-forcing mechanism that forecasts.** The mechanistic model loses to SARIMA on forecasts, and observed rainfall does not improve it.
- **An error, corrected.** A first version of the sensitivity of $R_0$ to the duration of infection used an emergence rate from another fit; the modes were right, $R_0$ was recomputed and a regression test added (`docs/districts.md`).

## Limits

- No immunity, no superinfection, no treatment: incidence saturates only through the share of infected humans. A single transmission class per district.
- Rainfall is the only seasonal driver; the incubation period uses each district's mean temperature.
- The biology common to all districts comes from one district; district results are modes without posterior uncertainty.
- The duration of infection and the reporting fraction are identified only jointly, through the prior. Simulation-based calibration was run with 9 replicates, enough to detect gross miscalibration only; it hints that the posterior may lie too high along that ridge.
- 2013–2014 were adjusted by the data providers and are not fitted; a change of data source in 2018 may affect the later years.
- Net use is a regional approximation from one survey, and net efficacy is assumed; the scenarios are not causal estimates.

## Perspectives

- Full NUTS on the hierarchical model over the 27 districts (the scripts, resumable chains and diagnostics are in place), which would also carry parameter uncertainty into the forecasts and scenarios.
- More climate and health covariates: seasonal temperature, vegetation, treatment access, the history of vector control.
- A hybrid model: the mechanistic model for transmission, with a SARIMA-type component for the structure it leaves in the residuals.
- Spatial dependence between neighbouring districts.

## Repository layout

```
src/malaria/           model, inference and analysis code
├── model.py           Ross–Macdonald model with Erlang incubation, prescribed density
├── forced.py          model driven by covariates (breeding sites, emergence), R0
├── periodic.py        threshold of periodic systems (Floquet / Bacaër)
├── integrate.py       Euler, Heun, RK4 and ETDRK4 integrators
├── fit.py             likelihood, priors and the single-district model (NumPyro)
├── hier.py            hierarchical model over districts
├── mh.py              adaptive Metropolis, written by hand
├── forecast.py        chronological forecasting, SARIMA, seasonal naive, CRPS
├── itn.py             effect of bed nets on the model parameters
└── data.py, inputs.py, priors.py, explore.py, plotting.py
scripts/               numbered analyses, each writing to results/ and figures/
docs/                  one document per part, with methods, checks and references
data/                  case counts, covariates, census populations (see data/README.md)
results/               numbers reported in the documents (JSON)
figures/               figures used in the documents and this README
tests/                 unit tests
```

## Reproducing

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest                                         # 54 tests, about one minute
python scripts/fetch_covariates.py             # optional: GADM boundaries for the maps
```

The data are in `data/`. Each script writes its numbers to `results/` and its figures to `figures/`, and its docstring gives its options. Durations are approximate and depend on the machine; they are indications from the runs made for this project, not benchmarks. In order:

| scripts | part | cost |
|---|---|---|
| `01_explore.py`, `02_model.py` | data, model | not measured |
| `03`–`04` | prior predictive check, identifiability | not measured |
| `05_fit_chain.py --chain 0..3`, then `06_diagnose.py` | NUTS fit for Ntcheu | about 20–25 min per chain (2 cores) |
| `07`–`10` | adaptive Metropolis, calibration (9 replicates), profiles, targeted chains | about 30 min per calibration replicate (2 cores) |
| `11`–`19` | hierarchical model: prior check, benchmarks, pilot, posterior modes | several hours (pilot: about 10 h per run of two chains, MacBook Air M2) |
| `20_district_fits.py run`, then `summarise` | 27 districts | about 30 min (2 cores) |
| `21_forecast.py run <origin>`, then `summarise` | forecasting | not measured (one NUTS calibration per origin) |
| `22_itn_scenarios.py grid`, then `summarise` | bed nets (needs the district fits) | about 10 min (2 cores) |

The district fits start from the Ntcheu medians saved in `results/ntcheu_common_medians.json`, so parts 4 to 6 can be run without refitting Ntcheu. Intermediate chains and fits go to `results/cache/` (not tracked).

## Context

The idea comes from an undergraduate course project at Sorbonne University (April 2025) on the Ross–Macdonald model, carried out with Alain Mouawad, Han Chen and Victor Zhou. This repository extends it independently and is written from scratch: the data, the Bayesian inference, the forecasting and the scenarios are new.

## References

The main ones; each document lists its own.

- N. Bacaër (2007). Approximation of the basic reproduction number $R_0$ for vector-borne diseases with a periodic vector population. *Bulletin of Mathematical Biology* 69, 1067–1091.
- S. M. Cox, P. C. Matthews (2002). Exponential time differencing for stiff systems. *Journal of Computational Physics* 176(2).
- M. T. Elling et al. (2026). Tropical oceans drive variability in soil moisture and malaria in Malawi. *Communications Medicine*. Data: [10.5281/zenodo.17161438](https://doi.org/10.5281/zenodo.17161438).
- T. Gneiting, A. E. Raftery (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477).
- M. D. Hoffman, A. Gelman (2014). The No-U-Turn Sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research* 15, 1593–1623.
- G. Macdonald (1957). *The Epidemiology and Control of Malaria*. Oxford University Press.
- National Malaria Control Programme and ICF (2018). *Malawi Malaria Indicator Survey 2017*.
- E. Sherrard-Smith et al. (2019). Mosquito feeding behavior and how it influences residual malaria transmission across Africa. *PNAS* 116(30).
- D. L. Smith, F. E. McKenzie (2004). Statics and dynamics of malaria infection in *Anopheles* mosquitoes. *Malaria Journal* 3, 13.
- S. Talts, M. Betancourt, D. Simpson, A. Vehtari, A. Gelman (2018). Validating Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.

## License

The code is under the MIT licence. The data keep the terms of their providers (`data/README.md`): the case counts are CC BY 4.0 (Elling et al., 2026); the covariates follow the terms of CHIRPS and NASA POWER; the maps are drawn from GADM 4.1 boundaries, which are free for academic and non-commercial use and are not redistributed here.
