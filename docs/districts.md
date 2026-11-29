# District estimates: common biology calibrated on Ntcheu

First-version results for the 27 districts (`scripts/20_district_fits.py`,
`results/district_fits.json`). They replace the posterior mode of the hierarchical
model, which was not credible (`docs/hierarchical.md`, Section 7). **Every number in
this document is conditional on the calibration below and comes without a posterior
uncertainty.**

## 1. Calibration and fits

The parameters that one district's data do not identify, or that describe the
parasite, the human host and the vectors, are fixed at the medians of the full NUTS
posterior for Ntcheu (`docs/inference.md`, Section 10; `results/ntcheu_common_medians.json`):

| parameter | value |
|---|---|
| $\alpha = ac$ (per day) | 0.089 |
| mosquito death rate $g$ (per day) | 0.089 (lifetime 11 days) |
| duration of infection $1/r$ | 177 days |
| degree-days $D$ | 113 |
| reporting delay $d$ | 14.9 days |
| AR(1) coefficient $\phi$, Student degrees of freedom $\nu$ | 0.665, 11.1 |
| scale of the yearly random walk $\sigma_{\text{year}}$ | 0.280 |

Assuming these are the same in every district is a modelling choice, not a
biological finding. For each district the single-district model of
`docs/inference.md` (Sections 1, 2 and 10) then keeps free what its own data
identify: $R_{\text{ref}}$, the rainfall effect $\beta$, the breeding-site memory
$\tau$, the reporting fraction $\rho$, the residual scale $\sigma$ and the 19 yearly
innovations, with the priors of `docs/inference.md`, Section 4. The posterior mode is
found with L-BFGS at 32 ETDRK4 steps per month.

**Convergence.** Each district was fitted from the prior median and from a distant
start (log $R_{\text{ref}}$ +1, logit $\rho$ -1, log $\tau$ +0.5, random yearly
innovations): the two modes agree to $7 \times 10^{-11}$ in log density and $10^{-6}$
in $R_0$ for every district. The largest gradient component at any of the 108 modes is
$7 \times 10^{-5}$; the fits took at most 166 iterations, 18 s on average. As a check
on the calibration, Ntcheu's mode gives $R_{\text{ref}} = 4.85$ and a climatological
$R_0$ of 2.31, against posterior medians of 5.2 and 2.42 from NUTS.

**Fit to the data** (`figures/district_fits.png`). The root mean square error of log
monthly cases at the mode is 0.25 to 0.61 across districts. The seasonal cycle and the
slow changes in level are reproduced; isolated drops of one to three months (Chikwawa
around month 100, Mulanje early in the series, Nkhata Bay around month 90) are not,
and are left to the Student-$t$ residuals.

## 2. Parameters and climatological $R_0$

$R_0$ is the climatological one of `docs/inference.md`, Section 7 (one-generation
scale), computed at each district's mode. The last two columns repeat the whole fit
with $1/r$ fixed at 90 and at 300 days instead of 177, the other common parameters
unchanged.

| district | $R_{\text{ref}}$ | $\beta$ | $\tau$ (days) | $\rho$ | $\sigma$ | $R_0$, $1/r$ = 177 d | 90 d | 300 d |
|---|---|---|---|---|---|---|---|---|
| Chitipa | 25.10 | 0.86 | 9.7 | 0.13 | 0.26 | 5.66 | 3.63 | 8.14 |
| Lilongwe | 14.44 | 0.66 | 21.6 | 0.11 | 0.21 | 4.05 | 2.30 | 6.54 |
| Mulanje | 12.20 | 0.62 | 19.3 | 0.20 | 0.25 | 3.68 | 2.33 | 5.52 |
| Ntchisi | 11.25 | 0.58 | 9.0 | 0.25 | 0.29 | 3.55 | 2.25 | 4.96 |
| NkhataBay | 8.27 | 0.12 | 8.7 | 0.45 | 0.15 | 2.88 | 0.93 | 4.57 |
| Dedza | 7.10 | 0.63 | 8.5 | 0.18 | 0.22 | 2.85 | 1.83 | 4.37 |
| Mwanza | 7.18 | 0.49 | 32.2 | 0.39 | 0.29 | 2.75 | 1.97 | 4.17 |
| Rumphi | 6.60 | 0.57 | 4.0 | 0.29 | 0.23 | 2.72 | 3.01 | 4.04 |
| Zomba | 5.49 | 0.46 | 19.6 | 0.22 | 0.20 | 2.42 | 2.14 | 3.63 |
| Mzimba | 5.14 | 0.62 | 18.8 | 0.18 | 0.20 | 2.40 | 1.44 | 3.74 |
| Dowa | 5.21 | 0.48 | 10.4 | 0.23 | 0.26 | 2.37 | 1.47 | 3.67 |
| Mchinji | 5.06 | 0.54 | 21.3 | 0.26 | 0.25 | 2.35 | 1.42 | 3.78 |
| Ntcheu | 4.85 | 0.59 | 27.3 | 0.27 | 0.21 | 2.31 | 1.37 | 3.59 |
| Blantyre | 4.35 | 0.43 | 29.8 | 0.22 | 0.18 | 2.14 | 1.38 | 3.06 |
| Phalombe | 3.72 | 0.41 | 16.7 | 0.23 | 0.22 | 1.98 | 1.29 | 2.86 |
| Chikwawa | 3.46 | 0.73 | 60.2 | 0.30 | 0.25 | 1.93 | 1.07 | 2.93 |
| Neno | 3.30 | 0.36 | 14.6 | 0.59 | 0.23 | 1.85 | 2.38 | 3.06 |
| Kasungu | 2.59 | 0.52 | 17.1 | 0.28 | 0.28 | 1.68 | 1.12 | 2.41 |
| Thyolo | 2.63 | 0.39 | 5.6 | 0.22 | 0.24 | 1.66 | 1.14 | 2.26 |
| Balaka | 2.47 | 0.45 | 16.6 | 0.36 | 0.27 | 1.62 | 1.10 | 2.38 |
| Nkhotakota | 2.56 | -0.04 | 12.3 | 0.60 | 0.22 | 1.60 | 0.96 | 2.67 |
| Chiradzulu | 2.16 | 0.67 | 19.7 | 0.27 | 0.34 | 1.57 | 1.01 | 2.45 |
| Machinga | 2.38 | 0.28 | 11.3 | 0.37 | 0.22 | 1.56 | 1.14 | 2.16 |
| Salima | 2.35 | 0.28 | 10.6 | 0.52 | 0.28 | 1.55 | 1.02 | 2.43 |
| Karonga | 2.26 | 0.15 | 10.7 | 0.44 | 0.25 | 1.51 | 0.96 | 2.26 |
| Mangochi | 1.93 | 0.23 | 14.6 | 0.42 | 0.19 | 1.40 | 0.99 | 1.98 |
| Nsanje | 1.79 | 0.24 | 24.6 | 0.60 | 0.23 | 1.35 | 0.86 | 2.04 |

(`figures/r0_districts.png`; map in `figures/r0_map.png`, district boundaries from
GADM 4.1, not redistributed.)

- **Threshold.** With $1/r$ = 177 or 300 days, every district has $R_0 \gt 1$
  (median 2.14, range 1.35-5.66 at 177 days). With $1/r$ = 90 days, five districts fall
  below 1: Nsanje (0.86), Nkhata Bay (0.93), Karonga (0.96), Nkhotakota (0.96) and
  Mangochi (0.99), and two more are within 0.02 of it. Whether these low-transmission
  districts are above threshold therefore depends on the duration of infection, which
  the data do not determine (`docs/inference.md`, Section 10).
- **Sensitivity.** Across districts, $R_0$ at 90 days is 0.32 to 1.29 times its value at
  177 days (median 0.64); at 300 days, 1.36 to 1.67 times (median 1.51). The ranking
  is stable from 177 to 300 days (Spearman correlation 0.97) and less so at 90 days
  (0.76). This is larger than for Ntcheu alone, where $R_{\text{ref}}$ barely moved
  along the $(r, \rho)$ ridge: there the mosquito parameters adjusted with $r$, here
  they are fixed.
- **Reporting and transmission.** Within a district, the level of reported cases fixes
  roughly the product of the reporting fraction and the prevalence, and the prevalence
  increases with $R_0$; across districts, $R_0$ and $\rho$ at the mode have a rank
  correlation of -0.65. Part of the difference between districts may therefore be a
  difference in reporting rather than in transmission. The highest $R_0$ values
  (Chitipa 5.7, Lilongwe 4.1) go with the lowest reporting fractions (0.13 and 0.11);
  these two values should not be read on their own.
- **Plausibility.** Two breeding-site memories are more than two prior standard
  deviations from the prior median of 14 days: Chikwawa (60 days) and Rumphi
  (4 days). Nkhotakota has no rainfall effect at its mode ($\beta = -0.04$). Reporting
  fractions range from 0.11 to 0.60, residual scales from 0.15 to 0.34.

## 3. What these results are not

- No posterior uncertainty: modes only. The sensitivity to $1/r$ shows one direction
  of uncertainty, not all of it.
- Conditional on the common biology of Ntcheu: if the mosquito death rate or the
  duration of infection differ between districts, these values change.
- The incubation period uses each district's mean temperature; temperature does not
  vary through the year in this version (`docs/inference.md`, Section 10).
- The calibration uses all months of Ntcheu. A forecast evaluation must not use it as
  is: the common parameters would carry information from the test months. The
  evaluation in `docs/forecasting.md` recalibrates them at each origin.
