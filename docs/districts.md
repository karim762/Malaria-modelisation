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
| Chitipa | 25.10 | 0.86 | 9.7 | 0.13 | 0.26 | 5.66 | 5.09 | 6.25 |
| Lilongwe | 14.44 | 0.66 | 21.6 | 0.11 | 0.21 | 4.05 | 3.23 | 5.02 |
| Mulanje | 12.20 | 0.62 | 19.3 | 0.20 | 0.25 | 3.68 | 3.27 | 4.24 |
| Ntchisi | 11.25 | 0.58 | 9.0 | 0.25 | 0.29 | 3.55 | 3.16 | 3.81 |
| NkhataBay | 8.27 | 0.12 | 8.7 | 0.45 | 0.15 | 2.88 | 1.31 | 3.51 |
| Dedza | 7.10 | 0.63 | 8.5 | 0.18 | 0.22 | 2.85 | 2.57 | 3.36 |
| Mwanza | 7.18 | 0.49 | 32.2 | 0.39 | 0.29 | 2.75 | 2.77 | 3.20 |
| Rumphi | 6.60 | 0.57 | 4.0 | 0.29 | 0.23 | 2.72 | 4.23 | 3.11 |
| Zomba | 5.49 | 0.46 | 19.6 | 0.22 | 0.20 | 2.42 | 3.00 | 2.79 |
| Mzimba | 5.14 | 0.62 | 18.8 | 0.18 | 0.20 | 2.40 | 2.02 | 2.87 |
| Dowa | 5.21 | 0.48 | 10.4 | 0.23 | 0.26 | 2.37 | 2.06 | 2.82 |
| Mchinji | 5.06 | 0.54 | 21.3 | 0.26 | 0.25 | 2.35 | 1.99 | 2.90 |
| Ntcheu | 4.85 | 0.59 | 27.3 | 0.27 | 0.21 | 2.31 | 1.92 | 2.75 |
| Blantyre | 4.35 | 0.43 | 29.8 | 0.22 | 0.18 | 2.14 | 1.93 | 2.35 |
| Phalombe | 3.72 | 0.41 | 16.7 | 0.23 | 0.22 | 1.98 | 1.80 | 2.20 |
| Chikwawa | 3.46 | 0.73 | 60.2 | 0.30 | 0.25 | 1.93 | 1.50 | 2.25 |
| Neno | 3.30 | 0.36 | 14.6 | 0.59 | 0.23 | 1.85 | 3.34 | 2.35 |
| Kasungu | 2.59 | 0.52 | 17.1 | 0.28 | 0.28 | 1.68 | 1.56 | 1.85 |
| Thyolo | 2.63 | 0.39 | 5.6 | 0.22 | 0.24 | 1.66 | 1.60 | 1.74 |
| Balaka | 2.47 | 0.45 | 16.6 | 0.36 | 0.27 | 1.62 | 1.55 | 1.83 |
| Nkhotakota | 2.56 | -0.04 | 12.3 | 0.60 | 0.22 | 1.60 | 1.34 | 2.05 |
| Chiradzulu | 2.16 | 0.67 | 19.7 | 0.27 | 0.34 | 1.57 | 1.42 | 1.88 |
| Machinga | 2.38 | 0.28 | 11.3 | 0.37 | 0.22 | 1.56 | 1.59 | 1.66 |
| Salima | 2.35 | 0.28 | 10.6 | 0.52 | 0.28 | 1.55 | 1.43 | 1.87 |
| Karonga | 2.26 | 0.15 | 10.7 | 0.44 | 0.25 | 1.51 | 1.35 | 1.73 |
| Mangochi | 1.93 | 0.23 | 14.6 | 0.42 | 0.19 | 1.40 | 1.38 | 1.52 |
| Nsanje | 1.79 | 0.24 | 24.6 | 0.60 | 0.23 | 1.35 | 1.20 | 1.57 |

(`figures/r0_districts.png`; map in `figures/r0_map.png`, district boundaries from
GADM 4.1, not redistributed.)

- **Correction.** A first version of this table gave lower values at 90 days (five
  districts below 1) and higher values at 300 days: $R_0$ was computed with the new
  $r$ but with the emergence rate $\lambda$ of the 177-day setting, so that it did not
  correspond to the fitted model. The modes themselves were right; only $R_0$ is
  recomputed here.
- **Threshold.** Every district has $R_0 \gt 1$ for each of the three durations of
  infection: median 2.14, range 1.35-5.66 at 177 days; lowest value 1.20 (Nsanje) at
  90 days and 1.52 (Mangochi) at 300 days.
- **Sensitivity.** Across districts, $R_0$ at 90 days is 0.45 to 1.80 times its value at
  177 days (median 0.90); at 300 days, 1.05 to 1.28 times (median 1.16). The largest
  changes at 90 days are in Nkhata Bay (0.45 times), Neno (1.80) and Rumphi (1.56),
  where the reporting fraction and the rainfall effect shift most when $1/r$ changes
  (Neno: $\rho$ from 0.59 to 0.21 and $\beta$ from 0.36 to 0.93). The ranking is
  stable from 177 to 300 days (Spearman correlation 0.97) and less so at 90 days
  (0.76).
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
