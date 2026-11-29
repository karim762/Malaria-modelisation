# Insecticide-treated nets: scenarios of use and efficacy

`src/malaria/itn.py`, `scripts/22_itn_scenarios.py`, `results/itn_scenarios.json`. This document asks what the
fitted district models imply when the use of insecticide-treated nets (ITNs) changes,
under stated assumptions about how nets act on mosquitoes. **The results are scenarios
computed in a model, not causal estimates of the effect of nets, and not health
recommendations.** Each section says whether its numbers are observed, assumed or
simulated.

## 1. Observed data

Malawi Malaria Indicator Survey 2017 (NMCP and ICF, 2018), key indicators, percent:

| indicator | North | Central | South | National |
|---|---|---|---|---|
| households with at least one ITN | 85.4 | 73.8 | 88.8 | 82.1 |
| households with one ITN per two people | 53.1 | 29.9 | 49.7 | 41.7 |
| population with access to an ITN in the household | 71.9 | 52.8 | 70.6 | 63.1 |
| population that slept under an ITN, in households with at least one | 66.3 | 59.8 | 71.4 | 66.2 |
| children under 5 who slept under an ITN | 69.4 | 62.5 | 72.1 | 67.6 |

National use, population that slept under an ITN the night before: 41.1% in 2012 and
57.4% in 2017 (MIS 2012 and 2017, as analysed by Tangena et al., 2023).

**Derived quantity: a regional approximation of use.** Population use by region,
$u_{\text{obs}}$, is taken as the product of the share of households with an ITN and the
use in those households: 0.566 (North), 0.441 (Central), 0.634 (South). This ignores
differences in household size; nationally, the product is 0.543 against 0.574 reported
directly. Every district gets the value of its region. **No district-level ITN data
are used**: $u_{\text{obs}}$ is a regional approximation from one survey, not a
measurement of use in each district, and within-region differences are not
represented.

These figures distinguish three things that the model keeps apart:

- **coverage**: owning nets and having enough of them (rows 1 to 3);
- **use**: sleeping under one (rows 4 and 5); in the model, use $u$ is the fraction of
  the population sleeping under an ITN;
- **efficacy**: what happens to a mosquito that meets a net in use (Section 2).

## 2. Assumptions

| quantity | value | basis |
|---|---|---|
| fraction of bites taken while people are in bed, $\varphi_B$ | 0.79 (sensitivity 0.6, 0.9) | average across African settings, Sherrard-Smith et al. (2019); not specific to Malawi |
| outcome of a feeding attempt on a person under a net | three scenarios, below | not estimated here |
| gonotrophic cycle $T_c$ | 3 days (sensitivity 2, 4) | usual order of magnitude for *Anopheles* |
| mosquito death rate without the change, $g$ | 0.089 per day | fitted, Ntcheu (`docs/districts.md`) |
| the fitted state corresponds to the MIS 2017 use | — | the fits cover 2005-2023; sensitivity with the 2012 level |

Efficacy scenarios: a feeding attempt on a person under a net kills the mosquito with
probability $k_N$, ends without a blood meal with probability $r_N$ (repelled or
blocked), and succeeds otherwise.

| scenario | $k_N$ | $r_N$ | meant to represent |
|---|---|---|---|
| susceptible | 0.50 | 0.40 | new pyrethroid nets, susceptible vectors |
| moderate resistance (reference) | 0.25 | 0.45 | reduced killing, barrier intact |
| high resistance | 0.10 | 0.40 | little killing, aged or damaged nets |

These values are not taken from a single study. They span the qualitative range of the
literature: ITNs reduced malaria in the trials of the Cochrane review (Pryce et al.,
2018), run before pyrethroid resistance spread; in a model fitted to experimental-hut
data, pyrethroid-only nets lose their killing effect as resistance rises but keep
giving personal protection until resistance is high (Churcher et al., 2016). In Malawi, resistance of
*An. funestus* to pyrethroids has been reported since the early 2010s (Riveron et al.,
2015; Mzilahowa et al., 2016) and has worsened markedly between 2014 and 2021, with a large
loss of efficacy of pyrethroid-only nets and better results for PBO nets in bioassays
(Menze et al., 2022). The reference scenario is therefore the moderate one, and the
high-resistance scenario is not an extreme case for Malawi.

## 3. Model of the net effect

Following the feeding-cycle approach of Le Menach et al. (2007), in a simplified form.
A feeding attempt meets a net in use with probability $\varphi_B u$. Write
$e = 1 - \varphi_B (k_N + r_N)$ for the success of an attempt on a net user. Then

- mean feeding success: $s(u) = 1 - \varphi_B u (k_N + r_N) = u e + (1 - u)$;
- transmission factor with users and non-users: $s_2(u) = u e^2 + (1 - u)$. A mosquito
  bites a user with relative weight $e$, and a user is bitten with relative weight $e$,
  so the next-generation product is $\sum_i (\text{share}_i)\, e_i^2$; with a single
  homogeneous group it would be $s(u)^2 \le s_2(u)$;
- mosquito death rate: the probability of surviving a cycle is multiplied by
  $1 - \varphi_B u k_N$, so $g(u) = g_0 - \ln(1 - \varphi_B u k_N) / T_c$.

The fitted parameters describe the state at the observed use $u_{\text{obs}}$. A scenario
$u$ is applied relative to it:

$$
\lambda \to \lambda \frac{s(u)}{s(u_{\text{obs}})}, \qquad
\alpha \to \alpha \frac{s_2(u)/s_2(u_{\text{obs}})}{s(u)/s(u_{\text{obs}})}, \qquad
g \to g + \frac{\ln(1 - \varphi_B u_{\text{obs}} k_N) - \ln(1 - \varphi_B u k_N)}{T_c},
$$

so that the mean force of infection on humans scales with $s$ and $R_0^2$, which is
proportional to $\alpha \lambda$ at fixed $g$, with $s_2$. $g$ acts through mosquito
density, survival through the incubation period and the mosquito infectious period.

**Computation.** For each district and each $1/r$ setting, the climatological $R_0$
(`docs/inference.md`, Section 7) is computed exactly on 16 values of $g$ between 0.02
and 0.45 per day and interpolated (cubic spline in log-log; largest error at three
off-grid checks $8 \times 10^{-7}$). The threshold use $u^*$, the smallest $u$ in
$[u_{\text{obs}}, 1]$ with $R_0 \lt 1$, is found by bisection. The long-run incidence
starts from the fitted seasonal state and runs the climatological year 40 times with
the scenario parameters; the last year is compared with the fitted state (change over
the last year below 0.05% of the baseline in every case).

**Checks** (`results/itn_scenarios.json`, `tests/test_itn.py`). At $u = u_{\text{obs}}$ the
scenario reproduces the fitted model: $R_0$ agrees with `results/district_fits.json` to
$7 \times 10^{-7}$ (to $3 \times 10^{-5}$ against the rounded values stored there) and
the long-run incidence is the fitted one exactly. The periodic $R_0$ is recomputed with
the modified mortality, which changes the mosquito density, the survival through the
incubation period and the infectious period: at $u = 0.8$ the $R_0$ computed directly
from the scenario parameters $(\alpha', \lambda', g')$ agrees with the interpolated
value to $1.3 \times 10^{-6}$ in all 27 districts. The full run takes about
10 minutes on two cores, almost all of it for the $R_0$ grid.

## 4. Results (simulated)

Reference assumptions: moderate resistance, $\varphi_B = 0.79$, $T_c = 3$ days,
$1/r = 177$ days. Districts ordered by $R_0$ at the observed use.

| district | region | $u_{\text{obs}}$ | $R_0$ at $u_{\text{obs}}$ | $R_0$ at $u$ = 0.8 | $R_0$ at $u$ = 1 | $u^*$ susceptible | $u^*$ moderate | $u^*$ high | access needed (moderate) | incidence at $u$ = 0.8 (moderate) |
|---|---|---|---|---|---|---|---|---|---|---|
| Chitipa | North | 0.57 | 5.66 | 3.45 | 2.05 | 0.96 | — | — | — | 0.90 |
| Lilongwe | Central | 0.44 | 4.05 | 1.88 | 1.10 | 0.80 | — | — | — | 0.70 |
| Mulanje | South | 0.63 | 3.68 | 2.51 | 1.45 | 0.91 | — | — | — | 0.87 |
| Ntchisi | Central | 0.44 | 3.55 | 1.66 | 0.97 | 0.77 | 0.99 | — | 1.19 | 0.62 |
| NkhataBay | North | 0.57 | 2.88 | 1.66 | 0.94 | 0.80 | 0.98 | — | 1.24 | 0.65 |
| Dedza | Central | 0.44 | 2.85 | 1.26 | 0.72 | 0.70 | 0.89 | — | 1.06 | 0.36 |
| Mwanza | South | 0.63 | 2.75 | 1.89 | 1.10 | 0.86 | — | — | — | 0.78 |
| Rumphi | North | 0.57 | 2.72 | 1.57 | 0.89 | 0.79 | 0.96 | — | 1.22 | 0.62 |
| Zomba | South | 0.63 | 2.42 | 1.68 | 0.99 | 0.84 | 1.00 | — | 1.11 | 0.72 |
| Mzimba | North | 0.57 | 2.40 | 1.39 | 0.79 | 0.77 | 0.92 | — | 1.17 | 0.52 |
| Dowa | Central | 0.44 | 2.37 | 1.11 | 0.65 | 0.67 | 0.84 | — | 1.01 | 0.19 |
| Mchinji | Central | 0.44 | 2.35 | 1.12 | 0.66 | 0.67 | 0.85 | — | 1.01 | 0.20 |
| Ntcheu | Central | 0.44 | 2.31 | 1.13 | 0.68 | 0.68 | 0.85 | — | 1.02 | 0.22 |
| Blantyre | South | 0.63 | 2.14 | 1.48 | 0.87 | 0.81 | 0.95 | — | 1.06 | 0.64 |
| Phalombe | South | 0.63 | 1.98 | 1.37 | 0.81 | 0.80 | 0.93 | — | 1.03 | 0.57 |
| Chikwawa | South | 0.63 | 1.93 | 1.35 | 0.80 | 0.79 | 0.92 | — | 1.03 | 0.56 |
| Neno | South | 0.63 | 1.85 | 1.29 | 0.76 | 0.78 | 0.90 | — | 1.00 | 0.50 |
| Kasungu | Central | 0.44 | 1.68 | 0.80 | 0.47 | 0.58 | 0.70 | 0.93 | 0.83 | 0.00 |
| Thyolo | South | 0.63 | 1.66 | 1.16 | 0.69 | 0.76 | 0.86 | — | 0.96 | 0.36 |
| Balaka | South | 0.63 | 1.62 | 1.12 | 0.66 | 0.75 | 0.85 | — | 0.94 | 0.29 |
| Nkhotakota | Central | 0.44 | 1.60 | 0.82 | 0.50 | 0.59 | 0.70 | 0.92 | 0.84 | 0.00 |
| Chiradzulu | South | 0.63 | 1.57 | 1.09 | 0.64 | 0.74 | 0.84 | — | 0.93 | 0.23 |
| Machinga | South | 0.63 | 1.56 | 1.09 | 0.64 | 0.74 | 0.84 | — | 0.93 | 0.23 |
| Salima | Central | 0.44 | 1.55 | 0.79 | 0.48 | 0.58 | 0.68 | 0.89 | 0.82 | 0.00 |
| Karonga | North | 0.57 | 1.51 | 0.92 | 0.54 | 0.67 | 0.76 | 0.95 | 0.97 | 0.00 |
| Mangochi | South | 0.63 | 1.40 | 0.98 | 0.58 | 0.72 | 0.79 | 0.94 | 0.88 | 0.00 |
| Nsanje | South | 0.63 | 1.35 | 0.95 | 0.57 | 0.71 | 0.78 | 0.92 | 0.87 | 0.00 |

"—": $R_0$ stays above 1 even with the whole population under a net. "Access needed":
the share of the population with access to an ITN that would give $u^*$ if the use
among people with access stayed as in 2017 (0.79 North, 0.84 Central, 0.90 South);
above 1, $u^*$ needs more use per person with access, not only more nets. Incidence:
annual infections in the long run relative to the fitted state, both from the model.

Figures: `figures/itn_r0_use.png` ($R_0$ against use, one line per district, three
efficacy scenarios), `figures/itn_threshold.png` ($u^*$ and its sensitivity),
`figures/itn_incidence.png` (long-run incidence), `figures/itn_threshold_map.png`
(map of $u^*$; boundaries from GADM 4.1, not redistributed).

- **Threshold, reference scenario.** $R_0$ falls below 1 before $u = 1$ in 23 of 27
  districts, at uses from 0.68 (Salima) to 1.00 (Zomba); median over all districts 0.89.
  It does not in Chitipa, Lilongwe, Mulanje and Mwanza, where $R_0$ at $u = 1$ is still
  1.10 to 2.05. In 10 districts $u^*$ could be reached with more nets at the 2017
  use per person with access; in the other 13 it would also need more of the people
  with a net to sleep under it.
- **Efficacy drives the answer.** With the susceptible scenario every district can
  pass below 1 (median $u^*$ 0.76, 0.58 to 0.96); with high resistance only six can
  (Kasungu, Nkhotakota, Salima, Karonga, Mangochi, Nsanje, all at $u^* \ge 0.89$), and
  none at the 2017 use per person with access. At $u = 1$, $R_0$ is 0.15-0.78,
  0.47-2.05 and 0.88-3.51 in the three scenarios.
- **Incidence.** Under the reference scenario, long-run infections relative to the
  fitted state have median 0.78 at $u = 0.7$, 0.36 at $u = 0.8$ and 0 at $u = 0.9$
  (10-90% range over districts 0.23-0.92, 0-0.75 and 0-0.52). The decrease is
  steeper than for $R_0$ because, without immunity in the model, incidence near the
  threshold falls towards zero. With high resistance the median is still 0.42 at
  $u = 1$.
- **Same $R_0$, different gain.** The Central region has the lowest observed use (0.44)
  and gains most from a given $u$: at $u = 0.8$ its districts reach $R_0$ 0.79 to 1.88
  against 0.95 to 2.51 in the South, whose observed use is already 0.63. This follows
  from the assumption that the fitted state contains the observed use: for the same
  fitted $R_0$, a district with less use has more room to gain.

## 5. Sensitivity (simulated)

One assumption changed at a time from the reference (`figures/itn_threshold.png`):

| variant | districts with $u^* \le 1$ | median $u^*$ (all districts) | $u^* \le 1$ at the 2017 use per person with access |
|---|---|---|---|
| reference | 23 | 0.89 | 10 |
| $\varphi_B$ = 0.6 | 13 | above 1 | 5 |
| $\varphi_B$ = 0.9 | 25 | 0.83 | 17 |
| $T_c$ = 2 days | 25 | 0.82 | 17 |
| $T_c$ = 4 days | 19 | 0.93 | 9 |
| $1/r$ = 90 days | 21 | 0.84 | 16 |
| $1/r$ = 300 days | 19 | 0.95 | 8 |
| fitted state at the 2012 use level | 25 | 0.77 | — |
| susceptible | 27 | 0.76 | 23 |
| high resistance | 6 | above 1 | 0 |

- What holds in every variant: $R_0$ decreases with use in every district, and six
  districts (Kasungu, Nkhotakota, Salima, Karonga, Mangochi, Nsanje) pass below 1 before
  $u = 1$. Thirteen do in every variant except high resistance. Chitipa and Mulanje
  pass below 1 only with the susceptible scenario.
- The number of districts that can pass below 1 ranges from 6 to 27, mostly through
  the efficacy of nets and the fraction of bites taken in bed, the two quantities
  that are not measured for Malawi in this project.
- If the fitted state reflects the lower use of 2012 rather than that of 2017, the
  same fitted transmission is reached with less protection and more districts can pass
  below 1 (25 instead of 23).

**Consistency check.** The assumptions imply a death rate without nets,
$g_0 = g + \ln(1 - \varphi_B u_{\text{obs}} k_N)/T_c$. With the fitted $g = 0.089$ per
day, the susceptible scenario gives $g_0 = 0.005$ (North) and $-0.007$ (South) at the
reference $\varphi_B$ and $T_c$: mosquitoes that would almost never die without nets,
outside the field range of daily survival 0.68-0.98 (Matthews et al., 2020;
`docs/inference.md`, Section 4) or impossible. The moderate and high-resistance
scenarios give 0.045 to 0.078 per day, inside that range, except moderate resistance
with $\varphi_B = 0.9$ and $T_c = 2$ days in the South (0.012). Within this model, nets
that kill half the mosquitoes they meet are not compatible with the death rate fitted
at the 2017 use. **This is not evidence of resistance.** It is a conflict between
assumptions inside the model, and other explanations fit it as well: $g$, fixed at the
Ntcheu calibration, may be too low; $\varphi_B$ or the reference use may be lower than
assumed; or the fitted state may not correspond to the 2017 use. It is consistent with
the resistance reported for Malawi (Section 2), which comes from entomological studies,
not from this model.

## 6. Limits

- Use is a regional approximation (ownership times use in owning households, MIS
  2017), not district data; one survey year for the reference state, while the fits
  cover 2005-2023, when use changed. A district whose use differed from
  its region's would have a different $u^*$.
- Efficacy is assumed, not estimated, and constant: no decay of insecticide or net
  integrity with time, no PBO or dual-active-ingredient nets, no change of resistance.
  Net age has been associated with lower protection in southern Malawi (Buchwald et
  al., 2019).
- Simplified feeding cycle: a repelled mosquito loses one cycle, and does not feed on
  another person or on animals in the same night; no diversion, no change of biting
  time or place in response to nets; $\varphi_B$ is an African average.
- Two human groups (users and non-users) enter $R_0$ exactly but the incidence model
  is homogeneous; use is assigned at random each night rather than to the same people.
- No immunity, no treatment, no other intervention; the long-run incidence is a
  stationary state of the climatological year, not a trajectory, and says nothing
  about how fast it would be reached.
- Common biology from Ntcheu, modes without posterior uncertainty
  (`docs/districts.md`); $R_0$ is on the one-generation scale.
- Observed associations in Malawi are mixed: Tangena et al. (2023) find child malaria
  prevalence negatively associated with ITN use in the MIS 2012-2017, with marked
  spatial differences, and cite earlier Malawian studies with no association or
  limited protection. The scenarios describe the model, not measured effects.

## References

- Buchwald AG, et al. (2019). Net age, but not integrity, may
  be associated with decreased protection against *Plasmodium falciparum* infection in
  southern Malawi. *Malaria Journal* 18, 329.
- Churcher TS, Lissenden N, Griffin JT, Worrall E, Ranson H (2016). The impact of
  pyrethroid resistance on the efficacy and effectiveness of bednets for malaria
  control in Africa. *eLife* 5, e16090.
- Le Menach A, et al. (2007). An elaborated feeding cycle model
  for reductions in vectorial capacity of night-biting mosquitoes by
  insecticide-treated nets. *Malaria Journal* 6, 10.
- Matthews J, Bethel A, Osei G (2020). An overview of malarial *Anopheles* mosquito
  survival estimates in relation to methodology. *Parasites & Vectors* 13, 233.
- Menze BD, et al. (2022). Marked aggravation of pyrethroid
  resistance in major malaria vectors in Malawi between 2014 and 2021 is partly linked
  with increased expression of P450 alleles. *BMC Infectious Diseases* 22, 660.
- Mzilahowa T, et al. (2016). Increasing insecticide resistance in
  *Anopheles funestus* and *Anopheles arabiensis* in Malawi, 2011-2015. *Malaria
  Journal* 15, 563.
- National Malaria Control Programme (NMCP) [Malawi] and ICF (2018). *Malawi Malaria
  Indicator Survey 2017*. Lilongwe and Rockville.
- Pryce J, Richardson M, Lengeler C (2018). Insecticide-treated nets for preventing
  malaria. *Cochrane Database of Systematic Reviews* 11, CD000363.
- Riveron JM, et al. (2015). Rise of multiple insecticide
  resistance in *Anopheles funestus* in Malawi: a major concern for malaria vector
  control. *Malaria Journal* 14, 344.
- Sherrard-Smith E, et al. (2019). Mosquito feeding behavior and
  how it influences residual malaria transmission across Africa. *PNAS* 116,
  15086-15095.
- Tangena J-AA, Mategula D, Sedda L, Atkinson PM (2023). Unravelling the impact of
  insecticide-treated bed nets on childhood malaria in Malawi. *Malaria Journal* 22, 16.
