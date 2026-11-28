# Inference: model for the data, priors, checks and the fit for one district

This document covers what is fixed before any parameter is fitted: how covariates drive
the model without leaving the biological region, which parameter combinations the data
can identify, the priors and their sources, the numerical integrator over the whole
prior, and what the priors imply (prior predictive check). Section 10 reports the
Bayesian fit for one district and the checks made on it. The district is Ntcheu
(seasonal strength 0.79, 1% of months beyond 4 robust deviations; `results/eda.json`).
Code: `src/malaria/forced.py`, `src/malaria/priors.py`, `src/malaria/inputs.py`,
`src/malaria/fit.py`, `src/malaria/mh.py`, `scripts/03_prior_predictive.py` to
`scripts/10_targeted_chains.py`.

## 1. Covariates drive emergence, not density

In `docs/model.md` the mosquito density $m(t)$ was prescribed, and the region
$\Omega$ is invariant only if $\dot m \ge -g m$. A density written directly as a
function of rainfall, $m(t) = \bar m \exp(\beta z(t))$, breaks this as soon as rainfall
drops quickly. The model therefore takes rainfall as a driver of *emergence*:

```math
\dot M = \Lambda(t) - g M, \qquad
\dot H = \frac{z(t) - H}{\tau}, \qquad
\Lambda(t) = \bar\Lambda \exp\big(\beta H(t) + u(t)\big) \ge 0,
```

with $z$ the standardised $\log(1 + \text{rainfall})$ of the current month (piecewise
constant), $H$ a breeding-site index that follows rainfall with memory $\tau$ days, and
$u$ a latent term (zero in this document, Section 10 otherwise). Breeding sites fill
with rain and dry out over weeks; $H$ also removes the jump in emergence that a
piecewise-constant $z$ would put at every month boundary. A fixed lag of one month was
used before $H$ was introduced; with $H$ the delay is estimated through $\tau$ and no
lag is applied. Susceptible mosquitoes then satisfy

```math
\dot S = \Lambda(t) - (g + a c\, x)\, S ,
```

so $S = 0$ implies $\dot S = \Lambda \ge 0$: the region is invariant for any non-negative
emergence, with no condition on the covariates ($H$ is an index and may be negative; it
does not enter the invariance argument). This is also the biological mechanism
(rain creates breeding sites; larvae develop into adults in about 9-12 days in tropical
areas, according to the CDC), and the density now lags rainfall by the breeding-site
memory and the adult lifespan instead of following it instantly.

The incubation period in the mosquito depends on temperature through the degree-day
model of Detinova (1962), $n(T) = D / (T - 16)$ days for *P. falciparum*, reviewed by
Ohm et al. (2018). The model uses the monthly temperature, with $(T - 16)_+$ replaced
by a smooth version so that the likelihood stays differentiable. The degree-day model is
known to be poor below about 20 °C (Waite et al. 2019); $D$ gets a prior rather than a
fixed value, and NASA POWER gives outdoor air temperature on a coarse grid, not the
temperature where mosquitoes rest. In the fit this seasonal incubation period
conflicted with the priors and the fitted model keeps it at the mean temperature
(Section 10); the checks of Sections 5, 6 and 8 use that fitted version.

## 2. Model for the observations

Monthly new infections per human come from the cumulative counter $W$ of the model.
Cases are reported $d$ days after infection (intrinsic incubation plus time to seek
care), so the infections reported in month $t$, which ends at time $e_t$, are

```math
\tilde I_t = W(e_t - d) - W(e_{t-1} - d) ,
```

with $W$ interpolated linearly on the integration grid (32 steps per month; against 512
steps the relative difference is below $2 \times 10^{-3}$, `tests/test_forced.py`). This
needs $d$ shorter than a month, which the prior ensures, and leaves the first month
without a value; it is dropped from the likelihood. Assuming instead that infections
are spread evenly within each month gives
$\tilde I_t = (1 - d/L_t) I_t + (d/L_{t-1}) I_{t-1}$ with $L_t$ the month length; with
emergence changing from month to month this approximation differed from the exact
expression by up to 54% in a test, so it is not used. The location of the observations is

```math
m_t = \rho\, N_t\, \tilde I_t ,
```

with $N_t$ the census-based population and $\rho$ the fraction of infections that
become reported confirmed cases. What $m_t$ means depends on the likelihood:

| likelihood | model | meaning of $m_t$ |
|---|---|---|
| Student-$t$ on the log scale | $\log y_t = \log m_t + \sigma \varepsilon_t$, $\varepsilon_t \sim t_\nu$, $\nu > 1$ | median of $y_t$; $\mathbb E[y_t] = +\infty$ for every $\nu$ |
| contaminated log-normal | $\log y_t \sim (1-\pi)\,\mathcal N(\log m_t, \sigma^2) + \pi\, \mathcal N(\log m_t - \delta, \tau^2)$ | median of the main component; all moments finite |
| negative binomial | $y_t \sim \mathrm{NB}(\text{mean } m_t, \phi)$ | mean of $y_t$ |

The first two model $\log y_t$ and accept the non-integer values of 2013-2014 as they
are; the second also describes reporting drops (79% of the extreme residuals are drops,
`results/eda.json`) by a frequency $\pi$ and a size $\delta$. The negative binomial is a
distribution on integers: it is fitted without the non-integer months (for Ntcheu,
the 24 months of 2013-2014), and its comparison with the other two uses the months that
all three share.

**Comparing the three.** On the original scale the Student model has no finite mean, so
its CRPS, $\mathbb E|Y - y| - \tfrac12 \mathbb E|Y - Y'|$, is infinite, and any estimate
from samples is meaningless. Comparisons are therefore made on $\log(1 + Y)$, where all
three predictive distributions have a finite first moment provided $\nu > 1$ (hence the
truncation of the prior on $\nu$). Their log predictive densities are not directly
comparable either, since two are densities of $\log y$ and one is a probability mass
on integers; PSIS-LOO is used only between the two continuous models, and the CRPS on
$\log(1 + Y)$ for all three.

## 3. What the data can identify

**Proposition (structural).** The incidence depends on $a, b, c$ and $\bar\Lambda$
only through $\alpha = ac$ and $\lambda = ab\bar\Lambda$.

*Proof.* Multiply the mosquito variables by $ab$: $\tilde E_i = ab E_i$,
$\tilde Y = ab Y$, $\tilde M = ab M$, $\tilde S = ab S$. Then

```math
\dot x = \tilde Y (1 - x) - r x, \quad
\dot{\tilde E}_1 = \alpha\, x\, \tilde S - (\kappa + g)\tilde E_1, \quad
\dot{\tilde M} = ab\,\Lambda(t) - g \tilde M, \quad
\dot W = \tilde Y (1 - x),
```

and the other equations are linear and unchanged. Only $\alpha$ and
$ab\Lambda(t) = \lambda \exp(\beta z + u)$ remain. $\square$

So $a$, $b$, $c$ and the mosquito density are not separately identifiable from case
counts, whatever the amount of data, and the code works with $(\alpha, \lambda, g, r, D,
\beta)$ plus the observation parameters. The Macdonald number is a function of these:
$R_M = (\lambda/g)\, \alpha\, P_k / (r g)$.

Whether $R_0$ is *practically* identifiable is a separate question. The level of cases
fixes $\rho \cdot r x$ (at equilibrium new infections balance recoveries), so $\rho$ and
the prevalence trade off; $R_0$ is informed mainly by the shape of the season (Section 7
of `docs/model.md`), and that relation is not monotone. Section 6 below quantifies this
before fitting.

## 4. Priors and their sources

All rates are per day. The priors are independent in the coordinates used by the
sampler: $\log\alpha$, $\log R_{\text{ref}}$, $\log g$, $\log(1/r)$, $D$, $\beta$,
$\log\tau$, $\operatorname{logit}\rho$, $d$, where $R_{\text{ref}}$ is the Macdonald number at
the district's mean temperature and mean rainfall; $\lambda$ is then determined.

| parameter | prior | median and 95% range | source |
|---|---|---|---|
| $a$ (bites per mosquito per day) | $\log\mathcal N(\log 0.33, 0.35)$ | 0.33 [0.17, 0.66] | baseline 0.33-0.50, range 0.10-1.0 (Chitnis et al. 2008); 95% of blood meals human (Charlwood et al. 1995) |
| $c$ (human to mosquito, per bite) | $\log\mathcal N(\log 0.3, 0.5)$, $c \le 1$ | 0.30 [0.11, 0.80] | baseline 0.24-0.48, range 0.072-0.64 (Chitnis et al. 2008) |
| $\alpha = ac$ | product of the two | | |
| $g$ (mosquito death rate) | $\log\mathcal N(\log 0.16, 0.5)$ | 0.16 [0.06, 0.43] | daily survival $e^{-g}$: 0.74 for *An. funestus* in Mozambique (Charlwood et al. 2023), 0.76 and 0.86 for *An. arabiensis* and *An. funestus* in Tanzania (Ntabaliba et al. 2023), 0.68-0.98 across studies (Matthews et al. 2020) |
| $1/r$ (duration of infection, days) | $\log\mathcal N(\log 160, 0.45)$ | 160 [66, 386] | 130-135 days in malariatherapy data (Sama et al. 2006; Henry et al. 2022), 70-179 days in a cohort by age (Bretscher et al. 2015), baseline 286 days, range 59-714 (Chitnis et al. 2008) |
| $D$ (degree-days) | $\mathcal N(111, 15)$, $D \ge 60$ | 111 [82, 140] | Detinova (1962), reviewed by Ohm et al. (2018) |
| $R_{\text{ref}}$ (Macdonald number) | $\log\mathcal N(\log 30, 1.5)$ | 30 [1.6, 570] | 121 African estimates from about 1 to over 3,000 (Smith et al. 2007) |
| $\beta$ | $\mathcal N(0.5, 0.5)$ | | weakly informative, positive mean |
| $\tau$ (breeding-site memory, days) | $\log\mathcal N(\log 14, 0.6)$ | 14 [4.3, 45] | weakly informative: pools persist from days to a few weeks after rain |
| $\rho$ | $\operatorname{logit}\rho \sim \mathcal N(\operatorname{logit} 0.2, 1)$ | 0.20 [0.03, 0.65] | weakly informative |
| $d$ (infection to report, days) | $\mathcal N(14, 3)$ on $[5, 25]$ | | *P. falciparum* incubation 9-14 days, plus care seeking |
| $\sigma$ | half-normal(0.3) | | robust sd of log residuals 0.16 (`results/eda.json`) |
| $\nu$ | Gamma(2, rate 0.1) truncated to $\nu > 1$ | | Juárez and Steel (2010); $\nu > 1$ keeps $\log(1+Y)$ integrable (Section 2) |

$b$ does not appear: it is absorbed into $\lambda$ (Section 3).

## 5. Integrating over the whole prior

The stiffness found in `docs/model.md` depends on the parameters. When the force of
infection on humans $\tilde Y$ is large, $x$ relaxes at rate $\tilde Y + r$, and the
explicit step limit $h < 2.785 / (\tilde Y + r)$ collapses. Over 1,000 prior draws for
Ntcheu, classical RK4 with 32 steps per month returns non-finite values for
6.4% of them. Among the finite runs, $h$ times the spectral radius of the Jacobian
exceeds the RK4 limit 2.785 in 1.1% of draws (99th percentile 2.82, maximum 3.22), so
those runs are inaccurate even when they stay finite.

The model is therefore integrated with ETDRK4 (Cox and Matthews, 2002). Writing
$\dot u = L u + N(u)$ with $L$ the diagonal
$(-(\tilde Y + r), -(\kappa + g), \dots, -g, -g, -1/\tau, 0)$ frozen at the start of
each step and $N = f - Lu$ is an exact rewriting, so the scheme stays fourth order,
while the stiff decays are integrated exactly. The coefficients are the functions
$\varphi_1, \varphi_2, \varphi_3$ of $hL$, in closed form, with a Taylor series for
$|hL| \lt 1$ to avoid cancellation; they agree with the contour means of Kassam and
Trefethen (2005) to a relative $1.6 \times 10^{-9}$. Only the first entry of $L$
changes within a month, so the others are computed once per month; with this, one
evaluation of the log-posterior and its gradient for Ntcheu takes 18 ms instead of
583 ms with contour means at every step. Checks
(`tests/test_forced.py`): observed order 4.2 on a non-stiff test problem; stable at
$h\lambda = -20$ where RK4 overflows; the endemic equilibrium is preserved to
$10^{-12}$.

Over the same 1,000 draws, ETDRK4 with 32 steps per month keeps every trajectory finite
and inside the biological region. Its error on monthly log-incidence, against 128 steps
per month, over 99 draws (1 more dies out and is excluded), has median
8.6e-06, 99th percentile 3.0e-03 and maximum 4.3e-03, below 3% of
the observation noise (0.16). The 128-step reference agrees with RK4 at 256 steps per
month to 3e-08 in median (97 draws where that RK4 is stable).
Trajectories and gradients are checked again on posterior draws in Section 10.

## 6. Local identifiability before fitting

The 20 prior draws whose median cases are closest to the data (root mean square error
on the log scale 0.44-0.51; the model
has no latent term here) are used as points where the data are roughly reproduced. At
each, $J = \partial \log m_t / \partial \phi$ in the sampler coordinates gives the
Fisher information $J^\top J / \sigma^2$ ($\sigma = 0.16$), and adding the prior
precision gives a Laplace approximation of the posterior. The expected contraction
$1 - \mathrm{var}_{\text{post}} / \mathrm{var}_{\text{prior}}$, median over the
20 points (range in brackets):

| $\log\alpha$ | $\log R_{\text{ref}}$ | $\log g$ | $\log r$ | $\log D$ | $\beta$ | $\operatorname{logit}\rho$ | $\log d$ | $\log\tau$ |
|---|---|---|---|---|---|---|---|---|
| 0.05 [0.00, 0.12] | 0.95 [0.87, 0.98] | 0.49 [0.23, 0.74] | 0.48 [0.23, 0.83] | 0.01 [0.00, 0.03] | 0.99 [0.93, 1.00] | 0.83 [0.34, 0.96] | 0.12 [0.03, 0.25] | 0.35 [0.13, 0.90] |

The singular values of $J$ span a factor 3,224 (median
condition number). At the best-fitting point the weakest direction combines
$\log\alpha$ and $\log R_{\text{ref}}$ (loadings 0.86 and
0.48, same sign). So, locally: $\alpha = ac$, the degree-days $D$ (which only enter
through the mean temperature in the fitted version) and the delay $d$ are left to their
priors; $R_{\text{ref}}$, $\beta$ and $\rho$ are expected to be well determined, $g$,
$r$ and $\tau$ half-way, and $R_{\text{ref}}$ is partly traded against $\alpha$.

These are local, Gaussian statements at points that do not fit the data well. They say
which directions carry information near those points, not that the posterior is
unimodal: the seasonal amplitude is not monotone in $R_0$ (`docs/model.md`, Section 7),
so two separate regions could fit. Section 9 lists what was still needed; Section 10
reports it.

## 7. Reproduction numbers when the forcing is not periodic

With observed rainfall the system is not periodic, and Bacaër's $R_0$ is not defined
for it. Three quantities are kept apart:

- **climatological $R_0$**: Bacaër's $R_0$ of the periodic system obtained by repeating
  the mean seasonal cycle of the covariates (`forced.climatological_r0`). Rainfall $z$
  is constant within each month, but $H$, hence the emergence
  $\lambda e^{\beta H(t)}$, varies continuously; the periodic $H(t)$ and $M(t)$ are
  obtained by repeating the climatological year with RK4 (2,920 steps per year) until
  it repeats, and a test checks them against the fitted ETDRK4 model at every month
  start (`tests/test_forced.py`). This is
  the threshold quantity reported for a district: it answers "would infection persist
  under the average climate?";
- **instantaneous $R(t)$**: the constant-coefficient $R_0$ evaluated with the current
  $M(t)$ and temperature (`forced.instantaneous_r0`). It is descriptive only: values
  above or below 1 in a given month say nothing about persistence;
- **effective reproduction number** at frozen coefficients, one-generation scale:

  ```math
  R_{\text{eff}}(t) = R_{\text{inst}}(t)\, \sqrt{(1 - x(t))\, \frac{S(t)}{M(t)}} ,
  ```

  since the human-to-mosquito half of the cycle only reaches susceptible mosquitoes
  and the mosquito-to-human half only uninfected humans (`forced.effective_r`). It
  equals 1 exactly at the endemic equilibrium, which the tests check. It describes the
  current state of transmission, not the potential for it.

## 8. Prior predictive check

1,000 draws from the priors, simulated with the observed rainfall of Ntcheu and the
incubation period at the mean temperature (the fitted version, Section 10), with
Student-$t$ noise; the first month is dropped (Section 2)
(`figures/prior_predictive.png`, `results/prior_predictive.json`):

- monthly cases per 1,000: prior 95% interval [2.26, 168.3], median 30.5;
  observed range [8.7, 77.4]. Every observed month lies inside the
  prior 95% band, which is wide but not absurd;
- seasonal peak-to-trough ratio of incidence (mean monthly profile): prior 90% interval
  [1.10, 5.82], median 1.31. With a seasonal incubation period (earlier version) the
  median was 6.6: most of the prior seasonality came from temperature;
- induced prior on the climatological $R_0$ (one-generation scale, 200 draws): median
  6.1, 90% interval [1.69, 25.34]; 0.5% below 1.
  The constant-input value gives [1.59, 23.04], close but not equal.

A small fraction of draws with $\nu$ close to 1 produce extreme values; this is the
Student-$t$ prior on $\nu$ doing what it allows, and one reason to compare it with the
contaminated log-normal.

## 9. What these checks do not establish

Before any conclusion is drawn from the posterior, in particular about the probability
that $R_0$ falls below 1 under an intervention, the following were required. Section 10
reports each.

- **gradients**: NUTS follows the gradient of the log-posterior obtained by automatic
  differentiation through ETDRK4. Accurate trajectories do not guarantee accurate
  gradients, so the gradients with 32 steps are compared with those with 128 steps and
  with finite differences, on posterior draws;
- **identifiability with the latent process**: the analysis of Section 6 has no latent
  term. A latent term on emergence can absorb part of the seasonal and interannual
  signal that informs $R_{\text{ref}}$, so contraction is measured again on the posterior;
- **multimodality**: simulation-based calibration checks that the inference procedure
  is calibrated on data simulated from the model; it neither proves identifiability nor
  rules out several modes. Chains are therefore started from dispersed points, and
  profiles are computed for $R_{\text{ref}}$, $\rho$ and $r$;
- **prior sensitivity**: the prior on $R_{\text{ref}}$ spans two orders of magnitude;
  posterior conclusions about the threshold are re-examined under alternative priors.

## 10. Fit for Ntcheu

**Model.** The model of Sections 1-2 with two latent components (`src/malaria/fit.py`):

- interannual: a yearly level $u(t)$ of log emergence, a first-order random walk over 19
  knots (one per year, at mid-year), $u_k = u_{k-1} + \sigma_{\text{year}}\,\epsilon_k$,
  centred and interpolated linearly between months, so that $R_{\text{ref}}$ refers to
  the average level;
- monthly: the log residuals $e_t = \log y_t - \log m_t$ follow an AR(1) with
  Student-$t$ innovations, $e_t = \phi\, e_{t-1} + \sigma\, \varepsilon_t$,
  integrated analytically in the likelihood. A month whose predecessor is not observed
  (the first month, and the first month after the excluded 2013-2014) gets a Student-$t$
  with the stationary scale $\sigma/\sqrt{1-\phi^2}$. This is an approximation: with
  Student innovations the stationary law of an AR(1) is not a Student-$t$. The simulator used for calibration (`scripts/08_sbc.py`) starts the
  series with the same approximation, then runs the AR(1) through 2013-2014, so the
  two differ only in the month after the gap, which the model treats as a fresh start;
  the dependence it ignores there is $\phi^{25}$, below $2 \times 10^{-3}$ over the
  90% posterior interval of $\phi$.

Priors added to Section 4: $\sigma_{\text{year}}, \sigma \sim$ half-normal(0.3),
$\phi \sim \mathcal U(-1, 1)$, $\epsilon_k \sim \mathcal N(0, 1)$. The 24 provider-adjusted
months of 2013-2014 are left out of the likelihood, and the first month has no delayed
value (Section 2): 203 of the 228 months are fitted.

**Three changes made while fitting.**

1. A monthly AR(1) on log emergence, inside the dynamics, made NUTS reach its tree-depth
   limit (255 leapfrog steps) at every iteration in pilot chains, about 3 hours per chain.
   The monthly term was moved to the observation scale and the dynamics keep only the
   yearly level. Consequence: month-to-month deviations are not propagated through
   transmission.
2. With the seasonal incubation period of Section 1 ($D = 111$), the incubation period at
   Ntcheu goes from 10 days in November (27.2 °C) to 57 days in July (17.9 °C). In
   pilot chains the posterior put the mosquito death rate $g$ at 0.027-0.037 per day,
   below the 95% prior range [0.06, 0.43]: the model needs very long-lived mosquitoes to
   keep transmission going through the cool months. Given this conflict with field
   estimates, and the known weakness of the degree-day model below 20 °C, the fitted
   version keeps the incubation period at the mean temperature, 22.5 °C (17 days at
   $D = 111$). The seasonal version remains in `scripts/05_fit_chain.py` (variant
   `degree_days`) and is not reported.
3. A diagonal mass matrix needed about 64 leapfrog steps per iteration in pilots; a dense
   one needs 16 (below).

**Sampler and convergence** (`scripts/05_fit_chain.py`, `scripts/06_diagnose.py`,
`results/fit_ntcheu_main.json`). NUTS in NumPyro with a dense mass matrix, target
acceptance 0.85, maximum tree depth 8, 4 chains of 1,000 warm-up and 1,000 kept draws,
each started from a draw of the prior. No divergent transition; E-BFMI 0.81-0.89; mean
16.4 leapfrog steps per iteration; 22-24 minutes per chain. Over the 13 global
parameters the largest $\hat R$ is 1.003, the smallest bulk and tail ESS are 1,523 and
1,715; over the 19 yearly innovations, $\hat R \le 1.002$ and bulk ESS $\ge$ 4,659
(`figures/fit_ntcheu_main_traces.png`, with rank histograms per chain).

**Accuracy at posterior draws** (20 draws). Monthly log median cases with 32 against
128 steps per month: largest difference 1.7e-04 (median 6.9e-05), 0.1% of the fitted
noise scale $\sigma = 0.22$. Gradient of the log-posterior, 32 against 128 steps:
relative difference 6.8e-04 in median, 1.9e-03 at most. Automatic differentiation
against central finite differences ($h = 10^{-5}$): 5.1e-08 in median, 9.0e-08 at most.

**Posterior.** Medians and 90% intervals (5%, 95%); contraction is
$1 - \mathrm{var}_{\text{post}} / \mathrm{var}_{\text{prior}}$ in the sampler coordinate.

| parameter | prior (5%, 50%, 95%) | posterior (5%, 50%, 95%) | contraction |
|---|---|---|---|
| $R_{\text{ref}}$ | 2.5, 30, 354 | 3.2, 5.2, 11.1 | 0.94 |
| $g$ (per day) | 0.070, 0.16, 0.36 | 0.052, 0.089, 0.17 | 0.47 |
| $1/r$ (days) | 76, 160, 336 | 100, 177, 313 | 0.37 |
| $\tau$ (days) | 5.2, 14, 38 | 12, 27, 47 | 0.49 |
| $\beta$ | -0.32, 0.5, 1.32 | 0.47, 0.60, 0.75 | 0.97 |
| $\rho$ | 0.047, 0.20, 0.58 | 0.17, 0.27, 0.43 | 0.82 |
| $\alpha = ac$ (per day) | 0.036, 0.099, 0.27 | 0.033, 0.089, 0.24 | 0.02 |
| $D$ (degree-days) | 86, 111, 136 | 89, 113, 138 | 0.02 |
| $d$ (days) | 9.1, 14, 18.9 | 10.5, 14.9, 19.5 | 0.16 |
| $\sigma_{\text{year}}$ | | 0.16, 0.28, 0.47 | |
| $\sigma$ | | 0.19, 0.22, 0.25 | |
| $\phi$ | | 0.56, 0.67, 0.77 | |
| $\nu$ | | 5.9, 12.1, 33.1 | |

The contractions are close to those expected before fitting without a latent term
(Section 6: 0.95, 0.49, 0.48, 0.35, 0.99, 0.83, 0.05, 0.01, 0.12 in the same order), so
the latent components did not take away the information on $R_{\text{ref}}$, $\beta$
or $\rho$. $\alpha$, $D$ and $d$ stay at their priors. The posterior correlation of
$\log R_{\text{ref}}$ with $\log\alpha$ is 0.55, with $\operatorname{logit}\rho$ 0.31.

**Posterior predictive check** (400 replicates with AR(1) Student noise,
`figures/fit_ntcheu_main_ppc.png`). The 95% predictive intervals cover 97.5% of the
fitted months and 94.7% of all months, including the 24 adjusted ones. Posterior
predictive p-values: seasonal peak-to-trough ratio 0.55, lag-1 autocorrelation 0.68,
lowest month 0.08, highest month 0.98. The replicates' highest month exceeds the
observed one in 98% of cases (observed maximum 10.57 on the log scale, replicates
[10.62, 11.41] at 90%): the fitted upper tail is too heavy, and the low troughs of the
later years are at the edge of what the model produces. The share of large monthly
drops is 0 in the data and in nearly all replicates, so it carries no information here.

**Climatological $R_0$** (Section 7), on 800 posterior draws: median 2.42, 90% interval
[1.86, 3.56]; none of the 800 posterior draws gives a climatological $R_0$ below 1.
Across draws, $\log R_0$ has correlation 0.998 with
$\log R_{\text{ref}}$: whether $R_0$ is above 1 is a question about $R_{\text{ref}}$.

**Profiles** (`scripts/09_sensitivity.py`, `results/sensitivity_ntcheu.json`,
`figures/sensitivity_ntcheu.png`). For each value of one coordinate, the log posterior
density on the sampler's unconstrained scale is maximised over the 31 others (yearly
innovations included), with L-BFGS from a warm start along the grid and from a random
posterior draw, and the prior on the profiled coordinate is removed; the higher of the
two maxima is kept. For $R_{\text{ref}}$ and $\rho$ the two starts agree to 0.001
wherever the profile is within 5 of its maximum. For $1/r$ they differ by 2.0 to 28 at
three points of the ridge described below (7, 33 and 43 days): there one start stopped
early, and the profile may be underestimated, which can only make the ridge flatter.

- $R_{\text{ref}}$: one maximum, at $R_{\text{ref}} \approx 3.9$; the profile is above
  $-1.92$ for $R_{\text{ref}} \in [3.0, 6.6]$ (grid step 0.26 on the log scale) and is
  9.8 below its maximum at $R_{\text{ref}} = 1.35$, the lowest grid value.
- $\rho$: one maximum, near $\rho = 0.18$; above $-1.92$ for $\rho \in [0.18, 0.38]$
  (grid step 0.5 on the logit scale).
- $1/r$: **two maxima**, at about 90 days and about 12 days, the second 0.57 lower,
  and the profile stays above $-1.92$ from 7 to 190 days. Along this ridge $\rho$ falls
  with $1/r$ ($\operatorname{logit}\rho$ goes from $-1.6$ to $-3.7$ when $\log(1/r)$
  goes from 4.5 to 2.5): the data fix the product of reporting and recovery rate, as
  expected from Section 3 (at equilibrium cases scale with $\rho\, r\, x$). Infections
  lasting 7-20 days contradict the malariatherapy and cohort data behind the prior,
  which puts $1/r = 12$ days 5.7 prior standard deviations from its centre; the
  posterior still visits the ridge: 29 of 4,000 draws have $1/r \lt 67$ days, 25 of them
  in one chain, the excursion visible in the trace plot. Along the ridge $R_{\text{ref}}$
  barely moves: 3.3 at 12 days, 3.4 at 90 days, 7.0 at 403 days.

A maximum of a profile is not necessarily a mode of the posterior, and good $\hat R$
and ESS do not exclude a region that the chains rarely visit. Two more NUTS chains
(same settings) were therefore started at the profile maximum for $1/r = 12$ days
(`scripts/10_targeted_chains.py`, `results/targeted_chains_ntcheu.json`). Both left
the region within 4 warm-up iterations ($1/r$ above 67 days, the 2.5% prior quantile)
and returned only rarely: 0.2% and 0.3% of their kept draws have $1/r \lt 67$ days,
against 0.7% in the main fit. Their posteriors match the main fit: median $1/r$ 180 and 181
days (main fit 177), median $R_{\text{ref}}$ 5.39 and 5.35 (main fit 5.21), median
$\rho$ 0.27 (0.27), no divergent transition. With the prior on $1/r$, the short-infection region is a thin
extension of the main mode, not a separate mode.

So the duration of infection and the reporting fraction are only identified jointly,
and separately only through the prior on $1/r$; the conclusion on $R_{\text{ref}}$
does not depend on which part of the ridge holds.

**Prior sensitivity for $R_{\text{ref}}$.** The posterior draws are reweighted by the
ratio of an alternative prior on $\log R_{\text{ref}}$ to the baseline one, with Pareto
smoothing (PSIS; Vehtari et al. 2024); a Pareto $\hat k$ below 0.7 means the reweighted
estimates are reliable.

| prior on $\log R_{\text{ref}}$ | $\hat k$ | $R_{\text{ref}}$ (5%, 50%, 95%) | climatological $R_0$ (5%, 50%, 95%) |
|---|---|---|---|
| $\mathcal N(\log 30, 1.5)$ (baseline) | | 3.2, 5.3, 11.1 | 1.86, 2.42, 3.56 |
| $\mathcal N(\log 30, 3)$ | -0.03 | 3.1, 5.0, 10.1 | 1.82, 2.34, 3.34 |
| $\mathcal N(\log 3, 1.5)$ | -0.04 | 3.0, 4.7, 9.0 | 1.79, 2.26, 3.19 |
| $\mathcal N(\log 300, 1.5)$ | 0.34 | 3.5, 6.3, 15.1 | 1.95, 2.65, 4.16 |
| uniform on $[\log 1, \log 1000]$ | 0.00 | 3.0, 4.8, 9.9 | 1.81, 2.30, 3.31 |

Under each prior no reweighted draw has $R_0 \lt 1$. A prior centred at 3, ten times
lower than the baseline, moves the median of $R_0$ by 7%.

**Adaptive Metropolis against NUTS** (`src/malaria/mh.py`, `scripts/07_mh.py`,
`results/mh.json`). The adaptive Metropolis of Haario et al. (2001), written by hand:
Gaussian random-walk proposals with the running covariance of the chain scaled by
$2.38^2/d$, $d = 32$, adaptation from iteration 5,000; 2 chains of 100,000 iterations
from prior draws, second half kept and thinned by 10. Acceptance 11-12%; $\hat R \le 1.010$.
Effective sample size per second on six parameters:

| | $\log R_{\text{ref}}$ | $\log g$ | $\log(1/r)$ | $\operatorname{logit}\rho$ | $\log\tau$ | $\sigma$ |
|---|---|---|---|---|---|---|
| NUTS | 0.43 | 0.50 | 0.28 | 0.29 | 0.42 | 0.71 |
| adaptive Metropolis | 0.29 | 0.20 | 0.30 | 0.29 | 0.18 | 0.25 |

Per iteration NUTS is two to three orders of magnitude more efficient (bulk ESS
0.38-0.96 per kept draw, against 0.0015-0.0025 per iteration over all 200,000
iterations), but an iteration costs about 16 gradient evaluations against one density
evaluation. Per second the two are equal along the
$(r, \rho)$ ridge and NUTS is 1.5-3 times faster elsewhere. Timings come from a shared
two-core machine and are indicative. The random-walk proposal scale falls as $1/d$, so
this parity will not hold for the hierarchical model over 27 districts.

**Simulation-based calibration** (Talts et al. 2018; `scripts/08_sbc.py`,
`results/sbc_ntcheu.json`, `figures/sbc_ntcheu.png`). Each replicate draws parameters
from the prior, simulates monthly cases with the full model (AR(1) Student-$t$
residuals), refits with one NUTS chain (400 warm-up and 400 kept draws, thinned to
100), and records the rank of the true value. One replicate takes about 30 minutes on
this machine; **9 replicates** were run (none died out; one had 5 divergent
transitions). That is far too few to test uniformity: it can only reveal gross
miscalibration.

- Kolmogorov-Smirnov p-values for uniform ranks, over 9 parameters: 0.018 for
  $\operatorname{logit}\rho$, 0.058 for $\log g$, 0.11 for $\log(1/r)$, 0.36 to 0.99
  for the others. The smallest is not significant after correcting for 9 tests
  (Bonferroni threshold 0.0056).
- 90% posterior intervals contain the true value in 76 of 81 cases. This is
  descriptive only: the 9 intervals of one replicate are not independent, so no
  binomial interval is attached.
- The ranks of $\operatorname{logit}\rho$ are all at most 51 of 100, and those of
  $\log(1/r)$ at most 67: in these replicates the posterior tends to lie above the
  true $\rho$ and $1/r$ together, which is the direction of the ridge described above.
  With 9 replicates this is a warning, not a finding; settling it needs on the order
  of a hundred replicates, about two days of computing at the present cost.

**What the fit establishes, and what it does not.** Under this model and average
climate, transmission in Ntcheu is above the threshold: $R_0$ is about 2.4 (one-generation
scale), robust to the prior on $R_{\text{ref}}$ and to the $(r, \rho)$ ridge. This is
conditional on the model structure: no acquired immunity, no superinfection, a constant
incubation period, rainfall as the only seasonal driver. These structural choices are
not covered by any of the checks above. $\alpha$, $D$ and $d$ are not learned from the
data; $1/r$ and $\rho$ only jointly, and the few calibration replicates suggest, without
establishing it, that the posterior may sit too high along that ridge.

## References

- Bretscher, M. T. et al. (2015). Asymptomatic *Plasmodium falciparum* infections may not
  be shortened by acquired immunity. *Malaria Journal* 14:294.
- Charlwood, J. D. et al. (1995). Density independent feeding success of malaria vectors
  (Diptera: Culicidae) in Tanzania. *Bull. Entomol. Res.* 85:29-35.
- Charlwood, J. D. et al. (2023). Time series analysis of survival and oviposition cycle
  duration of *Anopheles funestus* (Giles) in Mozambique. *PeerJ* 11:e15230.
- CDC. Malaria: biology. https://www.cdc.gov/malaria/about/biology/
- Chitnis, N., Hyman, J. M. and Cushing, J. M. (2008). Determining important parameters in
  the spread of malaria through the sensitivity analysis of a mathematical model.
  *Bull. Math. Biol.* 70:1272-1296.
- Cox, S. M. and Matthews, P. C. (2002). Exponential time differencing for stiff systems.
  *J. Comput. Phys.* 176:430-455.
- Detinova, T. S. (1962). *Age-grouping methods in Diptera of medical importance*. WHO.
- Haario, H., Saksman, E. and Tamminen, J. (2001). An adaptive Metropolis algorithm.
  *Bernoulli* 7:223-242.
- Henry, J. M., Carter, A. and Smith, D. L. (2022). Infection age as a predictor of
  epidemiological metrics for malaria. *Malaria Journal* 21:117.
- Juárez, M. A. and Steel, M. F. J. (2010). Model-based clustering of non-Gaussian
  panel data based on skew-t distributions. *J. Bus. Econ. Stat.* 28:52-66.
- Kassam, A.-K. and Trefethen, L. N. (2005). Fourth-order time-stepping for stiff PDEs.
  *SIAM J. Sci. Comput.* 26:1214-1233.
- Matthews, J., Bethel, A. and Osei, G. (2020). An overview of malarial *Anopheles*
  mosquito survival estimates in relation to methodology. *Parasites & Vectors* 13:233.
- Ntabaliba, W. et al. (2023). Life expectancy of *Anopheles funestus* is double that of
  *Anopheles arabiensis* in southeast Tanzania based on mark-release-recapture method.
  *Scientific Reports* 13:15775.
- Ohm, J. R. et al. (2018). Rethinking the extrinsic incubation period of malaria
  parasites. *Parasites & Vectors* 11:178.
- Sama, W., Dietz, K. and Smith, T. (2006). Distribution of survival times of deliberate
  *Plasmodium falciparum* infections in tertiary syphilis patients.
  *Trans. R. Soc. Trop. Med. Hyg.* 100:811-816.
- Smith, D. L., McKenzie, F. E., Snow, R. W. and Hay, S. I. (2007). Revisiting the basic
  reproductive number for malaria and its implications for malaria control.
  *PLoS Biology* 5:e42.
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating
  Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y. and Gabry, J. (2024). Pareto smoothed
  importance sampling. *Journal of Machine Learning Research* 25(72):1-58.
- Waite, J. L. et al. (2019). Exploring the lower thermal limits for development of the
  human malaria parasite, *Plasmodium falciparum*. *Biology Letters* 15:20190275.
