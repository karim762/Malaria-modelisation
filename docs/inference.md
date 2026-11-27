# Inference: model for the data, priors and checks before fitting

This document covers what is fixed before any parameter is fitted: how covariates drive
the model without leaving the biological region, which parameter combinations the data
can identify, the priors and their sources, the numerical integrator over the whole
prior, and what the priors imply (prior predictive check). The district is Ntcheu
(seasonal strength 0.79, 1% of months beyond 4 robust deviations; `results/eda.json`).
Code: `src/malaria/forced.py`, `src/malaria/priors.py`, `src/malaria/inputs.py`,
`scripts/03_prior_predictive.py`, `scripts/04_identifiability.py`.

## 1. Covariates drive emergence, not density

In `docs/model.md` the mosquito density $m(t)$ was prescribed, and the region
$\Omega$ is invariant only if $\dot m \ge -g m$. A density written directly as a
function of rainfall, $m(t) = \bar m \exp(\beta z(t))$, breaks this as soon as rainfall
drops quickly. The model therefore takes rainfall as a driver of *emergence*:

```math
\dot M = \Lambda(t) - g M, \qquad
\Lambda(t) = \bar\Lambda \exp\big(\beta z_{t-\ell} + u_t\big) \ge 0,
```

with $z$ the standardised $\log(1 + \text{rainfall})$ of month $t - \ell$ and $u_t$ a
latent term (zero in this document). Susceptible mosquitoes then satisfy

```math
\dot S = \Lambda(t) - (g + a c\, x)\, S ,
```

so $S = 0$ implies $\dot S = \Lambda \ge 0$: the region is invariant for any non-negative
emergence, with no condition on the covariates. This is also the biological mechanism
(rain creates breeding sites; larvae develop into adults in about 9-12 days in tropical
areas, according to the CDC), and the density now lags rainfall by the adult lifespan instead of following
it instantly.

The incubation period in the mosquito depends on temperature through the degree-day
model of Detinova (1962), $n(T) = D / (T - 16)$ days for *P. falciparum*, reviewed by
Ohm et al. (2018). The model uses the monthly temperature, with $(T - 16)_+$ replaced
by a smooth version so that the likelihood stays differentiable. The degree-day model is
known to be poor below about 20 °C (Waite et al. 2019); $D$ gets a prior rather than a
fixed value, and NASA POWER gives outdoor air temperature on a coarse grid, not the
temperature where mosquitoes rest.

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
sampler: $\log\alpha$, $\log R_{\text{ref}}$, $\log g$, $\log r$, $\log D$, $\beta$,
$\operatorname{logit}\rho$, $\log d$, where $R_{\text{ref}}$ is the Macdonald number at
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
10.2% of them (with 16 steps, in an earlier run: 18.7%). Among the
finite runs, $h$ times the spectral radius of the Jacobian exceeds the RK4 limit 2.785 in
1.9% of draws (99th percentile 3.14), so those runs are
inaccurate even when they stay finite.

The model is therefore integrated with ETDRK4 (Cox and Matthews, 2002). Writing
$\dot u = L u + N(u)$ with $L$ the diagonal
$(-(\tilde Y + r), -(\kappa + g), \dots, -g, -g, 0)$ frozen at the start of each step
and $N = f - Lu$ is an exact rewriting, so the scheme stays fourth order, while the
stiff decays are integrated exactly. Its coefficients are computed as contour means
(Kassam and Trefethen, 2005) to avoid cancellation near zero. Checks
(`tests/test_forced.py`): observed order 4.2 on a non-stiff test problem; stable at
$h\lambda = -20$ where RK4 overflows; the endemic equilibrium is preserved to
$10^{-12}$.

Over the same 1,000 draws, ETDRK4 with 32 steps per month keeps every trajectory finite
and inside the biological region. Its error on monthly log-incidence, against 128 steps
per month, over 99 draws (1 more die out and are excluded), has median
1.4e-05, 99th percentile 3.6e-03 and maximum 6.2e-03, below 4% of
the observation noise (0.16). The 128-step reference agrees with RK4 at 256 steps per
month to 6e-08 in median (97 draws where that RK4 is stable).
The accuracy of trajectories and of gradients will be checked again on the posterior
draws (Section 9).

## 6. Local identifiability before fitting

The 20 prior draws whose median cases are closest to the data (root mean square error
on the log scale 0.51-0.57; the model
has no latent term yet) are used as points where the data are roughly reproduced. At
each, $J = \partial \log m_t / \partial \phi$ in the sampler coordinates gives the
Fisher information $J^\top J / \sigma^2$ ($\sigma = 0.16$), and adding the prior
precision gives a Laplace approximation of the posterior. The expected contraction
$1 - \mathrm{var}_{\text{post}} / \mathrm{var}_{\text{prior}}$, median over the
20 points (range in brackets):

| $\log\alpha$ | $\log R_{\text{ref}}$ | $\log g$ | $\log r$ | $\log D$ | $\beta$ | $\operatorname{logit}\rho$ | $\log d$ |
|---|---|---|---|---|---|---|---|
| 0.09 [0.00, 0.26] | 0.90 [0.77, 0.99] | 0.92 [0.59, 0.98] | 0.53 [0.31, 0.89] | 0.15 [0.02, 0.38] | 0.92 [0.49, 1.00] | 0.88 [0.80, 0.98] | 0.65 [0.09, 0.89] |

The singular values of $J$ span a factor 513 (median
condition number). At the best-fitting point the weakest direction combines
$\log\alpha$ and $\log R_{\text{ref}}$ (loadings 0.77 and
0.63, same sign). So, locally: $\alpha = ac$ is left to its prior, the
degree-days $D$ are only weakly informed, and $R_{\text{ref}}$, $g$, $\beta$ and $\rho$
are expected to be well determined, although $R_{\text{ref}}$ is partly traded against
$\alpha$.

These are local, Gaussian statements at points that do not fit the data well. They say
which directions carry information near those points, not that the posterior is
unimodal: the seasonal amplitude is not monotone in $R_0$ (`docs/model.md`, Section 7),
so two separate regions could fit. Section 9 lists what is still needed.

## 7. Reproduction numbers when the forcing is not periodic

With observed rainfall the system is not periodic, and Bacaër's $R_0$ is not defined
for it. Three quantities are kept apart:

- **climatological $R_0$**: Bacaër's $R_0$ of the periodic system obtained by repeating
  the mean seasonal cycle of the covariates (`forced.climatological_r0`). With monthly
  piecewise-constant emergence the periodic solution $M(t)$ is computed exactly. This is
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

1,000 draws from the priors, simulated with the observed rainfall and temperature of
Ntcheu (rainfall lagged by one month), with Student-$t$ noise; the first month is
dropped (Section 2) (`figures/prior_predictive.png`, `results/prior_predictive.json`):

- monthly cases per 1,000: prior 95% interval [1.13, 184.6], median 27.71;
  observed range [8.7, 77.4]. Every observed month lies inside the
  prior 95% band, which is wide but not absurd;
- seasonal peak-to-trough ratio of incidence: prior 90% interval
  [1.63, 44.87], median 6.61;
- induced prior on the climatological $R_0$ (one-generation scale, 200 draws): median
  6.3, 90% interval [1.68, 25.37]; 0.5% below 1.
  The constant-input value gives [1.59, 23.04], close but not equal.

A small fraction of draws with $\nu$ close to 1 produce extreme values; this is the
Student-$t$ prior on $\nu$ doing what it allows, and one reason to compare it with the
contaminated log-normal.

## 9. What these checks do not establish

Before any conclusion is drawn from the posterior, in particular about the probability
that $R_0$ falls below 1 under an intervention, the following are still required and are
done in the fitting step:

- **gradients**: NUTS follows the gradient of the log-posterior obtained by automatic
  differentiation through ETDRK4. Accurate trajectories do not guarantee accurate
  gradients, so the gradients with 32 steps are compared with those with 128 steps and
  with finite differences, over prior and posterior draws;
- **identifiability with the latent process**: the analysis of Section 6 has no latent
  term. An AR(1) term on emergence can absorb part of the seasonal and interannual
  signal that currently informs $R_{\text{ref}}$, so the analysis is repeated with it;
- **multimodality**: simulation-based calibration checks that the inference procedure
  is calibrated on data simulated from the model; it neither proves identifiability nor
  rules out several modes. Chains are therefore started from dispersed points, and
  profile likelihoods are computed for $R_{\text{ref}}$ and $\rho$;
- **prior sensitivity**: the prior on $R_{\text{ref}}$ spans two orders of magnitude;
  posterior conclusions about the threshold are re-examined under alternative priors.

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
- Waite, J. L. et al. (2019). Exploring the lower thermal limits for development of the
  human malaria parasite, *Plasmodium falciparum*. *Biology Letters* 15:20190275.
