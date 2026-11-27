# The transmission model

Time is measured in days. Code: `src/malaria/model.py`, `src/malaria/periodic.py`,
`src/malaria/integrate.py`; numbers below come from `results/model.json`
(`scripts/02_model.py`).

## 1. Equations

The Ross-Macdonald model with an incubation period in the mosquito, written per
human. The extrinsic incubation period (EIP) has an Erlang distribution with mean
$n$ and $k$ stages (linear chain), so that a fraction of mosquitoes die before
becoming infectious.

| symbol | meaning |
|---|---|
| $x$ | fraction of humans infected |
| $E_1,\dots,E_k$ | infected, not yet infectious mosquitoes per human |
| $Y$ | infectious mosquitoes per human |
| $m(t)$ | mosquitoes per human; $S = m - \sum_i E_i - Y$ are susceptible |
| $a$ | bites on humans per mosquito per day |
| $b$, $c$ | transmission probability per bite, mosquito to human and human to mosquito |
| $g$ | mosquito death rate; $1/g$ is the mean mosquito lifespan |
| $r$ | human recovery rate |
| $\kappa = k/n$ | rate of progression through each incubation stage |

```math
\begin{aligned}
\dot x &= a b\, Y (1 - x) - r x, \\
\dot E_1 &= a c\, x\, S - (\kappa + g) E_1, \\
\dot E_i &= \kappa E_{i-1} - (\kappa + g) E_i, \qquad i = 2, \dots, k, \\
\dot Y &= \kappa E_k - g Y, \\
\dot W &= a b\, Y (1 - x).
\end{aligned}
```

$W$ counts new human infections per human; its increments over a month give the
model incidence that is compared with the case counts (Section 6). The code uses
$k = 4$ (coefficient of variation of the EIP $1/\sqrt{k} = 0.5$).

## 2. Well-posedness and invariant region

The right-hand side is polynomial in the state and continuous in $t$, hence locally
Lipschitz: solutions exist and are unique. Adding the mosquito equations, the
$\kappa$ terms telescope and

```math
\frac{d}{dt}\Big(\sum_i E_i + Y\Big) = a c\, x\, S - g\Big(\sum_i E_i + Y\Big),
\qquad
\dot S = \big(\dot m + g m\big) - (a c\, x + g)\, S .
```

**Proposition.** If $m > 0$ is $C^1$ with $\dot m \ge -g\, m$, the set
$\Omega(t) = \{0 \le x \le 1,\ E_i \ge 0,\ Y \ge 0,\ S \ge 0\}$ is forward invariant.

*Proof.* On each face the vector field points inwards: at $x = 0$, $\dot x = abY \ge 0$;
at $x = 1$, $\dot x = -r < 0$; at $E_1 = 0$, $\dot E_1 = acxS \ge 0$; at $E_i = 0$,
$\dot E_i = \kappa E_{i-1} \ge 0$; at $Y = 0$, $\dot Y = \kappa E_k \ge 0$; at $S = 0$,
$\dot S = \dot m + g m \ge 0$. $\square$

The condition $\dot m \ge -g m$ says that mosquitoes cannot disappear faster than they
die, i.e. emergence is non-negative. For the seasonal form of Section 5,
$\dot m / m = -A\omega \sin(\cdot) \ge -A\omega$ with $\omega = 2\pi/365$, so the
condition holds whenever $A \le g/\omega$ ($A \le 5.8$ for $g = 0.1$).

## 3. Basic reproduction number for constant $m$

The infected compartments are $(x, E_1, \dots, E_k, Y)$. At the disease-free state
$S = m$, and the linearisation splits into new infections $F$ and transitions $V$
(van den Driessche and Watmough, 2002):

```math
F = \begin{pmatrix} 0 & 0 & \cdots & 0 & ab \\ acm & 0 & \cdots & 0 & 0 \\
0 & & & & 0 \\ \vdots & & & & \vdots \\ 0 & \cdots & & & 0 \end{pmatrix},
\qquad
V = \begin{pmatrix} r & & & & \\ & \kappa+g & & & \\ & -\kappa & \ddots & & \\
& & \ddots & \kappa+g & \\ & & & -\kappa & g \end{pmatrix}.
```

$(V^{-1})_{ij}$ is the expected time spent in compartment $i$ by an individual entering
$j$. An infected human stays infected for $1/r$ days. A mosquito entering $E_1$ passes
each stage with probability $\kappa/(\kappa + g)$, so it reaches $Y$ with probability

```math
P_k = \Big(\frac{\kappa}{\kappa + g}\Big)^k \xrightarrow[k \to \infty]{} e^{-g n},
```

and is then infectious for $1/g$ days. The next-generation matrix $K = F V^{-1}$ has
only two non-zero blocks (human to mosquito, mosquito to human), and

```math
R_0 = \rho(K) = \sqrt{\underbrace{\frac{a c\, m}{r}}_{\text{mosquitoes infected per human}}
\cdot \underbrace{P_k \frac{a b}{g}}_{\text{humans infected per infected mosquito}}}.
```

The classical Macdonald number counts the whole cycle human → mosquito → human:

```math
R_M = R_0^2 = \frac{m\, a^2\, b\, c\, P_k}{r\, g}.
```

Both have the threshold 1, but the values differ: figures such as "$R_0 > 100$ in
high-transmission areas" are on the $R_M$ scale. The code returns $R_0$ (one
generation, `r0_ngm`) and $R_M$ (`r0_macdonald`), and the periodic number of
Section 5 is on the one-generation scale.

## 4. Endemic equilibrium

At equilibrium the mosquito chain gives, with inflow $\varphi = acxS$,
$E_i = \varphi \kappa^{i-1} / (\kappa+g)^i$ and $Y = \varphi P_k / g$; summing,
$\sum_i E_i + Y = \varphi / g$, hence $S = m / (1 + acx/g)$. Substituting $Y$ in
$\dot x = 0$ and dividing by $r g$:

```math
x^* = \frac{R_M - 1}{R_M + ac/g}, \qquad
Y^* = \frac{P_k\, a c\, x^*\, m}{g + a c\, x^*}.
```

$x^* \in (0, 1)$ if and only if $R_M > 1$; otherwise the only equilibrium in $\Omega$
is the disease-free one. The test suite checks that this point annihilates the
right-hand side to $10^{-14}$.

## 5. Seasonal forcing and the periodic threshold

Mosquito density follows the rains. Before covariates are introduced it is written as

```math
m(t) = \bar m \exp\!\big(A \cos(\omega (t - t_{\text{peak}}))\big), \qquad \omega = 2\pi/365 .
```

The linearised system $\dot X = (F(t) - V)X$ is then 365-periodic, and the constant-
coefficient $R_0$ no longer decides extinction. Bacaër and Guernaoui (2006) define
$R_0$ as the spectral radius of the next-generation operator on periodic functions,

```math
(\mathcal L \phi)(t) = \int_0^\infty U(t, t - s)\, F(t - s)\, \phi(t - s)\, ds ,
```

where $U$ is the evolution operator of $\dot X = -VX$. Wang and Zhao
(2008, Theorems 2.1 and 2.2) proved that the disease-free state is locally asymptotically stable if $R_0 < 1$ and unstable if
$R_0 > 1$, and that $R_0$ is the unique $R > 0$ such that the monodromy matrix of
$\dot X = (F(t)/R - V)X$ over one year has spectral radius 1, which gives a way to
compute it (see also Bacaër, 2007). `periodic.periodic_r0` computes the monodromy
with RK4 and solves for $R$ by bisection on $\log R$ (the spectral radius decreases in
$R$).

Checks: with constant $m$ it returns the spectral radius of $K$ to $10^{-6}$; for the
scalar equation $\dot X = (\beta(t) - \gamma)X$ it returns $\bar\beta / \gamma$, the
known answer.

**Which average?** With $\bar m$ fixed, three numbers can be called "$R_0$":

| amplitude $A$ | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| periodic $R_0$ (Bacaër) | 1.424 | 1.462 | 1.577 | 1.772 | 2.056 |
| $R_0$ at the arithmetic mean of $m$ | 1.424 | 1.468 | 1.602 | 1.827 | 2.150 |
| $R_0$ at $\bar m$ (geometric mean) | 1.424 | 1.424 | 1.424 | 1.424 | 1.424 |

Only the first is a threshold. With $A = 1.5$ and $\bar m$ chosen so that the periodic
$R_0$ is 0.99, the $R_0$ of the averaged density is 1.02, yet the nonlinear model
started at $x = 10^{-3}$ declines to $1.6 \times 10^{-4}$ after 60 years; with periodic
$R_0 = 1.01$ (averaged: 1.04) it grows to $4.3 \times 10^{-3}$
(`figures/model_threshold.png`). Here the arithmetic average overstates the threshold
quantity and the geometric average understates it, by amounts that grow with the
amplitude.

## 6. Incidence and observations

Monthly new infections per human are $I = W(t_{\text{end}}) - W(t_{\text{start}})$ over
each calendar month, and the expected count in district $d$ is

```math
\mu_{d,t} = \rho_d\, N_{d,t}\, I_{d,t},
```

with $N$ the census-based population and $\rho_d$ the product of the clinical fraction,
care seeking, testing, reporting, and any cross-district catchment. $\rho_d$ is a scale
factor: it is confounded with the absolute level of transmission, which is why the
inference relies on dynamics (timing and relative amplitude), not on levels alone.

Limits of the structure, to keep in mind when reading $R_0$: no acquired immunity and no
superinfection (an infected human cannot be reinfected; the Garki model of Dietz et
al., 1974, relaxes both), no
treatment compartment, homogeneous mixing within a district, and $m(t)$ treated as an
input rather than as a mosquito population model.

## 7. A consequence: seasonality grows as transmission falls

Under the same forcing ($A = 1$, so $m$ varies by a factor $e^{2} = 7.4$ over the year),
the peak-to-trough ratio of monthly incidence at the periodic steady state is
(`figures/model_seasonal_amplitude.png`):

| periodic $R_0$ | 1.0 | 1.2 | 1.4 | 1.7 | 2.1 | 2.5 | 3.0 | 4.4 | 6.4 | 11.1 |
|---|---|---|---|---|---|---|---|---|---|---|
| peak / trough | 6.3 | 6.7 | 6.9 | 6.6 | 5.9 | 5.1 | 4.1 | 2.7 | 1.9 | 1.3 |
| mean prevalence | 0.00 | 0.15 | 0.30 | 0.44 | 0.56 | 0.66 | 0.73 | 0.84 | 0.92 | 0.97 |

At high transmission most humans are already infected, new infections are limited by
the factor $1 - x$ and the incidence barely follows $m(t)$; close to the threshold it
follows $m(t)$ almost proportionally. Above $R_0 \approx 1.5$, lower transmission
therefore means a sharper season, which is the direction observed in the data between
2005-2011 and 2017-2023 (`results/eda.json`). This is a prediction of the model
structure, not yet evidence: the saturation is strong in a model without immunity, and a
change of data source in 2018 could produce a similar pattern.

## 8. Numerical method

Fixed-step Euler, Heun (RK2) and classical RK4 are implemented with `jax.lax.scan`, so
that the solution can be differentiated by the sampler. Global errors after two years
against a DOP853 reference (relative tolerance $10^{-13}$), for $A = 1$,
$\bar m = 0.2$ (`figures/model_convergence.png`):

| step (days) | 2 | 1 | 0.5 | 0.25 | observed order |
|---|---|---|---|---|---|
| Euler | 3.5e-3 | 1.7e-3 | 8.6e-4 | 4.3e-4 | 1.00 |
| Heun | 2.2e-5 | 5.4e-6 | 1.4e-6 | 3.4e-7 | 2.00 |
| RK4 | 8.5e-7 | 3.8e-8 | 2.0e-9 | 1.2e-10 | 4.08 (last pair) |

Along the trajectory the Jacobian has one zero eigenvalue (the cumulative counter $W$)
and eigenvalues with negative real part, some complex (imaginary parts up to 0.15 per
day); the one of largest modulus is real, $-0.64$ per day. Requiring
$|R(h\lambda)| \le 1$ for every eigenvalue, with $R$ the stability function of each
method, gives $h \le 3.1$ days for Euler and Heun and $h \le 4.35$ days for RK4. In
the runs, Euler and Heun diverge at $h = 4$; RK4 is already inaccurate there (error
$10^{-2}$) and diverges at $h = 8$. A monthly step is therefore not an option.

For the inference the model is advanced month by month with 16 RK4 steps per calendar
month ($h \approx 1.9$ days). The maximum error on monthly log-incidence is then
$2 \times 10^{-6}$ (8 steps: $3.2 \times 10^{-3}$), against an observation noise of
about 0.16 on the log scale (`results/eda.json`), and the step stays well inside the
stability interval when the sampler explores shorter incubation periods or higher
mosquito mortality.

## References

- Macdonald, G. (1957). *The Epidemiology and Control of Malaria*. Oxford University Press.
- Dietz, K., Molineaux, L. and Thomas, A. (1974). A malaria model tested in the African
  savannah. *Bull. World Health Organ.* 50:347-357.
- Smith, D. L. and McKenzie, F. E. (2004). Statics and dynamics of malaria infection in
  *Anopheles* mosquitoes. *Malaria Journal* 3:13.
- Diekmann, O., Heesterbeek, J. A. P. and Metz, J. A. J. (1990). On the definition and the
  computation of the basic reproduction ratio $R_0$. *J. Math. Biol.* 28:365-382.
- van den Driessche, P. and Watmough, J. (2002). Reproduction numbers and sub-threshold
  endemic equilibria for compartmental models of disease transmission.
  *Math. Biosci.* 180:29-48.
- Bacaër, N. and Guernaoui, S. (2006). The epidemic threshold of vector-borne diseases
  with seasonality. *J. Math. Biol.* 53:421-436.
- Bacaër, N. (2007). Approximation of the basic reproduction number $R_0$ for
  vector-borne diseases with a periodic vector population. *Bull. Math. Biol.*
  69:1067-1091.
- Wang, W. and Zhao, X.-Q. (2008). Threshold dynamics for compartmental epidemic models
  in periodic environments. *J. Dyn. Diff. Equat.* 20:699-717.
- Hairer, E., Nørsett, S. P. and Wanner, G. (1993). *Solving Ordinary Differential
  Equations I*. Springer.
