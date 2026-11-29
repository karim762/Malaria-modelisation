# Hierarchical model over the 27 districts

The single-district model of `docs/inference.md` (Sections 1-2 and 10) is fitted jointly
to all 27 districts. Code: `src/malaria/hier.py`; checks: `scripts/11_hier_prior_predictive.py`,
`scripts/13_hier_benchmark.py`; fitting: `scripts/12_fit_hier.py`,
`scripts/14_throughput.py`, `scripts/15_run_queue.py`, `scripts/16_compare_runs.py`.

## 1. Structure

Within each district $i$ the dynamics, the reporting delay, the yearly random walk on
log emergence and the AR(1) Student-$t$ residuals are those of the Ntcheu fit, with the
incubation period at the district's mean temperature (from 19.0 °C in Dedza to
26.5 °C in Nkhotakota).

**District parameters, partially pooled.** The parameters that one district's data
inform (contraction 0.47-0.97 for Ntcheu, `docs/inference.md`, Section 10) vary by
district, in non-centred form:

```math
\theta_{k,i} = \mu_k + s_k\, \eta_{k,i}, \qquad \eta_{k,i} \sim \mathcal N(0, 1),
```

for $\theta_k \in \{\log R_{\text{ref}}, \log g, \beta, \log\tau,
\operatorname{logit}\rho, \log\sigma\}$. With 27 districts and data that inform some
of these parameters only weakly, the centred form $\theta_{k,i} \sim
\mathcal N(\mu_k, s_k^2)$ couples $s_k$ and the $\theta_{k,i}$ into the funnel that
makes NUTS diverge (Betancourt and Girolami 2015); in the non-centred form the
sampler moves on $\eta$, which is a priori independent of $s_k$. When the data fix a
parameter tightly, the centred form can be the better one; the fitting script allows
either form for each parameter (Section 4).

**Shared parameters.** $\alpha = ac$, the degree-days $D$ and the reporting delay $d$
are not informed by one district (contraction 0.02, 0.02, 0.16), so district values
would only reproduce their priors; the duration of infection $1/r$ is a property of
the parasite and of the human host, with no reason to vary between districts; $\phi$,
$\nu$ and the scale $\sigma_{\text{year}}$ of the yearly random walk are shared. Sharing
$1/r$ does not remove the $(r, \rho)$ ridge found for Ntcheu: all the $\rho_i$ can
move together with $r$. Whether pooling narrows it is checked on the posterior, not
assumed.

**Hyperpriors.** The location $\mu_k$ has the prior used for one district, so that
a single district's marginal prior is close to the one of `docs/inference.md`,
Section 4; the spread $s_k$ has a half-normal prior:

| $\theta_k$ | $\mu_k$ | $s_k$ |
|---|---|---|
| $\log R_{\text{ref}}$ | $\mathcal N(\log 30, 1.5)$ | half-normal(0.75) |
| $\log g$ | $\mathcal N(\log 0.16, 0.5)$ | half-normal(0.25) |
| $\beta$ | $\mathcal N(0.5, 0.5)$ | half-normal(0.3) |
| $\log\tau$ | $\mathcal N(\log 14, 0.6)$ | half-normal(0.3) |
| $\operatorname{logit}\rho$ | $\mathcal N(\operatorname{logit} 0.2, 1)$ | half-normal(0.5) |
| $\log\sigma$ | $\mathcal N(\log 0.2, 0.5)$ | half-normal(0.3) |

A spread of 0.75 on $\log R_{\text{ref}}$ lets two districts differ by a factor 4
($e^{2 \times 0.75}$) at one standard deviation of $s$; the spreads on $g$ and $\tau$
are smaller because they describe vectors and breeding sites that are similar across
the country.

## 2. Prior predictive check

400 draws of all parameters from the priors, with simulated AR(1) Student-$t$
residuals, compared with the data on the statistics that the hyperpriors control
(`results/hier_prior_predictive.json`, `figures/hier_prior_predictive.png`):

| statistic | prior 90% interval (median) | observed | prior draws below observed |
|---|---|---|---|
| sd across districts of the mean log incidence | [0.06, 0.95] (0.32) | 0.37 | 56% |
| range across districts of the mean log incidence | [0.22, 3.77] (1.32) | 1.45 | 55% |
| seasonal peak-to-trough ratio, median over districts | [1.18, 5.02] (1.53) | 2.55 | 84% |
| share of districts where transmission dies out | [0, 0.07] (0) | 0 | |

The observed values sit inside the prior distributions, the seasonal ratio in its upper
part. Pooled over districts and draws, the mean monthly incidence has a prior 95%
interval of $e^{0.91}$ to $e^{5.01}$, 2.5 to 150 cases per 1,000 per month; the
observed district means span 13.9 to 59.3. The hyperpriors are therefore neither
tight enough to decide the spread between districts nor so wide that they produce
implausible data.

## 3. Cost and numerical accuracy

All districts are integrated at once by `jax.vmap` over the district axis of the
single-district function (`hier.log_median_cases`); a test checks that the vectorised
result equals the single-district one to $10^{-12}$ (`tests/test_hier.py`). Measured on
this machine (2 cores, Intel Xeon 2.1 GHz, float64; `results/hier_benchmark.json`;
another job ran on the second core):

| districts | dimension | log-posterior and gradient | per district |
|---|---|---|---|
| 1 | 44 | 27 ms | 27 ms |
| 5 | 144 | 178 ms | 36 ms |
| 27 | 694 | 1.0 s | 37 ms |

On the MacBook Air M2 used for the fits (`results/hier_benchmark_m2.json`): 19.6 ms,
107 ms and 563 ms, about 21 ms per district. Over 20 minutes of sustained load the time
per evaluation did not change (0.560 s in the first five minutes, 0.558 s in the last),
and two processes at once took 0.616 s each, 3.24 evaluations per second together
against 1.79 for one (`results/throughput_m2.json`). The accuracy figures below came out
the same on both machines.

Vectorising does not reduce the cost per district: one ETDRK4 step costs about the
same per district whether districts are integrated one by one or together, so the
cost grows linearly with their number.

Accuracy over 10 draws from the hierarchical prior, 27 districts, against 128 steps per
month:

| steps per month | largest error, log median cases (median, max over draws) | relative error of the gradient (median, max) |
|---|---|---|
| 32 | 5.0e-04, 4.7e-03 | 6.5e-06, 8.6e-05 |
| 16 | 2.7e-03, 1.4e-02 | 2.7e-05, 2.8e-04 |

With 16 steps the error reaches 7% of the residual scale (0.2); 32 steps are kept
(2%; over the prior, which is wider than the posterior: for Ntcheu the error at
posterior draws was 1.7e-04).

## 4. Sampler: what a short trial showed, and running the fit

**Trial on 5 districts** (one chain, 300 warm-up and 75 kept iterations, mass matrix
dense over the global parameters and, separately, over the district effects; all
district parameters non-centred). 60% of the warm-up iterations after the first
100 reached the tree-depth limit (255 leapfrog steps); after warm-up the chain took 129
leapfrog steps per iteration on average, with no divergence and an acceptance of
0.92-0.94. The Ntcheu fit alone took 16. At 1 s per gradient for 27 districts on this
machine, 130 steps per iteration would make one chain of 2,000 iterations last about
three days; this is not yet a fit that can be run.

What was checked:

- *Funnel from the non-centred form.* In the warm-up draws the correlations between
  $\log s_k$ and the $\eta_{k,i}$ stay within $\pm 0.6$, and a chain with
  $\log R_{\text{ref}}$, $\beta$, $\operatorname{logit}\rho$ and $\log\sigma$ in
  centred form took as many steps at the same iterations (208 against 217 at iteration
  125, 212 against 245 at 150). It was stopped at iteration 150, so this is not a
  final answer.
- *Mass matrix.* On the 75 kept draws, the variance of each coordinate agrees with
  the adapted mass matrix within a factor 0.5-2.4, but the covariance whitened by it
  has eigenvalues up to 21. The leading direction joins $\mu_{\log\sigma}$, in the
  global block, with the $\eta$ of $\log\sigma$, $\beta$ and $\rho$, in the district
  block: when the data fix $\theta_i$, $\eta_i = (\theta_i - \mu)/s$ moves with $\mu$,
  and two separate blocks cannot represent that. However, when the mass matrix is
  estimated from 100 warm-up draws and tested on the 75 kept ones, the largest
  whitened eigenvalue is 9.5 for a diagonal matrix, 15 for the two blocks, 26 for one
  merged block and unusable for a fully dense matrix: with so few draws, a larger
  dense block adds more estimation noise than it removes correlation. A 300-iteration
  warm-up cannot settle the choice.

The structure of the mass matrix and the form of each district parameter are
therefore options of the fitting script (`--mass diag|blocks|merged|full`,
`--centred`), and a pilot with a full-length warm-up compares them before the
27-district fit (below).

**Running on a local computer** (`scripts/12_fit_hier.py`, one process per chain):

- the NUTS transition is iterated directly, and every chunk of iterations (warm-up
  included) is saved to its own file together with the full sampler state (position,
  step size, mass matrix, adaptation windows, random key). Running the same command
  again resumes each chain from its last chunk; test runs interrupted during
  warm-up and during sampling gave draws identical, bit for bit, to uninterrupted
  runs;
- `config.json` records the settings, the git commit, the versions of Python, JAX,
  NumPyro, NumPy, SciPy and pandas, the platform, and checksums of the data files; a run
  directory refuses to continue with different settings or data;
- each chain writes `log.txt` after every chunk (iteration, phase, mean leapfrog
  steps, divergences, acceptance, step size, estimated time left); `--status` also
  gives the mean number of leapfrog steps and the share at the depth limit over the
  kept draws;
- chains start from independent draws of the prior;
- `requirements-lock.txt` pins the package versions used here.

**Protocol on the local computer** (MacBook Air M2: 4 performance and 4 efficiency
cores, 8 GB of memory, passive cooling). Measured here as the maximum resident
size of the process, the gradient alone needs 1.3 GB with 5 districts and 2.2 GB
with 27, and a fitting process with 27 districts 2.4 GB. With the system and other
applications, at most two chains can run at once, other applications closed. A passively cooled laptop slows down after some minutes of
sustained load, so speed is measured over 20 minutes, not over a few evaluations.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m pytest -q                                          # 42 tests

# 1. benchmark (about 15 minutes)
python scripts/13_hier_benchmark.py --out results/hier_benchmark_m2.json
# 2. sustained speed, one then two processes (20 minutes each)
python scripts/14_throughput.py --workers 1
python scripts/14_throughput.py --workers 2
# 3. pilot on 5 districts: 3 mass-matrix structures x 2 chains, queued
nohup python scripts/15_run_queue.py pilot --jobs 2 > pilot.log 2>&1 &
python scripts/12_fit_hier.py --run pilot_blocks --status     # progress, any time
python scripts/16_compare_runs.py                             # when finished
```

Step 2 decides `--jobs` (1 or 2): two processes are worth it only if together they
evaluate more gradients per second, after 20 minutes, than one alone.
`--single-thread` (steps 2 and 3) limits each process to one XLA thread; it can be
tested in the same way. In step 3 the three structures (diagonal, two blocks, one
merged block) use 1,000 warm-up and 500 kept iterations, two chains each, and are
compared by `scripts/16_compare_runs.py` on the bulk ESS per second of the global
parameters (warm-up included), with $\hat R$, tail ESS, divergences and E-BFMI. The
structure chosen is then checked with a shorter run on the 27 districts before the
full fit:

```bash
nohup python scripts/15_run_queue.py run check27 --chains 2 --jobs 2 -- \
    --mass <choice> --warmup 500 --samples 250 > check27.log 2>&1 &
nohup python scripts/15_run_queue.py run full --chains 4 --jobs 2 -- \
    --mass <choice> > full.log 2>&1 &
```

The queue keeps the computer awake with `caffeinate` while it runs; after a restart
or an interruption, the same command resumes the missing parts. JAX runs on the CPU
in double precision; the Metal plugin for Apple GPUs does not support float64.

## 5. Chronological validation: what must not leak

Carried out with the district fits in `docs/forecasting.md`.

The next step fits the model on data up to an origin month and forecasts the
following 1-12 months. Everything the forecast uses must be known at the origin:

- **rainfall standardisation and climatology**: mean, standard deviation and monthly
  climatology from the training months only (`make_panel(..., train_end=...)`; tested
  in `tests/test_hier.py`);
- **future rainfall**: not known at the origin. The forecasts use the training
  climatology for the forecast months. A second, "oracle" version with the observed
  rainfall measures what perfect weather information would add; it is not a forecast
  and is reported as such;
- **temperature**: the incubation period uses the mean temperature of the training
  months;
- **yearly latent level**: the random walk is centred over the training knots only;
  forecast years get new knots drawn from the random walk, starting from the last
  training knot, and are not centred again. In the fit on all data, months after the
  last mid-year knot are interpolated towards the next knot; in a training fit they
  take the last knot's value, so no later year informs them;
- **population**: `data/population_census.csv` interpolates between the 2008 and 2018
  censuses and the 2023 projection; for an origin before the 2018 census results were
  published, the denominator must be extrapolated from what was published before
  the origin;
- **scores**: CRPS on $\log(1 + Y)$ for each horizon, against a seasonal naive forecast
  and SARIMA fitted on the same training months.

## 6. Pilot on 5 districts: two explanations of the differences between districts

Three mass-matrix structures, two chains each, 1,000 warm-up and 500 kept iterations,
on Balaka, Blantyre, Chikwawa, Chiradzulu and Chitipa, run on the MacBook Air two
chains at a time (`results/pilot_comparison.json`, recomputed here from the saved
draws):

| mass matrix | largest $\hat R$ | smallest bulk / tail ESS (globals) | divergences | mean leapfrog steps | hours, warm-up included | bulk ESS per second |
|---|---|---|---|---|---|---|
| diagonal | 1.016 | 195 / 249 | 4 | 120 | 10.3 | 0.0052 |
| two dense blocks | 1.018 | 123 / 56 | 6 | 91 | 10.6 | 0.0032 |
| one merged block | 1.453 | 4 / 8 | 4 | 95 | 9.9 | 0.0001 |

The table alone would favour the diagonal matrix. It does not settle the choice,
because the poor $\hat R$ of the merged run does not come from its mass matrix
(`scripts/17_pilot_modes.py`, `results/pilot_modes.json`, `figures/pilot_modes.png`):

- **Two regions.** Chain 1 of the merged run spent its warm-up and most of its first 300
  kept draws at long breeding-site memory ($\mu_{\log\tau} \gt 2.8$, $\tau$ above 16 days;
  92% of warm-up iterations after the 300th, 61% of kept draws), then moved to where
  the five other chains were and stayed there. The five others spent 5-8% of their
  iterations above that threshold. Call the first region B (304 draws) and the
  second A (2,500 draws).
- **What differs.** In A the districts differ through the mosquito death rate and the
  sensitivity to rainfall (spreads $s_{\log g} = 0.55$, $s_\beta = 0.60$) and share
  nearly the same breeding-site memory ($s_{\log\tau} = 0.19$, median $\tau$ 10 days).
  In B it is the reverse: $s_{\log\tau} = 0.57$ (median $\tau$ 27 days), $s_{\log g} = 0.20$,
  $s_\beta = 0.21$. The two are competing explanations of how the seasonal response to
  rain differs between districts; in the plane of the two spreads they are separate
  clusters, and one lasting move from one to the other was seen in 6 chains of 1,500
  iterations.
- **Density.** The potential energy (minus the log density on the sampler's scale) has
  median 346 in B and 357 in A. B is locally denser; this does not say which region
  holds more probability, since that depends also on their volumes.
- **Does it matter?** Climatological $R_0$ by district, 40 draws per region (5%, 50%,
  95%): Chikwawa 5.9, 8.4, 12.9 in A against 1.7, 2.1, 9.5 in B; Balaka 3.0 against 2.2;
  Chiradzulu 2.6 against 1.7; Blantyre 3.2 against 2.6; Chitipa 4.5 against 4.7. Every
  value is above 1 in both regions, but how far above, hence the effort an
  intervention needs, depends on the region.
- **Duration of infection and reporting.** In every chain $\log(1/r)$ and
  $\mu_{\operatorname{logit}\rho}$ are correlated (0.74-0.89): the $(r, \rho)$ ridge of
  Ntcheu is there. Pooling the five districts pulls $1/r$ down to 35 days [25, 49] in A
  and 57 days [37, 82] in B, 3.4 and 2.3 prior standard deviations below the prior
  median of 160 days (Ntcheu alone: 177), with district reporting fractions of 3-5%
  (A) and 5-9% (B).
- **Other suspects.** Within each chain, $\phi$ and $\sigma_{\text{year}}$ are correlated
  at $-0.24$ to $-0.43$, and $\mu_{\log g}$ and $\mu_{\log\tau}$ at 0.06-0.23 (0.68 only in
  the chain that visits both regions). The 14 divergent transitions all fall in A,
  spread over the range of $s_{\log\tau}$ (their ranks among the draws of A go from
  0.08 to 0.99), not at a funnel neck.

So the hierarchical model as specified has two ways of explaining the same data that
the sampler does not move between, and a conflict between the data and the prior on
the duration of infection. Neither is a matter of tuning NUTS.

## 7. Posterior modes of the hierarchical model: what did not work

Running NUTS on the 27 districts was out of reach on the computer available
(Section 4), so the posterior mode (MAP) was tried as a first estimate
(`scripts/18_map_hier.py`, `scripts/19_map_results.py`, `results/map_hier.json`). The
log posterior density on the sampler's unconstrained scale was maximised with
L-BFGS (16 then 32 ETDRK4 steps per month), from the prior median and from the
medians of regions A and B of the pilot (Section 6) for the global parameters, with
$g$ by district (as in the pilot) or common to all districts, the latter being the
modelling assumption adopted after the pilot: the mosquito death rate is taken to
be the same everywhere, not established to be.

| variant | start | log density | $1/r$ (days) | $g$ (per day) | $R_{\text{ref}}$ across districts | $\rho$ across districts | $\tau$ across districts (days) | $\sigma_{\text{year}}$ |
|---|---|---|---|---|---|---|---|---|
| $g$ common, non-centred | prior | -750.3 | 298 | 0.12 | 4.6-59 | 0.19-0.88 | 6-209 | 2.65 |
| | B | -751.1 | 291 | 0.12 | 4.7-61 | 0.19-0.87 | 6-210 | 2.67 |
| | A | -756.9 | 263 | 0.12 | 4.5-150 | 0.17-0.82 | 5-216 | 2.73 |
| $g$ by district, non-centred | prior | -766.9 | 305 | 0.13 | 3.3-44 | 0.20-0.88 | 6-218 | 2.65 |
| $g$ common, centred | B | -662.6 | 224 | 0.15 | 3.2-17 | 0.15-0.61 | 9-116 | 2.67 |
| $g$ common, scales of region A fixed | A | -973.2 | 2.4 | 3.23 | 1.1-1.6 | 0.006-0.024 | 11-17 | 0.454 (fixed) |
| $g$ common, scales of region B fixed | B, prior | -1036.2 | 56 | 0.30 | 1.7-9.3 | 0.04-0.20 | 7-49 | 0.480 (fixed) |

None of these modes is a credible estimate:

- **Free scales, non-centred form: the spreads inflate.** With
  $\theta_i = \mu + s\,\eta_i$ and $\eta_i \sim \mathcal N(0, 1)$, a larger $s$ lets the
  $\eta_i$ shrink towards 0 at no cost to the fit, so the mode pushes every scale up
  until its half-normal prior stops it: $\sigma_{\text{year}} = 2.65$ against a prior
  scale of 0.3, spreads between districts of 1.2-1.6 on the log or logit scale, and
  district values far outside what the pilot posterior allowed (Section 6: spreads
  0.19-0.76, $1/r$ of 35-57 days).
- **Free scales, centred form: the spreads shrink.** In the centred form the density
  of $\theta_i \sim \mathcal N(\mu, s^2)$ carries a factor $s^{-27}$ that grows without
  bound as all districts approach one value. The mode found has smaller spreads and
  a worse fit (log-likelihood -64.8 against -31.4). Its log density, 88 units higher,
  is not comparable: it is a different coordinate system, and the mode of a density
  is not invariant under a change of variables.
- **Starts.** With free scales the three starts end at different modes, 0.8 to 6.7
  units apart.
- **Scales fixed at the pilot posterior medians.** With the scales fixed, centred and
  non-centred forms have the same mode. With the scales of region B, two starts give
  the same mode; it is plausible in most respects (mosquito lifetime 3.4 days, $1/r$
  56 days) but puts the reporting delay at 23.4 days, near the upper bound of its
  prior (25). With the scales of region A, the mode goes to a corner of the
  $(r, \rho, g)$ ridge: mosquitoes living 7 hours, infections lasting 2.4 days,
  0.6-2.4% of infections reported, every district barely above threshold
  ($R_{\text{ref}}$ 1.1-1.6). This is 6 prior standard deviations from the prior of
  $g$; the climatological $R_0$ cannot even be computed there, the periodic system
  being too stiff for the monodromy step.

The common cause is the identifiability problem met at every step: the duration
of infection, the mosquito death rate, the reporting fraction and the level of
transmission trade against each other along ridges. NUTS weighs the volume of each
region and stays where the prior and the data together put probability; a mode
follows the ridge to wherever the density is highest, which can be a corner the
prior makes improbable. A side observation on the optimiser: at the mode with the
scales of region B, the 32-step stage of L-BFGS stopped after one iteration with a
largest gradient component of 0.91; along the gradient the log density changes by
at most about $10^{-4}$ (a direction of curvature about $10^4$), and a few short
gradient steps before restarting L-BFGS brought the gradient to $9 \times 10^{-4}$
without changing the log density to two decimals.

For the first version of the project, the district results therefore come from a
simpler and better-posed estimate: the biology common to all districts is
calibrated on the full NUTS posterior of Ntcheu, and each district is fitted alone
(`docs/districts.md`). The hierarchical model, the fitting scripts and the pilot
infrastructure are kept for a full posterior on all districts when more computing
is available.

## References

- Betancourt, M. and Girolami, M. (2015). Hamiltonian Monte Carlo for hierarchical
  models. In *Current Trends in Bayesian Methodology with Applications*, CRC Press,
  79-101.
