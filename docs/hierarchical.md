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

## References

- Betancourt, M. and Girolami, M. (2015). Hamiltonian Monte Carlo for hierarchical
  models. In *Current Trends in Bayesian Methodology with Applications*, CRC Press,
  79-101.
