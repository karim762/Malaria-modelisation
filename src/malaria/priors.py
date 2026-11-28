"""Prior distributions, with their sources (docs/inference.md, Section 4).

Mosquito and parasite parameters get priors from field and laboratory
estimates. Scaled emergence has no direct measurement, so its prior is set
through the Macdonald number at reference conditions, whose range across
African populations is documented. All rates are per day.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

from .forced import K, Theta, kappa

# (distribution, description, source)
PRIORS = {
    "a": (stats.lognorm(s=0.35, scale=0.33),
          "human bites per mosquito per day",
          "Chitnis et al. 2008 (baseline 0.33-0.50, range 0.10-1.0); "
          "95% human blood meals (Charlwood et al. 1995) over a 2-4 day cycle"),
    "c": (stats.lognorm(s=0.5, scale=0.3),
          "P(mosquito infected | bite on an infected human), truncated at 1",
          "Chitnis et al. 2008 (baseline 0.24-0.48, range 0.072-0.64)"),
    "g": (stats.lognorm(s=0.5, scale=0.16),
          "mosquito death rate",
          "daily survival 0.74 (An. funestus, Charlwood et al. 2023), 0.76 and 0.86 "
          "(An. arabiensis and An. funestus, Ntabaliba et al. 2023); "
          "review range 0.68-0.98 (Matthews et al. 2020)"),
    "inv_r": (stats.lognorm(s=0.45, scale=160.0),
              "mean duration of infection 1/r (days)",
              "malariatherapy 130-135 days (Sama et al. 2006; Henry et al. 2022); "
              "field means 70-179 days by age (Bretscher et al. 2015); "
              "Chitnis et al. 2008 baseline 286 days, range 59-714"),
    "D": (stats.truncnorm(a=(60 - 111) / 15, b=np.inf, loc=111.0, scale=15.0),
          "degree-days of the incubation period, n(T) = D / (T - 16)",
          "Detinova 1962, as reviewed by Ohm et al. 2018"),
    "R_ref": (stats.lognorm(s=1.5, scale=30.0),
              "Macdonald number R_M at the district mean temperature, mean rainfall",
              "estimates from about 1 to over 3,000 in Africa (Smith et al. 2007)"),
    "beta": (stats.norm(loc=0.5, scale=0.5),
             "effect of standardised log rainfall on log emergence",
             "weakly informative, positive mean: rain creates breeding sites"),
    "tau": (stats.lognorm(s=0.6, scale=14.0),
            "memory of breeding sites (days)",
            "weakly informative; larval development takes about 9-12 days in the "
            "tropics (CDC), habitats persist for days to weeks"),
    "rho": (None,  # logit-normal, sampled below
            "fraction of new infections that become reported confirmed cases",
            "weakly informative: logit(rho) ~ N(logit 0.2, 1)"),
    "delay": (stats.truncnorm(a=(5 - 14) / 3, b=(25 - 14) / 3, loc=14.0, scale=3.0),
              "days from infection to reported case",
              "intrinsic incubation of P. falciparum 9-14 days, plus care seeking"),
    "sigma": (stats.halfnorm(scale=0.3),
              "scale of log-scale observation noise",
              "weakly informative; robust sd of log residuals is 0.16 (results/eda.json)"),
    "nu": (stats.truncnorm(a=0, b=1),  # placeholder, sampled below
           "Student-t degrees of freedom, nu > 1 (finite mean of log(1 + Y))",
           "Gamma(2, rate 0.1) of Juarez and Steel 2010, truncated to nu > 1"),
}


def sample(n: int, temp_ref: float, rng: np.random.Generator) -> dict:
    """Draw n parameter sets; returns named arrays including the derived ones."""
    out = {}
    for name in ("a", "g", "inv_r", "D", "R_ref", "beta", "tau", "delay", "sigma"):
        out[name] = PRIORS[name][0].rvs(size=n, random_state=rng)
    nu_dist = stats.gamma(a=2.0, scale=10.0)
    u = rng.uniform(nu_dist.cdf(1.0), 1.0, size=n)
    out["nu"] = nu_dist.ppf(u)
    c = PRIORS["c"][0].rvs(size=4 * n, random_state=rng)
    out["c"] = c[c <= 1][:n]
    out["rho"] = special.expit(rng.normal(special.logit(0.2), 1.0, size=n))
    out["r"] = 1 / out["inv_r"]
    out["alpha"] = out["a"] * out["c"]
    kap = np.asarray(kappa(temp_ref, out["D"]))
    P = (kap / (kap + out["g"])) ** K
    # R_M = (lam / g) * alpha * P / (r g)  =>  lam = R_M r g^2 / (alpha P)
    out["lam"] = out["R_ref"] * out["r"] * out["g"] ** 2 / (out["alpha"] * P)
    return out


def theta(draws: dict) -> Theta:
    return Theta(alpha=draws["alpha"], lam=draws["lam"], g=draws["g"], r=draws["r"],
                 D=draws["D"], beta=draws["beta"], tau=draws["tau"])
