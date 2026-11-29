"""Effect of insecticide-treated nets (ITNs) on the scaled parameters
(docs/itn.md, Section 3).

A feeding attempt meets a net in use with probability phi_B * u, where u is the
fraction of people sleeping under an ITN and phi_B the fraction of bites taken
in bed. On a person under a net the attempt kills the mosquito with probability
`kill`, ends without a blood meal with probability `repel`, and succeeds
otherwise. The fitted parameters describe the state at the observed use u_obs;
a scenario u is applied relative to it.
"""

from __future__ import annotations

import numpy as np


def feeding_success(u, phi_b, kill, repel):
    """Mean success of a feeding attempt, s(u) = 1 - phi_B u (kill + repel)."""
    return 1 - phi_b * u * (kill + repel)


def transmission_factor(u, phi_b, kill, repel):
    """s2(u) = u e^2 + 1 - u with e = 1 - phi_B (kill + repel): the factor of
    R0^2 with net users and non-users as two groups (a homogeneous population
    would give s(u)^2, which is never larger)."""
    e = 1 - phi_b * (kill + repel)
    return u * e ** 2 + 1 - u


def net_factors(u, u_obs, phi_b, kill, repel, t_c, g):
    """Factors applied to lam and alpha, the factor of R0^2 at fixed g, and the
    new mosquito death rate, for use u relative to u_obs.

    lam scales with s, alpha * lam with s2, so that the mean force of infection
    on humans scales with s and R0^2 with s2 at fixed g. The probability of
    surviving a gonotrophic cycle of t_c days is multiplied by
    1 - phi_B u kill."""
    s = feeding_success(u, phi_b, kill, repel) / feeding_success(u_obs, phi_b, kill, repel)
    s2 = transmission_factor(u, phi_b, kill, repel) / transmission_factor(u_obs, phi_b, kill,
                                                                           repel)
    g_new = g + (np.log1p(-phi_b * u_obs * kill) - np.log1p(-phi_b * u * kill)) / t_c
    return s, s2 / s, s2, g_new


def implied_g_without_nets(g, u_obs, phi_b, kill, t_c):
    """Death rate that the assumptions imply in the absence of nets."""
    return g + np.log1p(-phi_b * u_obs * kill) / t_c


def threshold_use(r0_of_use, u_obs, tol=1e-12):
    """Smallest use u in [u_obs, 1] with r0_of_use(u) < 1, by bisection
    (r0_of_use is decreasing); NaN if R0 stays above 1 at u = 1."""
    if r0_of_use(u_obs) < 1:
        return float(u_obs)
    if r0_of_use(1.0) > 1:
        return float("nan")
    lo, hi = u_obs, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if r0_of_use(mid) > 1 else (lo, mid)
    return 0.5 * (lo + hi)
