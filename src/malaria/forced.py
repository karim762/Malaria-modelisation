"""Macdonald model driven by monthly covariates, in identifiable form.

Mosquito emergence, not density, is the input: dM/dt = Lambda(t) - g M with
Lambda >= 0, so the biological region stays invariant whatever the covariates
do (docs/inference.md, Section 2).

Only the products a*b and a*c enter the incidence (Section 3), so mosquito
quantities are scaled by a*b and the parameters are

    alpha = a c        (per day)
    lam   = a b Lambda_bar  (scaled emergence per human per day)
    g, r, and the degree-day constant D of the incubation period.

States (scaled): x, E_1..E_k, Y, M, W.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .integrate import etdrk4_step, rk4_step

jax.config.update("jax_enable_x64", True)

K = 4            # Erlang stages of the incubation period
SUBSTEPS = 32    # ETDRK4 steps per calendar month (docs/inference.md, Section 5)
T_MIN = 16.0     # lower thermal limit of sporogony, P. falciparum (Detinova)


class Theta(NamedTuple):
    alpha: float      # a*c
    lam: float        # a*b*Lambda_bar
    g: float          # mosquito death rate
    r: float          # human recovery rate
    D: float          # degree-days of the incubation period
    beta: float       # effect of the standardised covariate on log emergence


def kappa(temp, D):
    """Stage progression rate k / n(T), with n(T) = D / (T - T_MIN)."""
    excess = jax.nn.softplus(4.0 * (temp - T_MIN)) / 4.0   # smooth (T - T_MIN)_+
    return K * excess / D


def rhs(u, lam_t, kappa_t, th: Theta):
    x, E, Y, M = u[0], u[1:1 + K], u[1 + K], u[2 + K]
    S = M - jnp.sum(E) - Y
    foi = Y                                   # scaled: a*b*Y
    dx = foi * (1 - x) - th.r * x
    inflow = th.alpha * x * S
    dE = jnp.concatenate([jnp.atleast_1d(inflow), kappa_t * E[:-1]]) - (kappa_t + th.g) * E
    dY = kappa_t * E[-1] - th.g * Y
    dM = lam_t - th.g * M
    dW = foi * (1 - x)
    return jnp.concatenate([jnp.atleast_1d(dx), dE, jnp.atleast_1d(dY),
                            jnp.atleast_1d(dM), jnp.atleast_1d(dW)])


def linear_part(u, kappa_t, th: Theta):
    """Diagonal of the stiff linear part, frozen at the start of a step.
    The fast mode is human infection at rate Y + r when the force of
    infection is large (docs/inference.md, Section 5)."""
    return jnp.concatenate([jnp.atleast_1d(-(u[1 + K] + th.r)),
                            jnp.full(K, -(kappa_t + th.g)),
                            jnp.array([-th.g, -th.g, 0.0])])


def month_step(u, inputs, th: Theta, method: str = "etdrk4", substeps: int = SUBSTEPS):
    """Advance one calendar month; returns the new state and the month's incidence."""
    days, z, temp, latent = inputs
    lam_t = th.lam * jnp.exp(th.beta * z + latent)
    kap = kappa(temp, th.D)
    h = days / substeps
    f = lambda t, v: rhs(v, lam_t, kap, th)
    lin = lambda t, v: linear_part(v, kap, th)
    w0 = u[-1]

    if method == "etdrk4":
        def body(v, _):
            return etdrk4_step(f, lin, 0.0, v, h), None
    else:
        def body(v, _):
            return rk4_step(f, 0.0, v, h), None

    u_new, _ = jax.lax.scan(body, u, None, length=substeps)
    return u_new, u_new[-1] - w0


def simulate(th: Theta, days, z, temp, latent, u0, method: str = "etdrk4",
             substeps: int = SUBSTEPS):
    """Monthly incidence (new infections per human) for the given inputs."""
    def body(u, inp):
        return month_step(u, inp, th, method, substeps)

    u_end, inc = jax.lax.scan(body, u0, (days, z, temp, latent))
    return inc, u_end


def equilibrium(th: Theta, temp):
    """Endemic equilibrium for constant emergence lam and temperature
    (disease-free if R_M <= 1). Written in jax.numpy so it can be vmapped."""
    kap = kappa(temp, th.D)
    q = kap / (kap + th.g)
    P = q ** K
    M = th.lam / th.g
    R_M = M * th.alpha * P / (th.r * th.g)
    ac_g = th.alpha / th.g
    x = jnp.maximum(0.0, (R_M - 1) / (R_M + ac_g))
    phi = th.alpha * x * M / (1 + ac_g * x)
    E = phi * q ** jnp.arange(K) / (kap + th.g)
    Y = phi * P / th.g
    return jnp.concatenate([jnp.atleast_1d(x), E, jnp.stack([Y, M, jnp.zeros_like(M)])])


def spin_up(th: Theta, clim_days, clim_z, clim_temp, years: int = 8):
    """Start from the constant-input equilibrium and run the climatological
    year `years` times, so that the first fitted month starts on the seasonal
    cycle. The climatology must come from the training period only."""
    u = equilibrium(th, jnp.mean(clim_temp))
    zeros = jnp.zeros(12)

    def one_year(u, _):
        _, u = simulate(th, clim_days, clim_z, clim_temp, zeros, u)
        return u, None

    u, _ = jax.lax.scan(one_year, u, None, length=years)
    return u.at[-1].set(0.0)


# ------------------------------------------------- reproduction numbers


def macdonald_r0_constant(th: Theta, temp: float, z: float = 0.0):
    """R_M = M alpha P_k / (r g) for constant inputs (scaled form)."""
    kap = kappa(temp, th.D)
    P = (kap / (kap + th.g)) ** K
    M = th.lam * jnp.exp(th.beta * z) / th.g
    return M * th.alpha * P / (th.r * th.g)


def instantaneous_r0(th: Theta, M, temp):
    """Frozen-coefficient R0 (one-generation scale) at given M(t) and T(t).
    Descriptive only: it is not a threshold for a time-varying system."""
    kap = kappa(temp, th.D)
    P = (kap / (kap + th.g)) ** K
    return jnp.sqrt(M * th.alpha * P / (th.r * th.g))


def climatological_r0(th: Theta, clim_days, clim_z, clim_temp, h: float = 0.5) -> float:
    """Bacaer's R0 for the periodic system obtained by repeating the mean
    seasonal cycle of the covariates (one-generation scale).

    With piecewise-constant monthly inputs the periodic M(t) is exact:
    within a month M relaxes exponentially towards Lambda_t / g.
    """
    from .periodic import periodic_r0

    days = np.asarray(clim_days, float)
    edges = np.concatenate([[0.0], np.cumsum(days)])
    period = edges[-1]
    lam_m = th.lam * np.exp(th.beta * np.asarray(clim_z))
    kap_m = np.asarray(kappa(np.asarray(clim_temp), th.D))
    # periodic M at month starts: M_{j+1} = q_j M_j + (1-q_j) lam_j/g
    q = np.exp(-th.g * days)
    A, B = 1.0, 0.0                      # M_12 = A M_0 + B
    for j in range(12):
        A, B = q[j] * A, q[j] * B + (1 - q[j]) * lam_m[j] / th.g
    M0 = B / (1 - A)
    M_start = [M0]
    for j in range(11):
        M_start.append(q[j] * M_start[-1] + (1 - q[j]) * lam_m[j] / th.g)
    M_start = np.array(M_start)

    def month_of(t):
        j = min(int(np.searchsorted(edges, t % period, side="right") - 1), 11)
        return j, (t % period) - edges[j]

    def M_of(t):
        j, s = month_of(t)
        return lam_m[j] / th.g + (M_start[j] - lam_m[j] / th.g) * np.exp(-th.g * s)

    d = K + 2

    def V(t):
        j, _ = month_of(t)
        kap = kap_m[j]
        out = np.zeros((d, d))
        out[0, 0] = th.r
        for i in range(1, K + 1):
            out[i, i] = kap + th.g
            if i > 1:
                out[i, i - 1] = -kap
        out[K + 1, K + 1] = th.g
        out[K + 1, K] = -kap
        return out

    def F(t):
        out = np.zeros((d, d))
        out[0, K + 1] = 1.0                   # scaled: a*b
        out[1, 0] = th.alpha * M_of(t)
        return out

    guess = float(np.sqrt(np.mean([M_of(t) for t in np.linspace(0, period, 365)])
                          * th.alpha * float(np.mean((kap_m / (kap_m + th.g)) ** K))
                          / (th.r * th.g)))
    return periodic_r0(F, V, period, h, guess=max(guess, 1e-2))
