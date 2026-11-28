"""Macdonald model driven by monthly covariates, in identifiable form.

Mosquito emergence, not density, is the input: dM/dt = Lambda(t) - g M with
Lambda >= 0, so the biological region stays invariant whatever the covariates
do (docs/inference.md, Section 1). Rainfall acts through a breeding-site
index H with memory tau, dH/dt = (z(t) - H) / tau, and
Lambda(t) = lam * exp(beta H + u(t)).

Only the products a*b and a*c enter the incidence (Section 3), so mosquito
quantities are scaled by a*b and the parameters are

    alpha = a c        (per day)
    lam   = a b Lambda_bar  (scaled emergence per human per day)
    g, r, and the degree-day constant D of the incubation period.

States (scaled): x, E_1..E_k, Y, M, H, W.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .integrate import etdrk4_coefficients, etdrk4_step_fixed, rk4_step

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
    beta: float       # effect of the breeding-site index on log emergence
    tau: float = 14.0  # memory of breeding sites (days)


def kappa(temp, D):
    """Stage progression rate k / n(T), with n(T) = D / (T - T_MIN)."""
    excess = jax.nn.softplus(4.0 * (temp - T_MIN)) / 4.0   # smooth (T - T_MIN)_+
    return K * excess / D


def rhs(u, z_t, latent_t, kappa_t, th: Theta):
    """State u = [x, E_1..E_K, Y, M, H, W]; H is the breeding-site index, which
    relaxes towards the rainfall index z with time constant tau, and drives
    emergence lam * exp(beta * H + latent)."""
    x, E, Y, M, H = u[0], u[1:1 + K], u[1 + K], u[2 + K], u[3 + K]
    S = M - jnp.sum(E) - Y
    lam_t = th.lam * jnp.exp(th.beta * H + latent_t)
    foi = Y                                   # scaled: a*b*Y
    dx = foi * (1 - x) - th.r * x
    inflow = th.alpha * x * S
    dE = jnp.concatenate([jnp.atleast_1d(inflow), kappa_t * E[:-1]]) - (kappa_t + th.g) * E
    dY = kappa_t * E[-1] - th.g * Y
    dM = lam_t - th.g * M
    dH = (z_t - H) / th.tau
    dW = foi * (1 - x)
    return jnp.concatenate([jnp.atleast_1d(dx), dE, jnp.stack([dY, dM, dH, dW])])


def linear_part(u, kappa_t, th: Theta):
    """Diagonal of the stiff linear part, frozen at the start of each step.
    The fast mode is human infection at rate Y + r when the force of
    infection is large (docs/inference.md, Section 5)."""
    return jnp.concatenate([jnp.atleast_1d(-(u[1 + K] + th.r)),
                            jnp.full(K, -(kappa_t + th.g)),
                            jnp.stack([-th.g, -th.g, -1.0 / th.tau, 0.0])])


def month_path(u, inputs, th: Theta, method: str = "etdrk4", substeps: int = SUBSTEPS):
    """Advance one calendar month; returns the new state and the cumulative
    infections W at the substeps 0, h, ..., days (length substeps + 1)."""
    days, z, temp, latent = inputs
    kap = kappa(temp, th.D)
    h = days / substeps
    f = lambda t, v: rhs(v, z, latent, kap, th)

    if method == "etdrk4":
        # Only the human component of L changes with the state; the coefficients
        # of the others are computed once per month, those of x at every step.
        L_month = linear_part(u, kap, th)
        coef_month = etdrk4_coefficients(L_month, h)

        def body(v, _):
            Lx = -(v[1 + K] + th.r)
            cx = etdrk4_coefficients(jnp.atleast_1d(Lx), h)
            L = L_month.at[0].set(Lx)
            coef = tuple(cm.at[0].set(c[0]) for cm, c in zip(coef_month, cx))
            v = etdrk4_step_fixed(f, L, coef, 0.0, v, h)
            return v, v[-1]
    else:
        def body(v, _):
            v = rk4_step(f, 0.0, v, h)
            return v, v[-1]

    u_new, w = jax.lax.scan(body, u, None, length=substeps)
    return u_new, jnp.concatenate([u[-1:], w])


def month_step(u, inputs, th: Theta, method: str = "etdrk4", substeps: int = SUBSTEPS):
    """Advance one calendar month; returns the new state and the month's incidence."""
    u_new, w = month_path(u, inputs, th, method, substeps)
    return u_new, w[-1] - w[0]


def simulate(th: Theta, days, z, temp, latent, u0, method: str = "etdrk4",
             substeps: int = SUBSTEPS):
    """Monthly incidence (new infections per human) for the given inputs."""
    def body(u, inp):
        return month_step(u, inp, th, method, substeps)

    u_end, inc = jax.lax.scan(body, u0, (days, z, temp, latent))
    return inc, u_end


def simulate_cumulative(th: Theta, days, z, temp, latent, u0, method: str = "etdrk4",
                        substeps: int = SUBSTEPS):
    """Cumulative infections W on the substep grid of every month,
    shape (n_months, substeps + 1)."""
    def body(u, inp):
        return month_path(u, inp, th, method, substeps)

    u_end, w = jax.lax.scan(body, u0, (days, z, temp, latent))
    return w, u_end


def delayed_incidence(w, days, delay):
    """Infections reported in each month when reports follow infections by
    `delay` days: W(end_t - delay) - W(end_{t-1} - delay).

    W is linearly interpolated on the substep grid (spacing days / substeps).
    Requires delay < shortest month; the first month has no value (NaN) and
    is left out of the likelihood.
    """
    substeps = w.shape[1] - 1
    pos = (days - delay) / days * substeps          # position of end - delay
    i = jnp.clip(jnp.floor(pos).astype(int), 0, substeps - 1)
    frac = pos - i
    rows = jnp.arange(w.shape[0])
    w_at = (1 - frac) * w[rows, i] + frac * w[rows, i + 1]
    return jnp.concatenate([jnp.array([jnp.nan]), jnp.diff(w_at)])


def equilibrium(th: Theta, temp):
    """Endemic equilibrium for constant emergence lam (breeding-site index 0)
    and temperature (disease-free if R_M <= 1). Written in jax.numpy so it can
    be vmapped."""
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
    zero = jnp.zeros_like(M)
    return jnp.concatenate([jnp.atleast_1d(x), E, jnp.stack([Y, M, zero, zero])])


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


def effective_r(th: Theta, u, temp):
    """Frozen-coefficient reproduction number at state u, one-generation scale:
    R_inst * sqrt((1 - x) * S / M). The human-to-mosquito half is scaled by the
    susceptible mosquito fraction S/M, the mosquito-to-human half by 1 - x."""
    x, E, Y, M = u[0], u[1:1 + K], u[1 + K], u[2 + K]
    S = M - jnp.sum(E) - Y
    return instantaneous_r0(th, M, temp) * jnp.sqrt((1 - x) * S / M)


def periodic_breeding_and_density(th: Theta, clim_days, clim_z, n_grid: int = 2920,
                                  years: int = 10):
    """Periodic breeding-site index H(t) and mosquito density M(t) under the
    climatological year, on a uniform grid of n_grid steps (classical RK4).

    z is constant within each month and H follows it continuously, so the
    emergence lam * exp(beta H) varies inside the month. Both equations are
    linear in their own variable, so repeating the year from (0, lam/g)
    converges to the periodic solution; the last repetition is returned."""
    days = np.asarray(clim_days, float)
    edges = np.concatenate([[0.0], np.cumsum(days)])
    period = edges[-1]
    z_m = np.asarray(clim_z, float)
    tg = np.linspace(0.0, period, n_grid + 1)
    hstep = period / n_grid
    month = np.minimum(np.searchsorted(edges, tg[:-1] + 1e-9, side="right") - 1, 11)
    H, M = 0.0, th.lam / th.g
    for _ in range(years):
        Hs, Ms = [H], [M]
        for i in range(n_grid):
            zj = z_m[month[i]]

            def fHM(H_, M_):
                return (zj - H_) / th.tau, th.lam * np.exp(th.beta * H_) - th.g * M_

            k1 = fHM(H, M)
            k2 = fHM(H + hstep / 2 * k1[0], M + hstep / 2 * k1[1])
            k3 = fHM(H + hstep / 2 * k2[0], M + hstep / 2 * k2[1])
            k4 = fHM(H + hstep * k3[0], M + hstep * k3[1])
            H += hstep / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            M += hstep / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            Hs.append(H)
            Ms.append(M)
    return tg, np.array(Hs), np.array(Ms)


def climatological_r0(th: Theta, clim_days, clim_z, clim_temp, h: float = 0.5) -> float:
    """Bacaer's R0 for the periodic system obtained by repeating the mean
    seasonal cycle of the covariates (one-generation scale), with the periodic
    H(t) and M(t) of periodic_breeding_and_density."""
    from .periodic import periodic_r0

    days = np.asarray(clim_days, float)
    edges = np.concatenate([[0.0], np.cumsum(days)])
    period = edges[-1]
    kap_m = np.asarray(kappa(np.asarray(clim_temp), th.D))

    def month_of(t):
        j = min(int(np.searchsorted(edges, t % period, side="right") - 1), 11)
        return j, (t % period) - edges[j]

    tg, _, Ms = periodic_breeding_and_density(th, clim_days, clim_z)

    def M_of(t):
        return float(np.interp(t % period, tg, Ms))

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
