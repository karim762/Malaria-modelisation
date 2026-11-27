"""Macdonald model with an Erlang-distributed extrinsic incubation period.

Time is in days. States, per human:

    x        fraction of humans infected
    E_1..E_k infected mosquitoes in the incubation stages (mosquitoes per human)
    Y        infectious mosquitoes per human
    W        cumulative new human infections per human (for incidence)

with total mosquito density m(t) per human and susceptible mosquitoes
S = m(t) - sum(E) - Y. Derivations are in docs/model.md.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

YEAR = 365.0


class Params(NamedTuple):
    a: float = 0.3          # human bites per mosquito per day
    b: float = 0.55         # P(human infected | infectious bite)
    c: float = 0.5          # P(mosquito infected | bite on infected human)
    g: float = 0.1          # mosquito death rate (per day)
    n: float = 10.0         # mean extrinsic incubation period (days)
    r: float = 1 / 200      # human recovery rate (per day)
    m_bar: float = 2.0      # geometric-mean mosquito density per human
    amp: float = 0.0        # amplitude of log m(t)
    t_peak: float = 30.0    # day of year of the peak of m(t)


K_STAGES = 4                # Erlang stages for the incubation period


def mosquito_density(t, p: Params):
    """m(t) = m_bar * exp(amp * cos(2 pi (t - t_peak) / 365))."""
    return p.m_bar * jnp.exp(p.amp * jnp.cos(2 * jnp.pi * (t - p.t_peak) / YEAR))


def survival_eip(p: Params, k: int = K_STAGES):
    """P(mosquito survives the Erlang(k, n) incubation period) = (kappa/(kappa+g))^k."""
    kappa = k / p.n
    return (kappa / (kappa + p.g)) ** k


def rhs(t, u, p: Params, m=None, k: int = K_STAGES):
    """Right-hand side. u = [x, E_1..E_k, Y, W]; m(t) defaults to the seasonal form."""
    x, E, Y = u[0], u[1:1 + k], u[1 + k]
    mt = mosquito_density(t, p) if m is None else m(t)
    kappa = k / p.n
    S = mt - jnp.sum(E) - Y
    foi = p.a * p.b * Y                     # force of infection on humans
    dx = foi * (1 - x) - p.r * x
    inflow = p.a * p.c * x * S
    dE = jnp.concatenate([jnp.atleast_1d(inflow), kappa * E[:-1]]) - (kappa + p.g) * E
    dY = kappa * E[-1] - p.g * Y
    dW = foi * (1 - x)
    return jnp.concatenate([jnp.atleast_1d(dx), dE, jnp.atleast_1d(dY), jnp.atleast_1d(dW)])


def r0_macdonald(p: Params, m: float | None = None, k: int = K_STAGES):
    """Two-generation (human -> mosquito -> human) number, the classical Macdonald R0."""
    m = p.m_bar if m is None else m
    return m * p.a ** 2 * p.b * p.c * survival_eip(p, k) / (p.r * p.g)


def r0_ngm(p: Params, m: float | None = None, k: int = K_STAGES):
    """Spectral radius of the next-generation matrix = sqrt(Macdonald R0)."""
    return jnp.sqrt(r0_macdonald(p, m, k))


def endemic_equilibrium(p: Params, m: float | None = None, k: int = K_STAGES) -> np.ndarray:
    """Equilibrium for constant m (no W component); disease-free if R0 <= 1."""
    m = p.m_bar if m is None else m
    R = float(r0_macdonald(p, m, k))
    ac_g = p.a * p.c / p.g
    x = max(0.0, (R - 1) / (R + ac_g))
    kappa = k / p.n
    phi = p.a * p.c * x * m / (1 + ac_g * x)          # inflow a c x S
    E = phi * (kappa / (kappa + p.g)) ** np.arange(k) / (kappa + p.g)
    Y = phi * float(survival_eip(p, k)) / p.g
    return np.concatenate([[x], E, [Y]])


def initial_state(p: Params, k: int = K_STAGES) -> jnp.ndarray:
    """Endemic equilibrium for constant m = m_bar, with W = 0."""
    return jnp.asarray(np.concatenate([endemic_equilibrium(p, k=k), [0.0]]))
