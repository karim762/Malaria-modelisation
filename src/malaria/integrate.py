"""Fixed-step one-step methods, written with jax.lax.scan so they can be
differentiated and used inside the sampler."""

from __future__ import annotations

import math
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def euler_step(f, t, u, h):
    return u + h * f(t, u)


def heun_step(f, t, u, h):
    k1 = f(t, u)
    k2 = f(t + h, u + h * k1)
    return u + h / 2 * (k1 + k2)


def rk4_step(f, t, u, h):
    k1 = f(t, u)
    k2 = f(t + h / 2, u + h / 2 * k1)
    k3 = f(t + h / 2, u + h / 2 * k2)
    k4 = f(t + h, u + h * k3)
    return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


METHODS = {"euler": (euler_step, 1), "heun": (heun_step, 2), "rk4": (rk4_step, 4)}


# ---------------------------------------------------------------- ETDRK4

_N_CONTOUR = 32
_ROOTS = jnp.exp(1j * jnp.pi * (jnp.arange(1, _N_CONTOUR + 1) - 0.5) / _N_CONTOUR)


def etd_coefficients(z):
    """phi-type coefficients of ETDRK4 for a vector z = h * diag(L), divided by h.

    Evaluated as means over a circle of radius 1 around each z (Kassam and
    Trefethen, 2005), which avoids the cancellation of the closed forms near 0.
    """
    w = z[..., None] + _ROOTS
    ew = jnp.exp(w)
    q = jnp.mean((jnp.exp(w / 2) - 1) / w, axis=-1).real
    f1 = jnp.mean((-4 - w + ew * (4 - 3 * w + w ** 2)) / w ** 3, axis=-1).real
    f2 = jnp.mean((2 + w + ew * (-2 + w)) / w ** 3, axis=-1).real
    f3 = jnp.mean((-4 - 3 * w - w ** 2 + ew * (4 - w)) / w ** 3, axis=-1).real
    return q, f1, f2, f3


def phi_functions(z, terms: int = 12):
    """phi_1, phi_2, phi_3 of a real array z, phi_k(z) = sum_j z^j / (j + k)!.

    Closed forms for |z| >= 1, Taylor series below (no cancellation); the
    double `where` keeps the gradients finite on both branches.
    """
    small = jnp.abs(z) < 1.0
    zs = jnp.where(small, 0.5, z)                   # safe argument for closed forms
    ez = jnp.exp(zs)
    p1 = (ez - 1) / zs
    p2 = (ez - 1 - zs) / zs ** 2
    p3 = (ez - 1 - zs - zs ** 2 / 2) / zs ** 3
    zt = jnp.where(small, z, 0.0)
    fact = np.array([math.factorial(j) for j in range(terms + 3)], dtype=float)
    powers = zt[..., None] ** np.arange(terms)
    t1 = jnp.sum(powers / fact[1:terms + 1], axis=-1)
    t2 = jnp.sum(powers / fact[2:terms + 2], axis=-1)
    t3 = jnp.sum(powers / fact[3:terms + 3], axis=-1)
    return (jnp.where(small, t1, p1), jnp.where(small, t2, p2), jnp.where(small, t3, p3))


def etdrk4_coefficients(L, h):
    """Everything ETDRK4 needs for a diagonal L and a step h, from the
    phi-functions: q = phi_1(z/2)/2, f1 = phi_1 - 3 phi_2 + 4 phi_3,
    f2 = phi_2 - 2 phi_3, f3 = -phi_2 + 4 phi_3 (Cox and Matthews' expressions
    rewritten; checked against the contour means in the tests)."""
    z = h * L
    p1, p2, p3 = phi_functions(z)
    q = phi_functions(z / 2)[0] / 2
    return jnp.exp(z), jnp.exp(z / 2), q, p1 - 3 * p2 + 4 * p3, p2 - 2 * p3, -p2 + 4 * p3


def etdrk4_step_fixed(f, L, coef, t, u, h):
    """ETDRK4 step with a diagonal L and precomputed coefficients, for when L
    is frozen over several steps."""
    E, E2, q, f1, f2, f3 = coef
    N = lambda s, v: f(s, v) - L * v
    Nu = N(t, u)
    a = E2 * u + h * q * Nu
    Na = N(t + h / 2, a)
    b = E2 * u + h * q * Na
    Nb = N(t + h / 2, b)
    c = E2 * a + h * q * (2 * Nb - Nu)
    Nc = N(t + h, c)
    return E * u + h * (f1 * Nu + 2 * f2 * (Na + Nb) + f3 * Nc)


def etdrk4_step(f, lin, t, u, h):
    """One ETDRK4 step (Cox and Matthews, 2002) for u' = f(t, u).

    lin(t, u) returns a diagonal linear part L, frozen at the start of the step;
    the scheme is applied to u' = L u + N(t, u) with N = f - L u, which is an
    exact rewriting, so it stays a consistent method of order 4 while treating
    the stiff decay in L exactly.
    """
    L = lin(t, u)
    z = h * L
    E, E2 = jnp.exp(z), jnp.exp(z / 2)
    q, f1, f2, f3 = etd_coefficients(z)
    N = lambda s, v: f(s, v) - L * v
    Nu = N(t, u)
    a = E2 * u + h * q * Nu
    Na = N(t + h / 2, a)
    b = E2 * u + h * q * Na
    Nb = N(t + h / 2, b)
    c = E2 * a + h * q * (2 * Nb - Nu)
    Nc = N(t + h, c)
    return E * u + h * (f1 * Nu + 2 * f2 * (Na + Nb) + f3 * Nc)


def solve(f: Callable, u0, t0: float, h: float, n_steps: int, method: str = "rk4"):
    """Integrate u' = f(t, u) with n_steps steps of size h; returns (n_steps+1, dim)."""
    step = METHODS[method][0]

    def body(u, i):
        t = t0 + i * h
        u_next = step(f, t, u, h)
        return u_next, u_next

    _, path = jax.lax.scan(body, u0, jnp.arange(n_steps))
    return jnp.vstack([u0[None, :], path])


def solve_at(f: Callable, u0, t0: float, t_out, substeps: int, method: str = "rk4"):
    """Values at the (evenly spaced) times t_out, with `substeps` steps between them."""
    dt = t_out[1] - t_out[0]
    h = dt / substeps
    n = (len(t_out) - 1) * substeps + round(float((t_out[0] - t0) / h))
    path = solve(f, u0, t0, h, n, method)
    first = round(float((t_out[0] - t0) / h))
    return path[first::substeps]
