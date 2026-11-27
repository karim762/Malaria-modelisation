"""Fixed-step one-step methods, written with jax.lax.scan so they can be
differentiated and used inside the sampler."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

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
