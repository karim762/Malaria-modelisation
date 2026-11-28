"""Adaptive Metropolis (Haario, Saksman and Tamminen, 2001), written by hand.

Random-walk Metropolis whose Gaussian proposal covariance is the running
covariance of the chain, scaled by 2.38^2 / d (Gelman, Roberts and Gilks,
1996), plus a small multiple of the identity so that it never degenerates.
Adaptation starts after `t0` iterations. The running mean and covariance are
updated recursively, so the whole chain runs inside jax.lax.scan.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp


class AMState(NamedTuple):
    x: jnp.ndarray
    logp: jnp.ndarray
    mean: jnp.ndarray
    cov: jnp.ndarray
    n: jnp.ndarray
    accepted: jnp.ndarray


def adaptive_metropolis(log_density: Callable, x0, n_iter: int, key,
                        t0: int = 1000, cov0=None, eps: float = 1e-6):
    d = x0.shape[0]
    sd = 2.38 ** 2 / d
    cov0 = jnp.eye(d) * 0.01 if cov0 is None else cov0
    state = AMState(x=x0, logp=log_density(x0), mean=x0, cov=jnp.zeros((d, d)),
                    n=jnp.array(1.0), accepted=jnp.array(0))

    def step(s: AMState, k):
        k_prop, k_acc = jax.random.split(k)
        adapt = s.n > t0
        C = jnp.where(adapt, sd * s.cov + sd * eps * jnp.eye(d), cov0)
        prop = s.x + jnp.linalg.cholesky(C) @ jax.random.normal(k_prop, (d,))
        lp_prop = log_density(prop)
        log_u = jnp.log(jax.random.uniform(k_acc))
        accept = jnp.isfinite(lp_prop) & (log_u < lp_prop - s.logp)
        x = jnp.where(accept, prop, s.x)
        logp = jnp.where(accept, lp_prop, s.logp)
        # recursive mean and covariance (Welford)
        n = s.n + 1
        delta = x - s.mean
        mean = s.mean + delta / n
        cov = s.cov + (jnp.outer(delta, x - mean) - s.cov) / n
        new = AMState(x=x, logp=logp, mean=mean, cov=cov, n=n,
                      accepted=s.accepted + accept.astype(int))
        return new, (x, logp)

    final, (xs, lps) = jax.lax.scan(step, state, jax.random.split(key, n_iter))
    return xs, lps, final.accepted / n_iter
