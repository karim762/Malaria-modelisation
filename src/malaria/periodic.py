"""Basic reproduction number of a periodic system (Bacaer and Guernaoui, 2006).

For the linearisation dX/dt = (F(t) - V(t)) X at the disease-free state, with
F the T-periodic new-infection matrix and V the transition matrix, R0 is the
spectral radius of the next-generation operator on T-periodic functions. It is
the unique R > 0 such that the monodromy matrix of

    dX/dt = (F(t) / R - V(t)) X

has spectral radius 1 (Bacaer 2007). rho(R) is decreasing in R, so R0 is
found by bisection on log R.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .model import YEAR, K_STAGES, Params, mosquito_density


def monodromy(A: Callable[[float], np.ndarray], period: float, h: float) -> np.ndarray:
    """Fundamental matrix at t = period of Phi' = A(t) Phi, Phi(0) = I (RK4)."""
    n = round(period / h)
    h = period / n
    phi = np.eye(A(0.0).shape[0])
    for i in range(n):
        t = i * h
        k1 = A(t) @ phi
        k2 = A(t + h / 2) @ (phi + h / 2 * k1)
        k3 = A(t + h / 2) @ (phi + h / 2 * k2)
        k4 = A(t + h) @ (phi + h * k3)
        phi = phi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return phi


def spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def periodic_r0(F: Callable[[float], np.ndarray], V: Callable[[float], np.ndarray],
                period: float, h: float = 0.5, tol: float = 1e-10,
                guess: float = 1.0) -> float:
    def rho(R):
        return spectral_radius(monodromy(lambda t: F(t) / R - V(t), period, h))

    # bracket by doubling from the guess, so that the monodromy never overflows
    lo = hi = guess
    while rho(hi) > 1:
        lo, hi = hi, 2 * hi
    while rho(lo) < 1:
        lo, hi = lo / 2, lo
    while np.log(hi / lo) > tol:
        mid = np.sqrt(lo * hi)
        if rho(mid) > 1:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def macdonald_matrices(p: Params, k: int = K_STAGES, m: Callable | None = None):
    """F(t) and V for the infected compartments (x, E_1..E_k, Y)."""
    d = k + 2
    kappa = k / p.n
    mfun = (lambda t: float(mosquito_density(t, p))) if m is None else m

    V = np.zeros((d, d))
    V[0, 0] = p.r
    for i in range(1, k + 1):
        V[i, i] = kappa + p.g
        if i > 1:
            V[i, i - 1] = -kappa
    V[k + 1, k + 1] = p.g
    V[k + 1, k] = -kappa

    def F(t):
        out = np.zeros((d, d))
        out[0, k + 1] = p.a * p.b          # infectious mosquitoes infect humans
        out[1, 0] = p.a * p.c * mfun(t)    # infected humans infect mosquitoes
        return out

    return F, (lambda t: V)


def macdonald_periodic_r0(p: Params, k: int = K_STAGES, h: float = 0.5) -> float:
    """Bacaer's R0 for the seasonal model (one-generation scale, like r0_ngm)."""
    from .model import r0_ngm
    F, V = macdonald_matrices(p, k)
    return periodic_r0(F, V, YEAR, h, guess=float(r0_ngm(p, mean_density(p), k)))


def mean_density(p: Params, n: int = 3650) -> float:
    t = np.linspace(0, YEAR, n, endpoint=False)
    return float(np.mean(mosquito_density(t, p)))
