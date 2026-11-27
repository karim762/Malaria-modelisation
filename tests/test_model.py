import jax
import jax.numpy as jnp
import numpy as np
import pytest

from malaria.integrate import METHODS, solve
from malaria.model import (K_STAGES, Params, endemic_equilibrium, r0_macdonald, r0_ngm,
                           rhs, survival_eip)
from malaria.periodic import macdonald_matrices, macdonald_periodic_r0, periodic_r0


@pytest.mark.parametrize("m_bar", [0.05, 0.3, 2.0])
def test_endemic_equilibrium_is_a_fixed_point(m_bar):
    p = Params(m_bar=m_bar)
    u = np.concatenate([endemic_equilibrium(p), [0.0]])
    du = np.asarray(rhs(0.0, jnp.asarray(u), p))
    assert np.max(np.abs(du[:-1])) < 1e-14


def test_disease_free_below_threshold():
    p = Params(m_bar=0.01)
    assert r0_macdonald(p) < 1
    assert np.all(endemic_equilibrium(p) == 0)


def test_ngm_spectral_radius():
    p = Params(m_bar=0.3)
    F, V = macdonald_matrices(p)
    K = F(0.0) @ np.linalg.inv(V(0.0))
    assert np.isclose(np.max(np.abs(np.linalg.eigvals(K))), float(r0_ngm(p)), rtol=1e-12)


def test_erlang_survival_tends_to_exponential():
    p = Params()
    assert np.isclose(float(survival_eip(p, k=10_000)), np.exp(-p.g * p.n), rtol=1e-3)
    assert float(survival_eip(p, k=1)) > float(survival_eip(p, k=4)) > np.exp(-p.g * p.n)


def test_invariant_region():
    p = Params(m_bar=0.5, amp=1.5)
    u0 = jnp.zeros(K_STAGES + 3).at[0].set(0.9)
    path = np.asarray(solve(jax.jit(lambda t, u: rhs(t, u, p)), u0, 0.0, 1.0, 3 * 365))
    x, inf_mosq = path[:, 0], path[:, 1:K_STAGES + 2].sum(1)
    m = p.m_bar * np.exp(p.amp * np.cos(2 * np.pi * (np.arange(len(x)) - p.t_peak) / 365))
    assert x.min() >= 0 and x.max() <= 1
    assert path[:, 1:].min() >= 0
    assert np.all(inf_mosq <= m + 1e-12)


@pytest.mark.parametrize("name", list(METHODS))
def test_observed_order(name):
    order = METHODS[name][1]
    f = lambda t, u: jnp.stack([-u[0] + jnp.cos(t)])
    exact = lambda t: 0.5 * (np.cos(t) + np.sin(t)) + 0.5 * np.exp(-t)
    errs = []
    for h in (0.1, 0.05, 0.025):
        path = solve(f, jnp.array([1.0]), 0.0, h, int(round(2.0 / h)), name)
        errs.append(abs(float(path[-1, 0]) - exact(2.0)))
    slope = np.log(errs[0] / errs[-1]) / np.log(4)
    assert abs(slope - order) < 0.15


def test_periodic_r0_constant_coefficients():
    p = Params(m_bar=0.3)
    assert np.isclose(macdonald_periodic_r0(p, h=1.0), float(r0_ngm(p)), rtol=1e-6)


def test_periodic_r0_scalar_is_the_mean():
    beta = lambda t: np.array([[0.3 * (1 + 0.8 * np.cos(2 * np.pi * t / 365))]])
    gamma = lambda t: np.array([[0.2]])
    assert np.isclose(periodic_r0(beta, gamma, 365.0, h=1.0), 1.5, rtol=1e-6)
