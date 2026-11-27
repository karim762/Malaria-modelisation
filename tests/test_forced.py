import jax
import jax.numpy as jnp
import numpy as np
import pytest

from malaria import forced as fm
from malaria.integrate import etdrk4_step, rk4_step

TH = fm.Theta(alpha=0.06, lam=0.05, g=0.15, r=1 / 140, D=111.0, beta=0.8)


def months(n, value):
    return jnp.full(n, value)


@pytest.mark.parametrize("method", ["etdrk4", "rk4"])
def test_equilibrium_is_preserved(method):
    u = fm.equilibrium(TH, 24.0)
    _, u_end = fm.simulate(TH, months(24, 30.4), months(24, 0.0), months(24, 24.0),
                           months(24, 0.0), u, method)
    assert float(jnp.max(jnp.abs(u_end[:-1] - u[:-1]))) < 1e-12


def test_incidence_at_equilibrium_equals_recoveries():
    u = fm.equilibrium(TH, 24.0)
    inc, _ = fm.simulate(TH, months(3, 30.0), months(3, 0.0), months(3, 24.0),
                         months(3, 0.0), u)
    assert np.allclose(np.asarray(inc), TH.r * float(u[0]) * 30.0, rtol=1e-10)


def test_invariant_region_under_extreme_forcing():
    rng = np.random.default_rng(3)
    n = 240
    z = jnp.asarray(rng.normal(0, 1.5, n))
    temp = jnp.asarray(rng.uniform(12, 32, n))
    th = TH._replace(beta=1.0)

    def body(u, inp):
        u_new, _ = fm.month_step(u, inp, th)
        return u_new, u_new

    _, path = jax.lax.scan(body, fm.equilibrium(th, 24.0),
                           (months(n, 30.4), z, temp, months(n, 0.0)))
    path = np.asarray(path)
    S = path[:, fm.K + 2] - path[:, 1:fm.K + 1].sum(1) - path[:, fm.K + 1]
    assert path[:, 0].min() >= 0 and path[:, 0].max() <= 1
    assert path[:, :-1].min() >= 0 and S.min() >= 0


def test_climatological_r0_constant_inputs():
    r0 = fm.climatological_r0(TH, np.full(12, 30.4), np.zeros(12), np.full(12, 24.0), h=1.0)
    assert np.isclose(r0, np.sqrt(float(fm.macdonald_r0_constant(TH, 24.0))), rtol=1e-6)


def test_etdrk4_order_and_stiff_stability():
    f = lambda t, u: -u + jnp.cos(t) - 0.1 * u ** 2
    lin = lambda t, u: -jnp.ones_like(u)
    exact = 0.27503571830646695  # solve_ivp, rtol 1e-13, at t = 2 from u(0) = 1

    def run(h):
        u = jnp.array([1.0])
        for i in range(int(round(2 / h))):
            u = etdrk4_step(f, lin, i * h, u, h)
        return float(u[0])

    errs = [abs(run(h) - exact) for h in (0.2, 0.1, 0.05)]
    assert abs(np.log(errs[0] / errs[2]) / np.log(4) - 4) < 0.3

    fs = lambda t, u: -200 * u + jnp.cos(t)
    ls = lambda t, u: -200 * jnp.ones_like(u)
    u_etd = u_rk = jnp.array([1.0])
    for i in range(20):
        u_etd = etdrk4_step(fs, ls, i * 0.1, u_etd, 0.1)
        u_rk = rk4_step(fs, i * 0.1, u_rk, 0.1)
    assert abs(float(u_etd[0])) < 0.01 and abs(float(u_rk[0])) > 1e10
