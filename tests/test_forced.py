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
    assert path[:, : fm.K + 3].min() >= 0 and S.min() >= 0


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


def test_effective_r_is_one_at_the_endemic_equilibrium():
    for temp in (20.0, 24.0, 28.0):
        u = fm.equilibrium(TH, temp)
        assert np.isclose(float(fm.effective_r(TH, u, temp)), 1.0, atol=1e-12)


def test_delayed_incidence():
    rng = np.random.default_rng(0)
    days = jnp.asarray(np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 2) * 1.0)
    z = jnp.asarray(rng.normal(0, 1, 24))
    temp = jnp.full(24, 24.0)
    u0 = fm.equilibrium(TH, 24.0)
    w, _ = fm.simulate_cumulative(TH, days, z, temp, jnp.zeros(24), u0)
    inc, _ = fm.simulate(TH, days, z, temp, jnp.zeros(24), u0)
    # no delay: the monthly increments of W
    assert np.allclose(np.asarray(fm.delayed_incidence(w, days, 0.0))[1:],
                       np.asarray(inc)[1:], rtol=1e-12)
    # 14 days: linear interpolation on the 32-step grid against 512 steps
    w_fine, _ = fm.simulate_cumulative(TH, days, z, temp, jnp.zeros(24), u0, substeps=512)
    d32 = np.asarray(fm.delayed_incidence(w, days, 14.0))[1:]
    d512 = np.asarray(fm.delayed_incidence(w_fine, days, 14.0))[1:]
    assert np.max(np.abs(d32 / d512 - 1)) < 2e-3


def test_periodic_density_matches_fitted_dynamics():
    """The (H, M) used for the climatological R0 is the periodic orbit of the
    ETDRK4 model that is fitted, with H varying inside each month."""
    th = TH._replace(tau=20.0)
    days = jnp.asarray([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
    z = jnp.asarray(np.sin(2 * np.pi * (np.arange(12) + 0.5) / 12) * 1.2)
    temp = jnp.full(12, 24.0)
    tg, H, M = fm.periodic_breeding_and_density(th, days, z)
    u = fm.equilibrium(th, 24.0)
    for _ in range(15):
        _, u = fm.simulate(th, days, z, temp, jnp.zeros(12), u)
    starts = np.concatenate([[0.0], np.cumsum(days)])[:-1]
    for j in range(12):
        u_j = u if j == 0 else fm.simulate(th, days[:j], z[:j], temp[:j], jnp.zeros(j), u)[1]
        i = int(np.argmin(np.abs(tg - starts[j])))
        assert float(u_j[fm.K + 3]) == pytest.approx(H[i], abs=1e-6)
        assert float(u_j[fm.K + 2]) == pytest.approx(M[i], rel=1e-6)
    # H is not constant within a month
    first = tg < 31
    assert np.ptp(H[first]) > 0.05
