import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from malaria import fit
from malaria import forced as fm
from malaria.mh import adaptive_metropolis

jax.config.update("jax_enable_x64", True)


def test_theta_from_reproduces_reference_r():
    th = fit.theta_from(np.log(0.1), np.log(7.0), np.log(0.12), np.log(150.0), 110.0, 0.5,
                        np.log(14.0), 24.0)
    assert float(fm.macdonald_r0_constant(th, 24.0)) == pytest.approx(7.0, rel=1e-10)


def test_yearly_level_is_centred_and_piecewise_linear():
    eps = jnp.asarray(np.random.default_rng(0).standard_normal(5))
    u = np.asarray(fit.yearly_level(eps, 0.3, 60))
    knots = np.cumsum(0.3 * np.asarray(eps))
    knots -= knots.mean()
    # knots sit at months 5.5, 17.5, ...: months 11 and 12 straddle the midpoint
    assert (u[11] + u[12]) / 2 == pytest.approx((knots[0] + knots[1]) / 2, abs=1e-12)
    assert u[0] == pytest.approx(knots[0]) and u[-1] == pytest.approx(knots[-1])


def test_ar1_student_loglik_matches_direct_sum():
    rng = np.random.default_rng(1)
    resid = rng.standard_normal(30) * 0.2
    valid = np.ones(30, bool)
    valid[[10, 11]] = False
    phi, sigma, nu = 0.6, 0.2, 5.0
    got = float(fit.ar1_student_loglik(jnp.asarray(resid), jnp.asarray(valid), phi, sigma, nu))
    want = stats.t(nu, scale=sigma / np.sqrt(1 - phi ** 2)).logpdf(resid[0])
    for t in range(1, 30):
        if not valid[t]:
            continue
        if valid[t - 1]:
            want += stats.t(nu, scale=sigma).logpdf(resid[t] - phi * resid[t - 1])
        else:
            want += stats.t(nu, scale=sigma / np.sqrt(1 - phi ** 2)).logpdf(resid[t])
    assert got == pytest.approx(want, rel=1e-10)


def test_adaptive_metropolis_recovers_correlated_gaussian():
    mean = jnp.array([1.0, -2.0, 0.5])
    cov = jnp.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 0.5]])
    prec = jnp.linalg.inv(cov)
    log_density = jax.jit(lambda x: -0.5 * (x - mean) @ prec @ (x - mean))
    xs, _, acc = adaptive_metropolis(log_density, jnp.zeros(3), 60_000, jax.random.PRNGKey(0),
                                     t0=2000)
    xs = np.asarray(xs[20_000:])
    assert 0.15 < float(acc) < 0.5
    np.testing.assert_allclose(xs.mean(0), mean, atol=0.08)
    np.testing.assert_allclose(np.cov(xs.T), cov, atol=0.1)
