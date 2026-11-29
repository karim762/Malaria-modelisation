import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from malaria import fit
from malaria import forecast as fc
from malaria.data import load_panel

jax.config.update("jax_enable_x64", True)


def test_cut_panel_has_no_month_after_origin_and_no_2023_projection():
    panel = load_panel()
    cut = fc.cut_panel(panel, "2020-01-01")
    assert cut["date"].max() < np.datetime64("2020-01-01")
    full = panel[panel["date"] < np.datetime64("2020-01-01")]
    # identical before the 2018 census, different after (no 2023 anchor)
    early = cut["date"] < np.datetime64("2018-08-01")
    np.testing.assert_allclose(cut["pop"][early], full["pop"][early], rtol=1e-12)
    assert np.abs(cut["pop"][~early].to_numpy() / full["pop"][~early].to_numpy() - 1).max() > 1e-4


def test_yearly_level_forecast_keeps_training_values_and_is_continuous():
    rng = np.random.default_rng(0)
    eps = jnp.asarray(rng.normal(size=15))
    n_train, n_total = 180, 192
    u = fc.yearly_level_forecast(eps, 0.3, n_train, n_total, jnp.asarray(rng.normal(size=3)))
    np.testing.assert_allclose(u[:n_train], fit.yearly_level(eps, 0.3, n_train), atol=1e-14)
    assert abs(float(u[n_train] - u[n_train - 1])) < 0.3
    # zero future innovations: the level stays at the last knot
    u0 = fc.yearly_level_forecast(eps, 0.3, n_train, n_total, jnp.zeros(3))
    np.testing.assert_allclose(u0[n_train:], u0[n_train - 1], atol=1e-14)


def test_crps_formulas():
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 1.2, 200_000)
    assert fc.crps_samples(x, 1.0) == pytest.approx(fc.crps_gaussian(0.3, 1.2, 1.0), rel=5e-3)
    # Gaussian closed form against the integral of (F - 1{y <= .})^2
    f = lambda t: (stats.norm.cdf(t, 0.3, 1.2) - (t >= 1.0)) ** 2  # noqa: E731
    val = integrate.quad(f, -20, 1.0)[0] + integrate.quad(f, 1.0, 20)[0]
    assert fc.crps_gaussian(0.3, 1.2, 1.0) == pytest.approx(val, rel=1e-8)


def test_seasonal_naive_uses_last_year():
    y = np.arange(1, 37, dtype=float)
    draws = fc.seasonal_naive(y, 12, 50, np.random.default_rng(2))
    diffs = np.log1p(y[12:]) - np.log1p(y[:-12])
    for h in range(12):
        assert set(np.round(draws[:, h] - np.log1p(y[24 + h]), 12)) <= set(np.round(diffs, 12))
