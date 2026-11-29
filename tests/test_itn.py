import jax
import numpy as np
import pytest

from malaria import forced as fm
from malaria import itn

jax.config.update("jax_enable_x64", True)

ARGS = dict(phi_b=0.79, kill=0.25, repel=0.45, t_c=3.0, g=0.09)
TH = fm.Theta(alpha=0.09, lam=0.01, g=0.09, r=1 / 177, D=113.0, beta=0.6, tau=20.0)
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
Z = np.sin(2 * np.pi * (np.arange(12) + 0.5) / 12) * 1.2
TEMP = np.full(12, 22.0)


def r0(th):
    return fm.climatological_r0(th, DAYS, Z, TEMP, h=1.0)


def test_observed_use_leaves_the_fit_unchanged():
    f_lam, f_alpha, f_prod, g = itn.net_factors(0.44, 0.44, **ARGS)
    assert (f_lam, f_alpha, f_prod, g) == pytest.approx((1.0, 1.0, 1.0, ARGS["g"]), abs=1e-15)


def test_more_use_lowers_feeding_and_raises_mortality():
    a = itn.net_factors(0.6, 0.44, **ARGS)
    b = itn.net_factors(0.9, 0.44, **ARGS)
    assert 1 > a[0] > b[0] and 1 > a[2] > b[2]
    assert ARGS["g"] < a[3] < b[3]


def test_two_groups_never_give_less_transmission_than_one():
    for u in np.linspace(0, 1, 11):
        s = itn.feeding_success(u, 0.79, 0.25, 0.45)
        assert itn.transmission_factor(u, 0.79, 0.25, 0.45) >= s ** 2 - 1e-15


def test_periodic_r0_is_recomputed_with_the_new_mortality():
    """R0 of the scenario parameters (alpha, lam and g changed) equals the R0 at
    the new g with alpha and lam unchanged, times sqrt(s2): the shortcut used by
    scripts/22_itn_scenarios.py. The change in g alone moves R0."""
    f_lam, f_alpha, f_prod, g_new = itn.net_factors(0.8, 0.44, **ARGS)
    direct = r0(TH._replace(lam=TH.lam * f_lam, alpha=TH.alpha * f_alpha, g=g_new))
    shortcut = r0(TH._replace(g=g_new)) * np.sqrt(f_prod)
    assert direct == pytest.approx(shortcut, rel=1e-8)
    assert r0(TH._replace(g=g_new)) < 0.9 * r0(TH)


def test_threshold_use():
    f = lambda u: 2.0 * (1 - 0.8 * u)
    assert itn.threshold_use(f, 0.4) == pytest.approx(0.625, abs=1e-10)
    assert np.isnan(itn.threshold_use(lambda u: 1.5, 0.4))
    assert itn.threshold_use(lambda u: 0.5, 0.4) == 0.4
