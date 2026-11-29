import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.handlers import seed, substitute, trace

from malaria import fit, hier
from malaria.data import load_panel

jax.config.update("jax_enable_x64", True)
NAMES = ("Dedza", "Nsanje")       # coolest and one of the warmest districts


@pytest.fixture(scope="module")
def panel():
    return hier.make_panel(load_panel(), NAMES)


def test_vectorised_dynamics_match_single_district(panel):
    d = panel.data
    th = hier.district_thetas(jnp.log(0.1), jnp.array([1.5, 2.0]), jnp.log(jnp.array([0.09, 0.12])),
                              np.log(170.0), 111.0, jnp.array([0.6, 0.3]),
                              jnp.log(jnp.array([20.0, 30.0])), d.temp_ref)
    u = jnp.stack([0.1 * jnp.sin(jnp.arange(228) / 7.0), jnp.zeros(228)])
    rho = jnp.array([0.3, 0.2])
    got = hier.log_median_cases(th, u, rho, 14.0, d, substeps=16)
    for i in range(2):
        di = jax.tree.map(lambda x: x[i], d)
        thi = jax.tree.map(lambda x: x[i], th)
        want = fit.log_median_cases(thi, u[i], rho[i], 14.0, di, substeps=16)
        np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-12)


def test_likelihood_is_sum_over_districts(panel):
    d = panel.data
    rng = np.random.default_rng(0)
    values = {"eta": rng.normal(size=(2, len(hier.HYPER))) * 0.5,
              "eps_year": rng.normal(size=(2, 19)) * 0.5, "nu_m1": 9.0}
    tr = trace(substitute(seed(hier.model, 0), values)).get_trace(panel, substeps=16)
    log_m = tr["log_m"]["value"]
    sigma = np.exp(tr["log_sigma"]["value"])
    phi, nu = tr["phi"]["value"], tr["nu"]["value"]
    want = sum(float(fit.ar1_student_loglik(d.log_y[i] - log_m[i], d.mask[i], phi, sigma[i], nu))
               for i in range(2))
    assert float(tr["log_lik"]["fn"].log_factor) == pytest.approx(want, rel=1e-12)


def test_district_parameters_are_non_centred(panel):
    values = {"eta": np.ones((2, len(hier.HYPER))), "mu_log_R_ref": 1.0, "s_log_R_ref": 0.5,
              "nu_m1": 9.0}
    tr = trace(substitute(seed(hier.model, 1), values)).get_trace(panel, substeps=16)
    np.testing.assert_allclose(tr["log_R_ref"]["value"], [1.5, 1.5])


def test_standardisation_uses_training_months_only():
    p = hier.make_panel(load_panel(), NAMES, train_end="2015-12-01")
    z_train = np.asarray(p.data.z)[:, :132]
    np.testing.assert_allclose(z_train.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(z_train.std(axis=1), 1.0, atol=1e-12)
    assert np.abs(np.asarray(p.data.z)[:, 132:].mean(axis=1)).max() > 1e-6


def test_centred_and_non_centred_parameters_map_to_districts(panel):
    centred = ("beta", "log_sigma", "log_R_ref", "logit_rho")
    tr = trace(substitute(seed(hier.model, 2), {"nu_m1": 9.0})).get_trace(
        panel, substeps=16, centred=centred)
    for j, k in enumerate(k for k in hier.HYPER if k in centred):
        np.testing.assert_allclose(tr[k]["value"], tr["theta"]["value"][:, j])
    for j, k in enumerate(k for k in hier.HYPER if k not in centred):
        np.testing.assert_allclose(tr[k]["value"], tr[f"mu_{k}"]["value"]
                                   + tr[f"s_{k}"]["value"] * tr["eta"]["value"][:, j])
    assert hier.dense_blocks(centred, "merged") == [tuple(hier.GLOBALS) + ("eta", "theta")]
    assert hier.dense_blocks(centred, "blocks") == [tuple(hier.GLOBALS), ("eta",), ("theta",)]
    assert hier.dense_blocks((), "blocks") == [tuple(hier.GLOBALS), ("eta",)]


def test_common_parameter_has_one_value_and_no_spread(panel):
    tr = trace(substitute(seed(hier.model, 3), {"nu_m1": 9.0})).get_trace(
        panel, substeps=16, common=("log_g",))
    assert "s_log_g" not in tr
    assert tr["eta"]["value"].shape == (2, len(hier.HYPER) - 1)
    np.testing.assert_allclose(tr["log_g"]["value"], tr["mu_log_g"]["value"])
    assert "s_log_g" not in hier.global_sites(("log_g",))
