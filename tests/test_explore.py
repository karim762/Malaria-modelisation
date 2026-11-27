import numpy as np

from malaria import explore as ex

rng = np.random.default_rng(0)
N = 228
MONTH = np.arange(N) % 12 + 1


def ar1(phi, n, sd=1.0):
    e = rng.normal(0, sd, n)
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + e[t]
    return z


def test_seasonal_phase_lag_recovers_shift():
    x = np.sin(2 * np.pi * MONTH / 12) + rng.normal(0, 0.05, N)
    y = np.sin(2 * np.pi * (MONTH - 3) / 12) + rng.normal(0, 0.05, N)
    assert ex.seasonal_phase_lag(x, y, MONTH) == 3


def test_prewhitened_ccf_finds_the_true_lag():
    x = 2 * np.sin(2 * np.pi * MONTH / 12) + ar1(0.8, N)
    xa = x - ex.climatology(x, MONTH)[MONTH - 1]
    y = np.zeros(N)
    y[2:] = 0.6 * xa[:-2]
    y += np.cos(2 * np.pi * MONTH / 12) + rng.normal(0, 0.5, N)
    r = ex.prewhitened_ccf(x, y, MONTH)
    assert np.argmax(r) == 2 and r[2] > 0.5
    assert np.all(np.abs(np.delete(r, 2)) < 0.25)


def test_strength_bounds():
    s = np.sin(np.arange(N))
    assert ex.strength(s, np.zeros(N)) == 1.0
    assert ex.strength(np.zeros(N), rng.normal(size=N)) == 0.0


def test_haversine_one_degree_latitude():
    assert abs(ex.haversine_km(34.0, -14.0, 34.0, -15.0) - 111.2) < 0.5
