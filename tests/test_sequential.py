import numpy as np
import pytest

from deliveryexp.sequential import (
    crossing_probability,
    first_crossing,
    msprt_reject,
    obrien_fleming_bounds,
)


def test_single_look_is_the_usual_two_sided_test():
    assert obrien_fleming_bounds(1)[0] == pytest.approx(1.95996, abs=2e-3)


def test_obrien_fleming_matches_published_constant():
    # Jennison & Turnbull (2000), Table 2.3: K = 5, alpha = 0.05 two-sided, C_B = 2.040
    b = obrien_fleming_bounds(5)
    assert b[-1] == pytest.approx(2.040, abs=0.005)
    assert b[0] == pytest.approx(2.040 * np.sqrt(5), abs=0.02)


def test_pocock_constant_from_crossing_probability():
    # Pocock K = 5, alpha = 0.05: constant boundary 2.413
    t = np.arange(1, 6) / 5
    assert crossing_probability(np.full(5, 2.413), t) == pytest.approx(0.05, abs=0.001)


def _null_z_paths(n_reps: int, looks: int, per_look: int, rng):
    x = rng.normal(size=(n_reps, looks, per_look)).sum(2).cumsum(1)
    n = per_look * np.arange(1, looks + 1)
    return x / np.sqrt(n), x / n, 1 / n  # z, mean estimate, variance of the mean


def test_naive_peeking_inflates_false_positives_and_sequential_methods_do_not():
    rng = np.random.default_rng(0)
    z, theta, var = _null_z_paths(20_000, 14, 50, rng)
    naive = (first_crossing(z, np.full(14, 1.96)) >= 0).mean()
    obf = (first_crossing(z, obrien_fleming_bounds(14)) >= 0).mean()
    msprt = (msprt_reject(theta, var, tau2=0.01) >= 0).mean()
    assert naive > 0.15
    assert obf == pytest.approx(0.05, abs=0.006)
    assert msprt <= 0.05 + 0.005


def test_sequential_methods_still_detect_a_real_effect():
    rng = np.random.default_rng(1)
    z, theta, var = _null_z_paths(5000, 14, 50, rng)
    shift = 0.12  # true mean
    n = 50 * np.arange(1, 15)
    z_alt = z + shift * np.sqrt(n)
    theta_alt = theta + shift
    assert (first_crossing(z_alt, obrien_fleming_bounds(14)) >= 0).mean() > 0.8
    assert (msprt_reject(theta_alt, var, tau2=shift**2) >= 0).mean() > 0.6
