import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from deliveryexp.stats import (
    FixedEffectsProjector,
    cuped,
    diff_in_means,
    mde,
    ols_cluster,
    power_at,
    ratio_metric,
    ratio_metric_diff,
    relative_lift,
    sample_size_per_arm,
    srm_test,
)


def test_diff_in_means_matches_welch_t_test():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 2.0, 400), rng.normal(0.7, 1.0, 300)
    est = diff_in_means(a, b)
    assert est.estimate == pytest.approx(a.mean() - b.mean())
    welch = sps.ttest_ind(a, b, equal_var=False)
    assert est.estimate / est.se == pytest.approx(welch.statistic)
    assert est.ci_low < est.estimate < est.ci_high


def test_known_answer_difference_is_covered_about_95_percent():
    rng = np.random.default_rng(1)
    hits = [diff_in_means(rng.normal(0.3, 1, 200), rng.normal(0, 1, 200)).covers(0.3) for _ in range(2000)]
    assert 0.93 < np.mean(hits) < 0.97


def test_relative_lift_delta_method_matches_bootstrap():
    rng = np.random.default_rng(2)
    t = rng.poisson(2.2, 3000).astype(float)
    c = rng.poisson(2.0, 3000).astype(float)
    est = relative_lift(t, c)
    assert est.estimate == pytest.approx(t.mean() / c.mean() - 1)
    boot = [rng.choice(t, t.size).mean() / rng.choice(c, c.size).mean() - 1 for _ in range(3000)]
    assert est.se == pytest.approx(np.std(boot), rel=0.08)


def test_ratio_metric_delta_method_matches_bootstrap():
    rng = np.random.default_rng(3)
    orders = rng.poisson(3, 2000).astype(float)
    eta = orders * 30 + rng.normal(0, 6, 2000) * np.sqrt(orders) + orders * rng.normal(0, 4, 2000)
    r, var = ratio_metric(eta, orders)
    assert r == pytest.approx(eta.sum() / orders.sum())
    idx = rng.integers(0, 2000, (3000, 2000))
    boot = eta[idx].sum(1) / orders[idx].sum(1)
    assert np.sqrt(var) == pytest.approx(boot.std(), rel=0.08)


def test_ratio_metric_naive_per_order_se_is_too_small_when_units_are_clustered():
    # customers have persistent ETA offsets, so orders within a customer are correlated
    rng = np.random.default_rng(4)
    orders = rng.poisson(5, 1000).astype(float)
    eta = orders * (30 + rng.normal(0, 8, 1000))
    _, var = ratio_metric(eta, orders)
    naive_se = (eta / np.maximum(orders, 1)).std() / np.sqrt(orders.sum())
    assert np.sqrt(var) > 1.5 * naive_se


def test_ratio_metric_diff_has_zero_effect_under_null():
    rng = np.random.default_rng(5)
    p = []
    for _ in range(500):
        o1, o2 = rng.poisson(2, 500), rng.poisson(2, 500)
        late1, late2 = rng.binomial(o1, 0.2), rng.binomial(o2, 0.2)
        p.append(ratio_metric_diff(late1, o1, late2, o2).p_value)
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.08


def test_cuped_reduces_variance_and_keeps_the_mean():
    rng = np.random.default_rng(6)
    x = rng.gamma(0.8, 2.5, 5000)
    y = 0.9 * x + rng.normal(0, 1, 5000)
    adj = cuped(y, x)
    rho = np.corrcoef(x, y)[0, 1]
    assert adj.mean() == pytest.approx(y.mean())
    assert adj.var() == pytest.approx(y.var() * (1 - rho**2), rel=1e-6)


def test_cuped_does_not_bias_a_known_effect():
    rng = np.random.default_rng(7)
    raw, adj = [], []
    for _ in range(400):
        x = rng.gamma(1, 1, 2000)
        treat = rng.random(2000) < 0.5
        y = x + rng.normal(0, 0.5, 2000) + 0.1 * treat
        a = cuped(y, x)
        raw.append(y[treat].mean() - y[~treat].mean())
        adj.append(a[treat].mean() - a[~treat].mean())
    assert np.mean(adj) == pytest.approx(0.1, abs=0.005)
    assert np.var(adj) < 0.3 * np.var(raw)


def test_ols_cluster_matches_statsmodels():
    rng = np.random.default_rng(8)
    g = np.repeat(np.arange(40), 25)
    x = rng.normal(size=1000) + rng.normal(size=40)[g]
    y = 1 + 0.5 * x + rng.normal(size=40)[g] + rng.normal(size=1000)
    X = np.column_stack([np.ones(1000), x])
    beta, se = ols_cluster(y, X, g)
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    np.testing.assert_allclose(beta, ref.params, rtol=1e-8)
    np.testing.assert_allclose(se, ref.bse, rtol=1e-8)


def test_fixed_effects_projector_matches_dummy_regression():
    rng = np.random.default_rng(9)
    n_zone, n_period = 6, 40
    zone = np.repeat(np.arange(n_zone), n_period)
    period = np.tile(np.arange(n_period), n_zone)
    day = period // 4
    fe = np.zeros((zone.size, n_zone + 10))
    fe[np.arange(zone.size), zone] = 1
    fe[np.arange(zone.size), n_zone + day] = 1
    d = (rng.random((zone.size, 3)) < 0.5).astype(float)
    y = 2 * zone[:, None] + day[:, None] + 0.7 * d + rng.normal(size=(zone.size, 3))
    clusters = zone * 10 + day
    beta, se, g = FixedEffectsProjector(fe).effect(y, d, clusters)
    for r in range(3):
        X = np.column_stack([d[:, r], fe[:, :-1]])  # drop one dummy: collinear with the zone set
        ref = sm.OLS(y[:, r], X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
        assert beta[r] == pytest.approx(ref.params[0], rel=1e-8)
        assert se[r] == pytest.approx(ref.bse[0], rel=1e-8)
    assert g == 60


def test_srm_detects_a_broken_split():
    assert srm_test(np.array([10_000, 10_050]))[1] > 0.5
    assert srm_test(np.array([10_000, 10_600]))[1] < 0.001
    assert srm_test(np.array([2000, 1000]), np.array([2, 1]))[1] > 0.5


def test_power_and_mde_are_consistent():
    se = 0.01
    effect = mde(se)
    assert effect == pytest.approx((1.959964 + 0.841621) * se, rel=1e-5)
    assert power_at(effect, se) == pytest.approx(0.8, abs=0.001)
    n = sample_size_per_arm(sd=1.0, effect=0.1)
    assert n == pytest.approx(1569.8, rel=1e-3)  # textbook 2 * (2.8016 / 0.1)^2
