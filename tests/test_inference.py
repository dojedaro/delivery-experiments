import itertools

import numpy as np
import pytest
import statsmodels.api as sm

from deliveryexp.analysis import cluster_matrix, cr2_scores, fwl_effects, ri_test, switchback_readout
from deliveryexp.config import FEE_CUT, MarketConfig
from deliveryexp.experiments import RunSpec, ground_truth, run_design
from deliveryexp.simulator import FIELDS, build_city
from deliveryexp.stats import FixedEffectsProjector


def _toy_outcomes(rng, n: int) -> dict[str, np.ndarray]:
    """Positive window totals for every field the switchback readout needs, (n, 1)."""
    orders = rng.poisson(40, n).astype(float) + 1
    return {
        "orders": orders[:, None],
        "completed": orders[:, None] * 0.97,
        "late": rng.binomial(orders.astype(int), 0.2)[:, None].astype(float),
        "cancels": rng.binomial(orders.astype(int), 0.03)[:, None].astype(float),
        "eta_sum": (orders * (35 + rng.normal(0, 3, n)))[:, None],
        "gmv": (orders * 24000)[:, None],
        "contribution": (orders * 1800)[:, None],
    }


def test_randomization_inference_is_exact_when_every_assignment_is_enumerated():
    # 10 windows, one zone, intercept-only fixed effect, each window its own cluster.
    rng = np.random.default_rng(0)
    n = 10
    proj = FixedEffectsProjector(np.ones((n, 1)))
    cmat = cluster_matrix(np.arange(n))
    corr = n / (n - 1) * (n - 1) / (n - 2)
    ys = _toy_outcomes(rng, n)
    assert set(ys) == set(FIELDS)
    allz = np.array([a for a in itertools.product([0.0, 1.0], repeat=n) if 2 <= sum(a) <= n - 2]).T
    fit = fwl_effects(proj, cmat, ys, allz)
    stats = switchback_readout(fit.beta, fit.score, fit.mean_c, corr)
    for name in ("orders_lift", "eta_min", "late_pp"):
        est, se = stats[name]
        p = np.array([ri_test(est[i], se[i], est, se)[0] for i in range(est.size)])
        # under the sharp null every enumerated assignment is equally likely to be the observed one
        for alpha in (0.01, 0.05, 0.1, 0.2):
            assert np.mean(p <= alpha) <= alpha + 1e-9


def test_randomization_inference_p_values_are_uniform_under_the_null_with_few_clusters():
    # 6 day-clusters of 4 windows with a strong shared day shock
    rng = np.random.default_rng(1)
    days, per_day = 6, 4
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    proj = FixedEffectsProjector(np.ones((n, 1)))
    cmat = cluster_matrix(day)
    corr = days / (days - 1) * (n - 1) / (n - 2)
    p_ri = []
    for _ in range(400):
        ys = _toy_outcomes(rng, n)
        shock = np.exp(rng.normal(0, 0.4, days))[day][:, None]
        ys = {k: v * shock for k, v in ys.items()}
        d_obs = (rng.random((n, 1)) < 0.5).astype(float)
        if d_obs.sum() in (0, n):
            continue
        fit = fwl_effects(proj, cmat, ys, d_obs)
        est, se = switchback_readout(fit.beta, fit.score, fit.mean_c, corr)["orders_lift"]
        draws = (rng.random((n, 300)) < 0.5).astype(float)
        draws = draws[:, (draws.sum(0) > 0) & (draws.sum(0) < n)]
        pf = fwl_effects(proj, cmat, ys, draws)
        est_p, se_p = switchback_readout(pf.beta, pf.score, pf.mean_c, corr)["orders_lift"]
        p_ri.append(ri_test(est[0], se[0], est_p, se_p)[0])
    p_ri = np.array(p_ri)
    assert 0.02 < np.mean(p_ri < 0.05) < 0.09
    assert 0.07 < np.mean(p_ri < 0.1) < 0.14


def test_cr2_with_singleton_clusters_equals_hc2():
    rng = np.random.default_rng(2)
    n = 60
    d = (rng.random(n) < 0.4).astype(float)
    y = 1 + 0.5 * d + rng.normal(0, 1 + d, n)
    proj = FixedEffectsProjector(np.ones((n, 1)))
    cmat = cluster_matrix(np.arange(n))
    fit = fwl_effects(proj, cmat, {"y": y[:, None]}, d[:, None])
    score = cr2_scores(proj, cmat, fit.dt[:, 0], fit.sdd[0], {"y": fit.resid["y"][:, 0]})["y"]
    ref = sm.OLS(y, np.column_stack([np.ones(n), d])).fit(cov_type="HC2")
    assert np.sqrt((score**2).sum()) == pytest.approx(ref.bse[1], rel=1e-8)


def test_customer_ab_overstates_orders_and_misses_eta_under_congestion():
    # the headline direction, at a reduced but congested scale (fast enough for CI)
    cfg = MarketConfig(customers_per_zone=400, days_pre=2, days_exp=4)
    city = build_city(cfg)
    spec = RunSpec(n_reps=30, n_reps_truth=30, chunk=30, base_seed=7)
    truth = ground_truth(cfg, city, FEE_CUT, spec)["estimand"]
    rows = run_design(cfg, city, FEE_CUT, "customer", spec)
    lift = np.mean([r["orders_lift"].estimate for r in rows])
    eta = np.mean([r["eta_min"].estimate for r in rows])
    assert truth["eta_min"] > 1.5  # the fee cut congests couriers
    assert lift > truth["orders_lift"] + 0.01  # the A/B test overstates the order lift
    assert eta < truth["eta_min"] - 1.0  # and misses most of the delivery-time cost
