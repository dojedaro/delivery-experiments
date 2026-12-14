import numpy as np
import pytest
import statsmodels.api as sm

from deliveryexp import designs
from deliveryexp.analysis import (
    analyze_customer_ab,
    analyze_switchback,
    analyze_zone,
    switchback_projector,
)
from deliveryexp.config import FEE_CUT, NULL, MarketConfig
from deliveryexp.simulator import build_city, draw_customers, realize, simulate

CFG = MarketConfig(customers_per_zone=400, days_pre=3, days_exp=4)


def _sim(treatment, design, customers, rng):
    city = build_city(CFG)
    return simulate(CFG, city, treatment, customers, design.assign, design.period_of_step,
                    design.bucket_of_step, design.n_buckets, rng)  # fmt: skip


def test_customer_ab_readout_has_every_metric_and_valid_srm():
    rng = np.random.default_rng(0)
    customers = draw_customers(CFG, 3, rng)
    d = designs.customer_ab(CFG, 3)
    rows = analyze_customer_ab(CFG, _sim(FEE_CUT, d, customers, rng), customers, rng)
    assert len(rows) == 3
    for r in rows:
        assert {"orders_lift", "orders_lift_cuped", "eta_min", "late_pp", "cancel_pp"} <= set(r)
        assert r.srm_p == pytest.approx(1.0)
        assert r["orders_lift"].estimate > 0  # a 1,000 KRW fee cut lifts treated orders
        assert r["orders_lift_cuped"].se < r["orders_lift"].se  # pre-period orders predict orders


def test_zone_readout_uses_t_with_few_clusters():
    rng = np.random.default_rng(1)
    customers = draw_customers(CFG, 2, rng)
    d = designs.zone_randomized(CFG, 2, rng)
    rows = analyze_zone(_sim(NULL, d, customers, rng), d, rng)
    assert rows[0]["orders_lift"].df == CFG.n_zones - 2


def test_switchback_orders_effect_matches_statsmodels_dummy_regression():
    rng = np.random.default_rng(2)
    customers = draw_customers(CFG, 2, rng)
    d = designs.switchback(CFG, 2, rng, 120, 20)
    out = _sim(FEE_CUT, d, customers, rng)
    proj, clusters = switchback_projector(CFG, d)
    rows = analyze_switchback(out, d, proj, clusters, np.random.default_rng(9))

    w = CFG.slots_per_day // d.window_slots
    n_periods = CFG.days_exp * w
    zone = np.repeat(np.arange(CFG.n_zones), n_periods)
    period = np.tile(np.arange(n_periods), CFG.n_zones)
    cell = zone * w + period % w
    X_fe = np.zeros((zone.size, CFG.n_zones * w + CFG.days_exp - 1))
    X_fe[np.arange(zone.size), cell] = 1
    day = period // w
    for k in range(1, CFG.days_exp):
        X_fe[day == k, CFG.n_zones * w + k - 1] = 1
    y = out.orders.sum(2)[0].reshape(-1)  # orders are not re-drawn by realize()
    treat = d.assign[0, :, 0, :].reshape(-1).astype(float)
    ref = sm.OLS(y, np.column_stack([treat, X_fe])).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    mean_c = y[treat == 0].mean()
    assert rows[0]["orders_lift"].estimate * mean_c == pytest.approx(ref.params[0], rel=1e-8)
    assert rows[0]["orders_lift"].se * mean_c == pytest.approx(ref.bse[0], rel=1e-6)


def test_realize_is_needed_only_once_per_readout():
    rng = np.random.default_rng(3)
    customers = draw_customers(CFG, 1, rng)
    d = designs.global_world(CFG, 1, False)
    out = _sim(NULL, d, customers, rng)
    real = realize(out, rng)
    assert real.late.sum() == pytest.approx(out.late.sum(), rel=0.1)


def test_matched_pair_intervals_are_calibrated_under_an_iid_null():
    # 16 iid zones with unequal sizes, pairs by a noisy size proxy, no effect: ~95% coverage
    from deliveryexp.analysis import paired_readout
    from deliveryexp.simulator import FIELDS

    rng = np.random.default_rng(11)
    cover = []
    est_all, se_all = [], []
    for _ in range(2000):
        size = np.exp(rng.normal(0, 0.35, 16))
        pre = rng.poisson(400 * size).astype(float)
        orders = rng.poisson(400 * size * np.exp(rng.normal(0, 0.1, 16))).astype(float)
        fields = {
            k: orders * f for k, f in zip(FIELDS, (0.97, 0.97, 0.2, 0.03, 35, 24000, 1800), strict=True)
        }
        order = np.argsort(-pre)
        pair = np.empty(16, int)
        pair[order] = np.arange(16) // 2
        flip = rng.random(8) < 0.5
        treated = np.zeros(16, bool)
        for p in range(8):
            a, b = order[2 * p], order[2 * p + 1]
            treated[a if flip[p] else b] = True
        e = paired_readout(fields, pre, pair, treated)["orders_lift"]
        cover.append(e.covers(0.0))
        est_all.append(e.estimate)
        se_all.append(e.se)
    assert 0.93 <= np.mean(cover) <= 0.97
    assert np.mean(se_all) / np.std(est_all) == pytest.approx(1.0, abs=0.12)
