from dataclasses import replace

import numpy as np
import pytest

from deliveryexp import designs
from deliveryexp.config import BATCHING, FEE_CUT, NULL, MarketConfig
from deliveryexp.simulator import (
    build_city,
    customer_table,
    demand_curve,
    draw_customers,
    grid_neighbourhood,
    pool_capacity,
    realize,
    simulate,
)

# a small, fast city for tests: 3 pre days + 4 experiment days
CFG = MarketConfig(customers_per_zone=400, days_pre=3, days_exp=4)


def _run(treatment, design_fn, n_reps=6, seed=0, cfg=CFG):
    rng = np.random.default_rng(seed)
    city = build_city(cfg)
    customers = draw_customers(cfg, n_reps, rng)
    d = design_fn(cfg, n_reps)
    out = simulate(
        cfg, city, treatment, customers, d.assign, d.period_of_step, d.bucket_of_step, d.n_buckets, rng
    )
    return out, customers, d


def test_demand_curve_has_lunch_and_dinner_peaks():
    curve = demand_curve(CFG)
    assert curve.sum() == pytest.approx(1.0)
    hours = 10 + (np.arange(curve.size) + 0.5) * CFG.slot_minutes / 60
    assert 11.5 < hours[np.argmax(np.where(hours < 15, curve, 0))] < 13
    assert 18 < hours[np.argmax(curve)] < 19.5


def test_pooling_conserves_capacity_and_moves_it_toward_load():
    nb = grid_neighbourhood(4, 4)
    assert nb.sum() == 16 + 2 * 24  # self + each of the 24 grid edges counted twice
    rng = np.random.default_rng(0)
    cap = rng.uniform(5, 10, (3, 16))
    load = rng.uniform(0, 20, (3, 16))
    eff = pool_capacity(load, cap, nb, 0.2)
    np.testing.assert_allclose(eff.sum(1), cap.sum(1))
    load2 = load.copy()
    load2[:, 5] += 50  # a demand spike in one zone pulls floaters in from its neighbours
    eff2 = pool_capacity(load2, cap, nb, 0.2)
    assert np.all(eff2[:, 5] > eff[:, 5])
    assert np.all(eff2[:, [1, 4, 6, 9]] <= eff[:, [1, 4, 6, 9]] + 1e-12)


def test_simulation_is_reproducible_from_the_seed():
    a, _, _ = _run(FEE_CUT, designs.customer_ab, seed=3)
    b, _, _ = _run(FEE_CUT, designs.customer_ab, seed=3)
    np.testing.assert_array_equal(a.orders, b.orders)
    np.testing.assert_array_equal(a.eta_sum, b.eta_sum)


def test_null_treatment_equals_control_world_exactly():
    a, _, _ = _run(NULL, lambda c, n: designs.global_world(c, n, True), seed=4)
    b, _, _ = _run(NULL, lambda c, n: designs.global_world(c, n, False), seed=4)
    np.testing.assert_array_equal(a.orders, b.orders)


def test_customer_table_conserves_orders():
    out, customers, _ = _run(FEE_CUT, designs.customer_ab)
    tab = customer_table(CFG, out, customers, designs.EXP, "exp", np.random.default_rng(1))
    np.testing.assert_array_equal(tab.orders.sum(-1), out.orders[..., designs.EXP])
    assert np.all(tab.late <= tab.orders) and np.all(tab.cancels <= tab.orders)


def test_realized_outcomes_stay_within_orders_and_keep_basket_value():
    out, _, _ = _run(FEE_CUT, designs.customer_ab)
    real = realize(out, np.random.default_rng(2))
    assert np.all(real.late <= real.orders) and np.all(real.cancels <= real.orders)
    np.testing.assert_allclose(real.completed, real.orders - real.cancels)
    m = (out.completed > 0) & (real.completed > 0)
    np.testing.assert_allclose(real.gmv[m] / real.completed[m], out.gmv[m] / out.completed[m])


def test_more_demand_means_longer_deliveries():
    # monotone congestion: same seed, more customers per courier -> higher ETA and utilization
    lo, _, _ = _run(NULL, lambda c, n: designs.global_world(c, n, False), seed=5)
    busy_cfg = replace(CFG, sessions_per_customer_day=CFG.sessions_per_customer_day * 1.3)
    rng = np.random.default_rng(5)
    city = build_city(CFG)  # same couriers, planned for the original demand
    customers = draw_customers(busy_cfg, 6, rng)
    d = designs.global_world(busy_cfg, 6, False)
    hi = simulate(busy_cfg, city, NULL, customers, d.assign, d.period_of_step, d.bucket_of_step, 2, rng)
    e = designs.EXP
    eta_lo = lo.eta_sum[..., e].sum() / lo.orders[..., e].sum()
    eta_hi = hi.eta_sum[..., e].sum() / hi.orders[..., e].sum()
    assert eta_hi > eta_lo + 1.0
    assert (
        hi.served[..., e].sum() / hi.capacity[..., e].sum()
        > lo.served[..., e].sum() / lo.capacity[..., e].sum()
    )


def test_fee_cut_raises_orders_and_eta_in_the_treated_world():
    c, _, _ = _run(NULL, lambda cf, n: designs.global_world(cf, n, False), seed=6, n_reps=10)
    t, _, _ = _run(FEE_CUT, lambda cf, n: designs.global_world(cf, n, True), seed=6, n_reps=10)
    e = designs.EXP
    assert t.orders[..., e].sum() > 1.04 * c.orders[..., e].sum()
    assert t.eta_sum[..., e].sum() / t.orders[..., e].sum() > c.eta_sum[..., e].sum() / c.orders[..., e].sum()


def test_customer_ab_spills_over_onto_control_customers():
    # control customers in a customer A/B order less than in an all-control world (congestion)
    c, _, _ = _run(NULL, lambda cf, n: designs.global_world(cf, n, False), seed=7, n_reps=12)
    ab, _, _ = _run(FEE_CUT, designs.customer_ab, seed=7, n_reps=12)
    e = designs.EXP
    ctrl_world = c.orders[:, :, 0, e].sum()
    ctrl_in_ab = ab.orders[:, :, 0, e].sum()
    eta_world = c.eta_sum[:, :, 0, e].sum() / ctrl_world
    eta_ab = ab.eta_sum[:, :, 0, e].sum() / ctrl_in_ab
    assert eta_ab > eta_world
    assert ctrl_in_ab < ctrl_world


def test_batching_frees_courier_time():
    c, _, _ = _run(NULL, lambda cf, n: designs.global_world(cf, n, False), seed=8)
    b, _, _ = _run(BATCHING, lambda cf, n: designs.global_world(cf, n, True), seed=8)
    e = designs.EXP
    assert b.served[..., e].sum() / b.orders[..., e].sum() < c.served[..., e].sum() / c.orders[..., e].sum()


def test_switchback_layout():
    rng = np.random.default_rng(0)
    d = designs.switchback(CFG, 4, rng, window_minutes=60, burn_in_minutes=20)
    per_day = CFG.slots_per_day // 6
    assert d.n_buckets == CFG.days_exp * per_day
    assert (d.bucket_of_step[: CFG.days_pre * CFG.slots_per_day] == -1).all()  # pre-period not recorded
    first_window = d.bucket_of_step[CFG.days_pre * CFG.slots_per_day :][:6]
    assert list(first_window) == [-1, -1, 0, 0, 0, 0]  # 20-minute burn-in, then measured
    city = designs.switchback(CFG, 4, rng, 60, 20, city_wide=True)
    assert (city.assign == city.assign[:, :1]).all()  # all zones share the assignment
    with pytest.raises(ValueError):
        designs.switchback(CFG, 1, rng, 60, 60)


def test_zone_design_treats_exactly_half_the_zones():
    d = designs.zone_randomized(CFG, 50, np.random.default_rng(0))
    assert (d.assign[:, :, 0, 0].sum(1) == CFG.n_zones // 2).all()
    assert (d.assign[:, :, 0] == d.assign[:, :, 1]).all()
