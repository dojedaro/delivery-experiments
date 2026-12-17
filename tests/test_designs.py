import itertools

import numpy as np
import pytest

from deliveryexp import analysis, designs
from deliveryexp.config import NULL, MarketConfig
from deliveryexp.experiments import layout_mask
from deliveryexp.simulator import build_city, draw_customers, simulate

CFG = MarketConfig(customers_per_zone=400, days_pre=2, days_exp=4)


@pytest.mark.parametrize(
    ("window", "burn_in"), [(30, 0), (60, 20), (120, 60), (210, 60), (420, 60), (420, 0)]
)
def test_layout_mask_matches_the_slots_a_switchback_scores(window, burn_in):
    # the ground truth on "measured minutes" must use exactly the slots the design records
    cfg = MarketConfig(days_pre=2, days_exp=4)
    d = designs.switchback(cfg, 1, np.random.default_rng(0), window, burn_in, city_wide=True)
    per_day = cfg.slots_per_day
    for day in range(cfg.days_pre, cfg.n_days):
        measured = d.bucket_of_step[day * per_day : (day + 1) * per_day] >= 0
        np.testing.assert_array_equal(measured, layout_mask(cfg, window, burn_in))
    assert (d.bucket_of_step[: cfg.days_pre * per_day] == -1).all()


def test_balanced_assignment_treats_half_of_every_day_and_half_of_every_window_position():
    a = designs.switchback_assignment(np.random.default_rng(1), 400, 3, 14, 2, city_wide=True, balanced=True)
    by_day = a.reshape(400, 3, 14, 2)
    assert (by_day.sum(-1) == 1).all()  # exactly one of the two windows each day
    assert (by_day[:, :, :, 0].sum(-1) == 7).all()  # the first window treated on exactly 7 of 14 days
    assert (a == a[:, :1]).all()  # city-wide: every zone shares the assignment


def test_balanced_assignment_never_makes_the_arm_collinear_with_window_of_day():
    a = designs.switchback_assignment(np.random.default_rng(2), 2000, 1, 14, 2, city_wide=True, balanced=True)
    first = a.reshape(2000, 14, 2)[:, :, 0]
    assert ((first.sum(1) > 0) & (first.sum(1) < 14)).all()
    four = designs.switchback_assignment(
        np.random.default_rng(3), 200, 1, 14, 4, city_wide=True, balanced=True
    )
    by_day = four.reshape(200, 14, 4)
    assert (by_day.sum(-1) == 2).all()
    pos = by_day.sum(1)  # days each window-of-day position is treated
    assert pos.min() >= 6 and pos.max() <= 8


def test_balanced_assignment_is_uniform_over_its_support():
    # 4 days, 2 windows: C(4, 2) = 6 equally likely ways to pick the days whose first window is treated
    a = designs.switchback_assignment(
        np.random.default_rng(4), 12_000, 1, 4, 2, city_wide=True, balanced=True
    )
    first = a.reshape(12_000, 4, 2)[:, :, 0]
    support = {c: 0 for c in itertools.combinations(range(4), 2)}
    for row in first:
        support[tuple(np.flatnonzero(row))] += 1
    counts = np.array(list(support.values()))
    assert counts.sum() == 12_000
    assert np.all(np.abs(counts - 2000) < 5 * np.sqrt(2000))


def test_day_level_assignment_treats_exactly_half_the_days_city_wide():
    a = designs.switchback_assignment(np.random.default_rng(2), 300, 4, 14, 1, city_wide=True, balanced=True)
    assert a.shape == (300, 4, 14)
    assert (a.sum(-1) == 7).all()  # exactly 7 of 14 days treated
    assert (a == a[:, :1]).all()  # every zone shares the assignment


def test_balanced_needs_city_wide_and_an_even_number_of_windows():
    with pytest.raises(ValueError):
        designs.switchback_assignment(np.random.default_rng(0), 1, 2, 4, 2, city_wide=False, balanced=True)
    with pytest.raises(ValueError):
        designs.switchback_assignment(np.random.default_rng(0), 1, 1, 4, 7, city_wide=True, balanced=True)


def test_bernoulli_assignment_keeps_the_v1_random_stream():
    # v1 drew city-wide windows as rng.random((n, 1, P)) < 0.5; results must stay reproducible
    a = designs.switchback_assignment(np.random.default_rng(5), 3, 4, 14, 2, city_wide=True, balanced=False)
    ref = np.random.default_rng(5).random((3, 1, 28)) < 0.5
    np.testing.assert_array_equal(a, np.repeat(ref, 4, axis=1))


def test_randomization_inference_re_draws_with_the_design_scheme(monkeypatch):
    calls = []
    real = designs.switchback_assignment

    def spy(*args, **kwargs):
        calls.append(args[-1] if len(args) >= 7 else kwargs.get("balanced"))
        return real(*args, **kwargs)

    rng = np.random.default_rng(6)
    customers = draw_customers(CFG, 2, rng)
    d = designs.switchback(CFG, 2, rng, 420, 60, city_wide=True, balanced=True)
    out = simulate(CFG, build_city(CFG), NULL, customers, d.assign, d.period_of_step, d.bucket_of_step,
                   d.n_buckets, rng)  # fmt: skip
    monkeypatch.setattr(analysis, "switchback_assignment", spy)
    rows = analysis.analyze_switchback(out, d, *analysis.switchback_projector(CFG, d), rng, ri_draws=20)
    assert calls == [True, True]  # one re-randomization batch per replication, balanced scheme
    assert all(r.informative_clusters == CFG.days_exp for r in rows)  # every day informative


def test_matched_pairs_treat_one_zone_of_each_pair_of_similar_size():
    size = np.random.default_rng(7).random((50, CFG.n_zones))
    d = designs.zone_matched_pairs(CFG, 50, np.random.default_rng(8), size)
    pair = d.pair_of_zone
    treated = d.assign[:, :, 0, 0]
    for r in range(50):
        for p in range(CFG.n_zones // 2):
            members = np.flatnonzero(pair[r] == p)
            assert members.size == 2 and treated[r, members].sum() == 1
            others = np.delete(size[r], members)
            lo, hi = size[r, members].min(), size[r, members].max()
            assert not ((others > lo) & (others < hi)).any()  # neighbours in the size order
    larger_treated = [treated[r, np.argmax(size[r])] for r in range(50)]
    assert 10 < sum(larger_treated) < 40  # the coin decides which zone of a pair is treated
