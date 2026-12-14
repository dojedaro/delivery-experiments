"""Hand-computable checks of the scoring code: summaries, decision shares, CR2 with real clusters."""

import numpy as np
import pytest

from deliveryexp.analysis import Readout, cluster_matrix, cr2_scores, fwl_effects
from deliveryexp.decision import (
    CONTRIBUTION_GUARDRAIL,
    DONT_SHIP,
    NO_DECISION,
    PLANS,
    SHIP,
    decide,
    with_guardrail,
    with_margin,
)
from deliveryexp.experiments import decision_shares, summarize
from deliveryexp.stats import Estimate, FixedEffectsProjector


def _row(
    est: float, lo: float, hi: float, p: float, df: float = float("inf"), info: int | None = None
) -> Readout:
    return Readout({"eta_min": Estimate(est, (hi - lo) / 3.92, lo, hi, p, df)}, informative_clusters=info)


def test_summarize_on_four_hand_made_replications():
    rows = [
        _row(1.0, 0.5, 1.5, 0.001),  # covers 1.0, CI above zero, rejects
        _row(2.0, 1.8, 2.2, 0.001),  # misses 1.0 from above, CI above zero
        _row(0.0, -0.5, 0.5, 0.9),  # misses 1.0, CI straddles zero
        _row(-1.0, -1.4, -0.6, 0.001),  # misses, CI below zero
    ]
    s = summarize(rows, {"eta_min": 1.0}, ("eta_min",))["eta_min"]
    assert s["mean_estimate"] == pytest.approx(0.5)
    assert s["bias"] == pytest.approx(-0.5)
    assert s["ci_coverage"] == pytest.approx(0.25)
    assert s["rejection_rate"] == pytest.approx(0.75)  # two-sided
    assert s["share_ci_above_zero"] == pytest.approx(0.5)  # one-directional: the "detects harm" share
    assert s["share_ci_below_zero"] == pytest.approx(0.25)
    assert s["sd_estimate"] == pytest.approx(np.std([1, 2, 0, -1], ddof=1))
    assert s["rmse"] == pytest.approx(np.sqrt((0 + 1 + 1 + 4) / 4))


def test_coverage_with_informative_cluster_df_is_wider_than_t13():
    # a 95% t(13) interval that just misses the truth is covered once df drops to t(5)
    se, df = 1.0, 13.0
    est = 1 + 2.2 * se  # |z| = 2.2: outside t(13) 2.160, inside t(5) 2.571
    from scipy.stats import t

    lo, hi = est - t.ppf(0.975, df) * se, est + t.ppf(0.975, df) * se
    rows = [Readout({"eta_min": Estimate(est, se, lo, hi, 0.04, df)}, informative_clusters=6)] * 3
    s = summarize(rows, {"eta_min": 1.0}, ("eta_min",))["eta_min"]
    assert s["ci_coverage"] == 0.0
    assert s["ci_coverage_t_informative"] == 1.0
    assert s["mean_informative_clusters"] == 6.0


def test_decision_shares_count_each_call():
    plan = PLANS["fee_cut"]

    def est(x, h):
        return Estimate(x, h / 1.96, x - h, x + h, 0.01)

    ship = {
        "orders_lift": est(0.05, 0.02),
        "late_pp": est(0.1, 0.5),
        "eta_min": est(0.1, 0.3),
        "cancel_pp": est(0, 0.2),
    }
    block = {**ship, "late_pp": est(1.0, 1.5)}  # worst case 2.5 pp > 2 pp margin
    flat = {**ship, "orders_lift": est(0.01, 0.02)}
    rows = [Readout(ship), Readout(ship), Readout(block), Readout(flat)]
    assert decision_shares(rows, plan) == {SHIP: 0.5, DONT_SHIP: 0.25, NO_DECISION: 0.25}
    # a looser late-delivery margin turns the blocked run into a SHIP
    assert decision_shares(rows, with_margin(plan, "late_pp", 3.0)) == {SHIP: 0.75, NO_DECISION: 0.25}
    # adding a contribution guardrail that the fee cut breaches blocks everything
    costly = [Readout({**r.estimates, "contribution_lift": est(-0.5, 0.02)}) for r in rows]
    shares = decision_shares(costly, with_guardrail(plan, CONTRIBUTION_GUARDRAIL))
    assert shares == {DONT_SHIP: 1.0}
    assert decide(costly[0].estimates, plan)[0] == SHIP  # without it, the same run ships


def test_cr2_with_multi_observation_clusters_matches_a_dense_implementation():
    # two-way layout: 5 days x 4 windows, intercept + window-of-day dummies, clusters = days
    rng = np.random.default_rng(3)
    days, w = 5, 4
    n = days * w
    day, wod = np.repeat(np.arange(days), w), np.tile(np.arange(w), days)
    fe = np.zeros((n, w))
    fe[np.arange(n), wod] = 1
    d = (rng.random(n) < 0.5).astype(float)
    d[:2] = [0, 1]
    y = 3 * wod + 0.8 * d + rng.normal(0, 1, days)[day] + rng.normal(0, 1, n)
    proj = FixedEffectsProjector(fe)
    cmat = cluster_matrix(day)
    fit = fwl_effects(proj, cmat, {"y": y[:, None]}, d[:, None])
    se_fwl = np.sqrt(
        (cr2_scores(proj, cmat, fit.dt[:, 0], fit.sdd[0], {"y": fit.resid["y"][:, 0]})["y"] ** 2).sum()
    )

    # dense CR2 (Bell-McCaffrey): V = (X'X)^-1 sum_g X_g' A_g u_g u_g' A_g X_g (X'X)^-1, A_g = (I - H_gg)^-1/2
    X = np.column_stack([d, fe])
    xtx_inv = np.linalg.inv(X.T @ X)
    u = y - X @ (xtx_inv @ X.T @ y)
    H = X @ xtx_inv @ X.T
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in range(days):
        i = day == g
        lam, vec = np.linalg.eigh(np.eye(i.sum()) - H[np.ix_(i, i)])
        a = vec @ np.diag(1 / np.sqrt(lam)) @ vec.T
        s = X[i].T @ a @ u[i]
        meat += np.outer(s, s)
    se_dense = np.sqrt((xtx_inv @ meat @ xtx_inv)[0, 0])
    assert se_fwl == pytest.approx(se_dense, rel=1e-8)
