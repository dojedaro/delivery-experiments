from deliveryexp.decision import DONT_SHIP, INVALID, NO_DECISION, PLANS, SHIP, decide, decide_truth
from deliveryexp.stats import Estimate


def est(x: float, half_width: float) -> Estimate:
    return Estimate(x, half_width / 1.96, x - half_width, x + half_width, 0.01)


PLAN = PLANS["fee_cut"]  # primary orders (+), guardrails late <= 2 pp, ETA <= 2 min, cancels <= 0.5 pp


def good(**over):
    base = {
        "orders_lift": est(0.05, 0.02),
        "late_pp": est(0.1, 0.5),
        "eta_min": est(0.1, 0.3),
        "cancel_pp": est(0.0, 0.2),
    }
    base.update(over)
    return base


def test_ship_when_primary_wins_and_guardrails_hold():
    assert decide(good(), PLAN)[0] == SHIP


def test_guardrail_that_cannot_rule_out_harm_blocks_shipping():
    decision, reasons = decide(good(late_pp=est(1.0, 1.5)), PLAN)  # upper bound 2.5 pp > 2 pp margin
    assert decision == DONT_SHIP
    assert any("Late" in r for r in reasons)


def test_flat_primary_is_no_decision_and_negative_primary_is_dont_ship():
    assert decide(good(orders_lift=est(0.01, 0.02)), PLAN)[0] == NO_DECISION
    assert decide(good(orders_lift=est(-0.05, 0.02)), PLAN)[0] == DONT_SHIP


def test_sample_ratio_mismatch_invalidates_the_readout():
    assert decide(good(), PLAN, srm_p=1e-6)[0] == INVALID


def test_lower_is_better_primary_for_batching():
    plan = PLANS["batching"]
    ests = {"eta_min": est(-1.5, 0.5), "orders_lift": est(0.0, 0.005), "late_pp": est(-3.0, 1.0)}
    assert decide(ests, plan)[0] == SHIP
    ests["eta_min"] = est(1.5, 0.5)
    assert decide(ests, plan)[0] == DONT_SHIP


def test_truth_decision_uses_point_values():
    assert (
        decide_truth({"orders_lift": 0.08, "late_pp": 6.0, "eta_min": 3.0, "cancel_pp": 0.6}, PLAN)
        == DONT_SHIP
    )
    assert decide_truth({"orders_lift": 0.08, "late_pp": 0.5, "eta_min": 0.5, "cancel_pp": 0.1}, PLAN) == SHIP
