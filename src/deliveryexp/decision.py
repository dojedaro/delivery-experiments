"""Turn estimates into a ship / don't-ship call: one primary metric, guardrails with margins.

The rule is fixed before the final simulation runs. It is not a true pre-registration: the
guardrail margins were chosen after a 100-replication pilot (see README, "What this does not
show"), and ``experiments.study_margin_sensitivity`` re-reads every run under other margins.

* If the sample-ratio check fails (p < SRM_ALPHA = 0.001), the result is INVALID and is not read.
* The primary metric *wins* if its 95% CI excludes zero in the desired direction and *loses* if it
  excludes zero in the wrong direction.
* A guardrail *passes* only if the CI rules out harm larger than its margin (non-inferiority): the
  worst end of the CI must be inside the margin. Not being able to rule the harm out is a fail.
* SHIP = primary wins and every guardrail passes. DON'T SHIP = primary loses or any guardrail fails.
  Otherwise NO DECISION (primary not significant, nothing breached).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .stats import Estimate

SRM_ALPHA = 0.001  # sample-ratio-mismatch alarm level


@dataclass(frozen=True)
class Rule:
    """A decision metric. ``better`` is +1 if higher is better, -1 if lower is better."""

    metric: str
    label: str
    better: int
    margin: float = 0.0  # guardrails only: largest acceptable harm, in the metric's units
    unit: str = ""


@dataclass(frozen=True)
class Plan:
    """Decision plan for one treatment: a primary metric and non-inferiority guardrails.

    Fixed before the final runs (margins set after a pilot; not a formal pre-registration).
    """

    primary: Rule
    guardrails: tuple[Rule, ...]


PLANS: dict[str, Plan] = {
    # Growth test: does a 1,000 KRW lower delivery fee raise orders without hurting delivery?
    # Its cost in contribution is a promo budget approved separately, so contribution is reported
    # but is not a guardrail here; CONTRIBUTION_GUARDRAIL below shows the call when it is one.
    "fee_cut": Plan(
        primary=Rule("orders_lift", "Orders", +1, unit="%"),
        guardrails=(
            Rule("late_pp", "Late-delivery rate", -1, margin=2.0, unit="pp"),
            Rule("eta_min", "Delivery time", -1, margin=2.0, unit="min"),
            Rule("cancel_pp", "Cancellation rate", -1, margin=0.5, unit="pp"),
        ),
    ),
    # Operations test: does batching shorten deliveries without costing orders?
    "batching": Plan(
        primary=Rule("eta_min", "Delivery time", -1, unit="min"),
        guardrails=(
            Rule("orders_lift", "Orders", +1, margin=1.0, unit="%"),
            Rule("late_pp", "Late-delivery rate", -1, margin=2.0, unit="pp"),
        ),
    ),
}

PLANS["fee_cut_offpeak"] = PLANS["fee_cut"]  # same growth test, fee cut limited to 14:00-17:00

# Stated before the v2 runs: a launch may give up at most 5% of total contribution (commission +
# fee - courier cost, summed over completed orders) unless a larger budget is approved.
CONTRIBUTION_GUARDRAIL = Rule("contribution_lift", "Total contribution", +1, margin=5.0, unit="%")

SHIP, DONT_SHIP, NO_DECISION, INVALID = "SHIP", "DON'T SHIP", "NO DECISION", "INVALID"


def with_guardrail(plan: Plan, rule: Rule) -> Plan:
    """The same plan with one more guardrail."""
    return replace(plan, guardrails=plan.guardrails + (rule,))


def with_margin(plan: Plan, metric: str, margin: float) -> Plan:
    """The same plan with the margin of the guardrail on ``metric`` changed."""
    guards = tuple(replace(g, margin=margin) if g.metric == metric else g for g in plan.guardrails)
    return replace(plan, guardrails=guards)


def _scaled(est: Estimate, unit: str) -> tuple[float, float, float]:
    k = 100.0 if unit == "%" else 1.0  # lifts are stored as fractions, reported in %
    return est.estimate * k, est.ci_low * k, est.ci_high * k


def primary_status(est: Estimate, rule: Rule) -> str:
    """'win' if the CI excludes zero in the good direction, 'loss' if in the bad one, else 'flat'."""
    _, lo, hi = _scaled(est, rule.unit)
    good_lo, good_hi = (lo, hi) if rule.better > 0 else (-hi, -lo)
    if good_lo > 0:
        return "win"
    if good_hi < 0:
        return "loss"
    return "flat"


def guardrail_passes(est: Estimate, rule: Rule) -> bool:
    """True if the worst end of the CI is a harm smaller than the rule's margin."""
    _, lo, hi = _scaled(est, rule.unit)
    worst_harm = -lo if rule.better > 0 else hi
    return worst_harm < rule.margin


def decide(estimates: dict[str, Estimate], plan: Plan, srm_p: float = 1.0) -> tuple[str, list[str]]:
    """Apply the plan. Returns (decision, list of human-readable reasons)."""
    if srm_p < SRM_ALPHA:
        return INVALID, [f"sample-ratio mismatch (p = {srm_p:.2g}); fix assignment before reading"]
    reasons = []
    status = primary_status(estimates[plan.primary.metric], plan.primary)
    reasons.append(f"primary {plan.primary.label}: {status}")
    failed = [g for g in plan.guardrails if not guardrail_passes(estimates[g.metric], g)]
    for g in failed:
        reasons.append(f"guardrail {g.label} cannot rule out harm above {g.margin:g} {g.unit}")
    if status == "loss" or failed:
        return DONT_SHIP, reasons
    if status == "win":
        return SHIP, reasons
    return NO_DECISION, reasons


def decide_truth(effects: dict[str, float], plan: Plan) -> str:
    """The decision the plan would make if the true global effects were known exactly."""
    exact = {k: Estimate(v, 0.0, v, v, 0.0) for k, v in effects.items()}
    return decide(exact, plan)[0]
