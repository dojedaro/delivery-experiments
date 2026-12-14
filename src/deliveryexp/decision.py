"""Turn estimates into a ship / don't-ship call: one primary metric, guardrails with margins.

The rule is written down before the experiment runs:

* If the sample-ratio check fails (p < 0.001), the result is INVALID and is not read.
* The primary metric *wins* if its 95% CI excludes zero in the desired direction and *loses* if it
  excludes zero in the wrong direction.
* A guardrail *passes* only if the CI rules out harm larger than its margin (non-inferiority): the
  worst end of the CI must be inside the margin. Not being able to rule the harm out is a fail.
* SHIP = primary wins and every guardrail passes. DON'T SHIP = primary loses or any guardrail fails.
  Otherwise NO DECISION (primary not significant, nothing breached).
"""

from __future__ import annotations

from dataclasses import dataclass

from .stats import Estimate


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
    """Pre-registered decision plan for one treatment."""

    primary: Rule
    guardrails: tuple[Rule, ...]


PLANS: dict[str, Plan] = {
    # Growth test: does a 1,000 KRW lower delivery fee raise orders without hurting delivery?
    "fee_cut": Plan(
        primary=Rule("orders_lift", "Orders", +1, unit="%"),
        guardrails=(
            Rule("late_pp", "Late-delivery rate", -1, margin=2.0, unit="pp"),
            Rule("eta_min", "Delivery time (ETA)", -1, margin=2.0, unit="min"),
            Rule("cancel_pp", "Cancellation rate", -1, margin=0.5, unit="pp"),
        ),
    ),
    # Operations test: does batching shorten deliveries without costing orders?
    "batching": Plan(
        primary=Rule("eta_min", "Delivery time (ETA)", -1, unit="min"),
        guardrails=(
            Rule("orders_lift", "Orders", +1, margin=1.0, unit="%"),
            Rule("late_pp", "Late-delivery rate", -1, margin=2.0, unit="pp"),
        ),
    ),
}

SHIP, DONT_SHIP, NO_DECISION, INVALID = "SHIP", "DON'T SHIP", "NO DECISION", "INVALID"


def _scaled(est: Estimate, unit: str) -> tuple[float, float, float]:
    k = 100.0 if unit == "%" else 1.0  # lifts are stored as fractions, reported in %
    return est.estimate * k, est.ci_low * k, est.ci_high * k


def primary_status(est: Estimate, rule: Rule) -> str:
    _, lo, hi = _scaled(est, rule.unit)
    good_lo, good_hi = (lo, hi) if rule.better > 0 else (-hi, -lo)
    if good_lo > 0:
        return "win"
    if good_hi < 0:
        return "loss"
    return "flat"


def guardrail_passes(est: Estimate, rule: Rule) -> bool:
    _, lo, hi = _scaled(est, rule.unit)
    worst_harm = -lo if rule.better > 0 else hi
    return worst_harm < rule.margin


def decide(estimates: dict[str, Estimate], plan: Plan, srm_p: float = 1.0) -> tuple[str, list[str]]:
    """Apply the plan. Returns (decision, list of human-readable reasons)."""
    if srm_p < 0.001:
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
