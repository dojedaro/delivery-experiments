"""Experiment designs: who is treated when, and which time slots are measured.

Each builder returns a :class:`Design` holding the assignment array and the slot -> period and
slot -> bucket maps the simulator needs. Pre-period slots (the first ``cfg.days_pre`` days) are
always in control and are recorded separately so they can be used as CUPED covariates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MarketConfig
from .simulator import N_GROUPS

PRE, EXP = 0, 1  # bucket ids for the two-period designs


@dataclass
class Design:
    """Assignment and measurement layout for a batch of replications."""

    name: str
    assign: np.ndarray  # bool (R, Z, G, P)
    period_of_step: np.ndarray  # int (T,)
    bucket_of_step: np.ndarray  # int (T,)
    n_buckets: int
    window_slots: int = 0  # switchback only
    burn_in_slots: int = 0  # switchback only
    city_wide: bool = False  # switchback only: all zones switch together


def _two_period_maps(cfg: MarketConfig) -> tuple[np.ndarray, np.ndarray]:
    days = np.repeat(np.arange(cfg.n_days), cfg.slots_per_day)
    is_exp = days >= cfg.days_pre
    return np.where(is_exp, 0, -1), np.where(is_exp, EXP, PRE)


def global_world(cfg: MarketConfig, n_reps: int, treated: bool) -> Design:
    """Everyone treated (or no one) during the experiment period: the ground-truth worlds."""
    period, bucket = _two_period_maps(cfg)
    assign = np.full((n_reps, cfg.n_zones, N_GROUPS, 1), treated)
    return Design("all_treated" if treated else "all_control", assign, period, bucket, 2)


def global_world_by_slot(cfg: MarketConfig, n_reps: int, treated: bool) -> Design:
    """Like :func:`global_world`, but experiment-period totals are kept per slot of the day.

    Bucket 0 is the pre-period; bucket 1 + s holds slot s of every experiment day, so the truth can
    be computed on exactly the minutes a switchback layout measures.
    """
    days = np.repeat(np.arange(cfg.n_days), cfg.slots_per_day)
    slot = np.tile(np.arange(cfg.slots_per_day), cfg.n_days)
    is_exp = days >= cfg.days_pre
    period = np.where(is_exp, 0, -1)
    bucket = np.where(is_exp, 1 + slot, 0)
    assign = np.full((n_reps, cfg.n_zones, N_GROUPS, 1), treated)
    return Design("all_treated" if treated else "all_control", assign, period, bucket, 1 + cfg.slots_per_day)


def customer_ab(cfg: MarketConfig, n_reps: int) -> Design:
    """Customer-level 50/50 A/B: group 1 of every zone is treated, group 0 is control.

    Customers are drawn independently in each replication, so the fixed group split is a fresh
    random assignment every time.
    """
    period, bucket = _two_period_maps(cfg)
    assign = np.zeros((n_reps, cfg.n_zones, N_GROUPS, 1), dtype=bool)
    assign[:, :, 1, 0] = True
    return Design("customer_ab", assign, period, bucket, 2)


def zone_randomized(cfg: MarketConfig, n_reps: int, rng: np.random.Generator) -> Design:
    """Cluster randomization: exactly half of the zones (all their customers) are treated."""
    period, bucket = _two_period_maps(cfg)
    z = cfg.n_zones
    treated_zones = np.argsort(rng.random((n_reps, z)), axis=1) < z // 2
    assign = np.broadcast_to(treated_zones[:, :, None, None], (n_reps, z, N_GROUPS, 1)).copy()
    return Design("zone", assign, period, bucket, 2)


def switchback(
    cfg: MarketConfig,
    n_reps: int,
    rng: np.random.Generator,
    window_minutes: int,
    burn_in_minutes: int,
    city_wide: bool = False,
) -> Design:
    """Time-window switchback with a burn-in.

    Each (zone, window) of the experiment period is independently treated with probability 1/2;
    with ``city_wide=True`` each window is treated or not for all zones at once, which removes
    spillover between neighbouring zones at the cost of far fewer independent units.
    Outcomes in the first ``burn_in_minutes`` of every window are not recorded, so the backlog and
    quoted ETA left over from the previous window are mostly excluded from the comparison.

    Bucket ``p`` holds the measured part of experiment window ``p`` (day-major order).
    """
    if window_minutes % cfg.slot_minutes or burn_in_minutes % cfg.slot_minutes:
        raise ValueError("window and burn-in must be multiples of the slot length")
    w_slots = window_minutes // cfg.slot_minutes
    b_slots = burn_in_minutes // cfg.slot_minutes
    if cfg.slots_per_day % w_slots or b_slots >= w_slots:
        raise ValueError("windows must tile the day and be longer than the burn-in")
    w_per_day = cfg.slots_per_day // w_slots
    n_periods = cfg.days_exp * w_per_day

    days = np.repeat(np.arange(cfg.n_days), cfg.slots_per_day)
    slot = np.tile(np.arange(cfg.slots_per_day), cfg.n_days)
    window_of_day = slot // w_slots
    is_exp = days >= cfg.days_pre
    period = np.where(is_exp, (days - cfg.days_pre) * w_per_day + window_of_day, -1)
    measured = (slot % w_slots) >= b_slots
    bucket = np.where(is_exp & measured, period, -1)

    if city_wide:
        treated = np.repeat(rng.random((n_reps, 1, n_periods)) < 0.5, cfg.n_zones, axis=1)
    else:
        treated = rng.random((n_reps, cfg.n_zones, n_periods)) < 0.5
    assign = np.broadcast_to(treated[:, :, None, :], (n_reps, cfg.n_zones, N_GROUPS, n_periods)).copy()
    name = f"switchback_{'city' if city_wide else 'zone'}_{window_minutes}m_burn{burn_in_minutes}"
    return Design(name, assign, period, bucket, n_periods, w_slots, b_slots, city_wide)


def customer_ab_daily(cfg: MarketConfig, n_reps: int) -> Design:
    """Customer-level A/B recorded per experiment day (bucket = day), for the peeking study."""
    days = np.repeat(np.arange(cfg.n_days), cfg.slots_per_day)
    is_exp = days >= cfg.days_pre
    period = np.where(is_exp, 0, -1)
    bucket = np.where(is_exp, days - cfg.days_pre, -1)
    assign = np.zeros((n_reps, cfg.n_zones, N_GROUPS, 1), dtype=bool)
    assign[:, :, 1, 0] = True
    return Design("customer_ab_daily", assign, period, bucket, cfg.days_exp)
