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
    balanced: bool = False  # switchback only: half the windows of every day treated (see below)
    pair_of_zone: np.ndarray | None = None  # matched-pair zone design only: (R, Z) pair ids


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


def zone_matched_pairs(cfg: MarketConfig, n_reps: int, rng: np.random.Generator, size: np.ndarray) -> Design:
    """Matched-pair cluster randomization: sort zones by ``size`` (R, Z), pair neighbours in that
    order (largest two, next two, ...) and treat one zone of every pair by a coin flip.

    ``size`` must be known before the test; the experiments use each zone's expected pre-period
    orders (zone size x the sum of its customers' pre-period propensities).
    """
    period, bucket = _two_period_maps(cfg)
    z = cfg.n_zones
    if z % 2:
        raise ValueError("matched pairs need an even number of zones")
    order = np.argsort(-size, axis=1)  # (R, Z): zone ids from largest to smallest
    rank = np.argsort(order, axis=1)  # position of each zone in that order
    pair = rank // 2
    flip = rng.random((n_reps, z // 2)) < 0.5  # True: the larger zone of the pair is treated
    flip_of_zone = np.take_along_axis(flip, pair, axis=1)
    treated = np.where(rank % 2 == 0, flip_of_zone, ~flip_of_zone)
    assign = np.broadcast_to(treated[:, :, None, None], (n_reps, z, N_GROUPS, 1)).copy()
    return Design("zone_paired", assign, period, bucket, 2, pair_of_zone=pair)


def switchback_assignment(
    rng: np.random.Generator,
    n_draws: int,
    n_zones: int,
    n_days: int,
    windows_per_day: int,
    city_wide: bool,
    balanced: bool,
) -> np.ndarray:
    """Draw switchback assignments, bool (n_draws, n_zones, n_days * windows_per_day).

    * Bernoulli (``balanced=False``): every window (every zone-window unless ``city_wide``) is
      treated independently with probability 1/2. With day fixed effects, a day whose windows all
      got the same arm carries no information about the treatment.
    * Day-level (``balanced=True``, one window a day): exactly half the days are treated.
    * Balanced (``balanced=True``, city-wide only, even ``windows_per_day``): every day has exactly
      half its windows treated, so every day is informative. Degenerate draws, where the arm is
      collinear with the window of the day (e.g. the lunch window treated on all 14 days), are
      excluded by construction: the day x window pattern is a cyclic base (day i treats windows
      i, i + 1, ..., i + W/2 - 1 mod W) with its days and window labels randomly permuted, so each
      window-of-day position is treated on (as close as possible to) half the days. For W = 2
      windows a day and 14 days this is complete randomization of which 7 days get the first
      window treated, uniform over all C(14, 7) = 3,432 such assignments.

    Randomization inference re-draws from this same function, so it permutes under the scheme that
    produced the data.
    """
    n_periods = n_days * windows_per_day
    if not balanced:
        if city_wide:
            return np.repeat(rng.random((n_draws, 1, n_periods)) < 0.5, n_zones, axis=1)
        return rng.random((n_draws, n_zones, n_periods)) < 0.5
    if not city_wide or (windows_per_day % 2 and windows_per_day != 1):
        raise ValueError(
            "balanced assignment needs a city-wide switchback with 1 or an even number of windows"
        )
    if windows_per_day == 1:  # day-level switchback: exactly half the days treated
        days = np.argsort(rng.random((n_draws, n_days)), axis=1) < n_days // 2
        return np.repeat(days[:, None, :], n_zones, axis=1)
    w = windows_per_day
    base = ((np.arange(w)[None, :] - np.arange(n_days)[:, None]) % w) < w // 2  # (D, W)
    day_perm = np.argsort(rng.random((n_draws, n_days)), axis=1)
    win_perm = np.argsort(rng.random((n_draws, w)), axis=1)
    pattern = base[day_perm[:, :, None], win_perm[:, None, :]]  # (n_draws, D, W)
    return np.repeat(pattern.reshape(n_draws, 1, n_periods), n_zones, axis=1)


def switchback(
    cfg: MarketConfig,
    n_reps: int,
    rng: np.random.Generator,
    window_minutes: int,
    burn_in_minutes: int,
    city_wide: bool = False,
    balanced: bool = False,
) -> Design:
    """Time-window switchback with a burn-in.

    Each (zone, window) of the experiment period is independently treated with probability 1/2;
    with ``city_wide=True`` each window is treated or not for all zones at once, which removes
    spillover between neighbouring zones at the cost of far fewer independent units. With
    ``balanced=True`` (city-wide only) exactly half the windows of every day are treated; see
    :func:`switchback_assignment`.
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

    treated = switchback_assignment(rng, n_reps, cfg.n_zones, cfg.days_exp, w_per_day, city_wide, balanced)
    assign = np.broadcast_to(treated[:, :, None, :], (n_reps, cfg.n_zones, N_GROUPS, n_periods)).copy()
    scope = ("city_balanced" if balanced else "city") if city_wide else "zone"
    name = f"switchback_{scope}_{window_minutes}m_burn{burn_in_minutes}"
    return Design(name, assign, period, bucket, n_periods, w_slots, b_slots, city_wide, balanced)


def customer_ab_daily(cfg: MarketConfig, n_reps: int) -> Design:
    """Customer-level A/B recorded per experiment day (bucket = day), for the peeking study."""
    days = np.repeat(np.arange(cfg.n_days), cfg.slots_per_day)
    is_exp = days >= cfg.days_pre
    period = np.where(is_exp, 0, -1)
    bucket = np.where(is_exp, days - cfg.days_pre, -1)
    assign = np.zeros((n_reps, cfg.n_zones, N_GROUPS, 1), dtype=bool)
    assign[:, :, 1, 0] = True
    return Design("customer_ab_daily", assign, period, bucket, cfg.days_exp)
