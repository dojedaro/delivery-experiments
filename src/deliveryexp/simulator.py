"""A slot-by-slot simulator of a synthetic food-delivery marketplace.

The model, in one paragraph: a city is a grid of zones. Each zone has customers whose order
propensity is gamma-distributed (a few heavy users, many light ones). In every 10-minute slot,
customers open the app at a rate that follows a lunch/dinner curve, and each session converts to an
order with a logistic probability that falls with the delivery fee and with the ETA the app quotes
(the previous slot's ETA in that zone). Orders become courier workload. Each zone has a planned
courier capacity per slot; a share of every zone's couriers ("floaters") also serve the adjacent
zones and go where the load is. Workload that cannot be served waits as backlog for the next slot.
The ETA of an order is restaurant prep time + travel time + an assignment wait that grows steeply
with courier utilization and with the backlog. Late deliveries and cancellations follow from the
ETA.

This is what makes the A/B test hard: every customer in a zone shares the same couriers, so a
treatment that adds demand for some customers raises the ETA for all of them, and a dispatch change
that frees courier time for some orders shortens the queue for everyone.

The simulator runs many independent replications at once (arrays have a leading replication axis)
and returns totals per (replication, zone, customer group, bucket), where a bucket is any grouping
of time slots the caller asks for (e.g. pre/post period, switchback windows, days).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtr

from .config import MarketConfig, Treatment

N_GROUPS = 2  # customers in each zone are split in two halves; customer-level A/B uses this split
# per-(rep, zone, group, bucket) outcome totals that the simulator records and the analysis reads
FIELDS = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")


@dataclass(frozen=True)
class City:
    """Fixed geography: the same in every replication (seeded by ``MarketConfig.city_seed``)."""

    zone_size: np.ndarray  # (Z,) demand multiplier per zone
    prep: np.ndarray  # (Z,) mean restaurant prep minutes
    travel: np.ndarray  # (Z,) mean travel minutes (dry weather)
    demand_curve: np.ndarray  # (S,) share of a day's sessions in each slot, sums to 1
    capacity: np.ndarray  # (Z, S) planned courier capacity, in order-equivalents per slot
    neighbourhood: np.ndarray  # (Z, Z) 1 if zone j's floaters can serve zone z (incl. j itself)
    couriers: np.ndarray  # (Z, S) planned couriers on shift (capacity in people, for reporting)


def demand_curve(cfg: MarketConfig) -> np.ndarray:
    """Share of daily app sessions per slot: a base level plus lunch, dinner and late-night peaks."""
    minutes = cfg.open_hour * 60 + cfg.slot_minutes * (np.arange(cfg.slots_per_day) + 0.5)

    def bump(center_h: float, sd_min: float) -> np.ndarray:
        return np.exp(-0.5 * ((minutes - center_h * 60) / sd_min) ** 2)

    curve = 0.25 + 1.6 * bump(12.25, 50) + 2.2 * bump(18.75, 65) + 0.5 * bump(21.5, 60)
    return curve / curve.sum()


def grid_neighbourhood(rows: int, cols: int) -> np.ndarray:
    """Adjacency (4-neighbour, including self) of a rows x cols grid, as a 0/1 matrix."""
    n = rows * cols
    m = np.zeros((n, n))
    for r in range(rows):
        for c in range(cols):
            j = r * cols + c
            for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    m[j, rr * cols + cc] = 1.0
    return m


def build_city(cfg: MarketConfig) -> City:
    """Draw the fixed city: zone sizes, prep/travel times and the courier schedule.

    Couriers are scheduled from *expected* control demand on a dry weekday: capacity follows
    expected workload raised to ``supply_flatness`` (shifts cannot follow the peaks exactly), scaled
    so that at the busiest slot capacity equals ``peak_headroom`` (with zone-level noise) times
    expected workload. Weekends and rain push demand above the plan.
    """
    rng = np.random.default_rng(cfg.city_seed)
    z = cfg.n_zones
    zone_size = np.exp(rng.normal(0, cfg.zone_size_sd, z) - cfg.zone_size_sd**2 / 2)
    prep = cfg.prep_minutes + rng.normal(0, cfg.zone_time_sd, z)
    travel = cfg.travel_minutes + rng.normal(0, cfg.zone_time_sd, z)
    headroom = cfg.peak_headroom * np.exp(rng.normal(0, cfg.headroom_sd, z))
    curve = demand_curve(cfg)
    expected = (
        cfg.customers_per_zone
        * zone_size[:, None]
        * cfg.sessions_per_customer_day
        * curve[None, :]
        * cfg.base_conversion
    )
    shape = expected**cfg.supply_flatness
    capacity = shape * (headroom * expected.max(1) / shape.max(1))[:, None]
    return City(
        zone_size=zone_size,
        prep=prep,
        travel=travel,
        demand_curve=curve,
        capacity=capacity,
        neighbourhood=grid_neighbourhood(cfg.grid_rows, cfg.grid_cols),
        couriers=capacity * cfg.courier_minutes_per_order / cfg.slot_minutes,
    )


@dataclass
class Customers:
    """Customer draws for a batch of replications; arrays are (R, Z, G, n) with n per group."""

    theta_pre: np.ndarray  # order propensity in the pre-period (mean 1)
    theta_exp: np.ndarray  # propensity in the experiment period (pre * drift)
    basket: np.ndarray  # average basket in KRW
    eta_offset: np.ndarray  # persistent minutes added to this customer's deliveries


def draw_customers(cfg: MarketConfig, n_reps: int, rng: np.random.Generator) -> Customers:
    """Draw customers for ``n_reps`` replications. Group membership is the random 50/50 split."""
    n = cfg.customers_per_zone // N_GROUPS
    shape = (n_reps, cfg.n_zones, N_GROUPS, n)
    k = cfg.customer_shape
    theta_pre = rng.gamma(k, 1 / k, shape)
    drift = rng.gamma(cfg.customer_drift_shape, 1 / cfg.customer_drift_shape, shape)
    sd = cfg.basket_customer_sd
    basket = cfg.basket_krw * np.exp(rng.normal(0, sd, shape) - sd**2 / 2)
    eta_offset = rng.normal(0, cfg.customer_eta_sd, shape)
    eta_offset -= eta_offset.mean(-1, keepdims=True)
    return Customers(theta_pre, theta_pre * drift, basket, eta_offset)


@dataclass
class SimOutput:
    """Totals per (replication, zone, group, bucket); capacity and served per (rep, zone, bucket).

    ``orders`` are realized counts. Late deliveries, cancellations and the money that depends on
    completion are *expected* counts given the realized orders and ETAs; :func:`realize` draws the
    actual counts once, at the level the analysis uses, so no outcome is randomized twice.
    """

    orders: np.ndarray
    completed: np.ndarray
    late: np.ndarray
    cancels: np.ndarray
    eta_sum: np.ndarray  # sum over orders of the order's expected delivery minutes
    gmv: np.ndarray
    contribution: np.ndarray
    served: np.ndarray  # courier workload served (order-equivalents)
    capacity: np.ndarray  # courier capacity available (order-equivalents)
    rain: np.ndarray  # (R, D) rainy days


def pool_capacity(load: np.ndarray, capacity: np.ndarray, nbhd: np.ndarray, share: float) -> np.ndarray:
    """Effective capacity after floaters move to where the load is.

    A share ``share`` of zone j's capacity is split across j's neighbourhood in proportion to
    each zone's load; the rest stays home. Total capacity is conserved exactly.
    """
    weight = load + 1e-9
    floaters = share * capacity
    per_unit_load = floaters / (weight @ nbhd.T)  # (R, Z): floaters of j per unit of nbhd load
    return (1 - share) * capacity + weight * (per_unit_load @ nbhd)


def simulate(
    cfg: MarketConfig,
    city: City,
    treatment: Treatment,
    customers: Customers,
    assign: np.ndarray,
    period_of_step: np.ndarray,
    bucket_of_step: np.ndarray,
    n_buckets: int,
    rng: np.random.Generator,
) -> SimOutput:
    """Run the marketplace for ``cfg.n_days`` days for every replication in the batch.

    Args:
        assign: bool (R, Z, G, P): whether group G of zone Z is treated during period P.
        period_of_step: int (T,) period index of each slot; -1 means everyone is in control.
        bucket_of_step: int (T,) bucket that each slot's totals are added to; -1 means not recorded.
        n_buckets: number of buckets.
    """
    n_reps, n_zones, n_groups, _ = customers.theta_pre.shape
    s_per_day, n_days = cfg.slots_per_day, cfg.n_days
    theta_sum = (customers.theta_pre.sum(-1), customers.theta_exp.sum(-1))
    basket_grp = (
        (customers.theta_pre * customers.basket).sum(-1) / theta_sum[0],
        (customers.theta_exp * customers.basket).sum(-1) / theta_sum[1],
    )

    rain = rng.random((n_reps, n_days)) < cfg.rain_prob
    weekend = (np.arange(n_days) % 7) >= 5
    zone_day = np.exp(rng.normal(0, cfg.zone_day_sd, (n_reps, n_zones, n_days)) - cfg.zone_day_sd**2 / 2)
    day_demand = np.where(rain, cfg.rain_demand, 1.0) * np.where(weekend, cfg.weekend_demand, 1.0)
    slow = np.where(rain, cfg.rain_slowdown, 1.0)
    day_supply = np.where(weekend, cfg.weekend_supply, 1.0) / slow

    logit0 = np.log(cfg.base_conversion / (1 - cfg.base_conversion))
    shape_g = (n_reps, n_zones, n_groups, n_buckets)
    acc = {k: np.zeros(shape_g) for k in FIELDS}
    served_acc = np.zeros((n_reps, n_zones, n_buckets))
    cap_acc = np.zeros((n_reps, n_zones, n_buckets))
    off = np.zeros((n_reps, n_zones, n_groups), dtype=bool)
    active = treatment.active_slots(cfg)  # the change can be limited to some hours of the day

    for d in range(n_days):
        period_ix = 0 if d < cfg.days_pre else 1
        theta, basket = theta_sum[period_ix], basket_grp[period_ix]
        demand_scale = cfg.sessions_per_customer_day * day_demand[:, d, None, None] * zone_day[:, :, d, None]
        base_eta = city.prep[None, :] + city.travel[None, :] * slow[:, d, None]
        # restaurants and couriers start each day with no queue: backlog, quoted ETA and
        # utilization reset every morning, so carryover cannot cross a night (see README)
        backlog = np.zeros((n_reps, n_zones))
        eta_prev = base_eta.copy()
        util_prev = np.zeros((n_reps, n_zones))
        for s in range(s_per_day):
            t = d * s_per_day + s
            p = period_of_step[t]
            on = assign[..., p] if p >= 0 and active[s] else off
            fee = cfg.base_fee + treatment.fee_delta * on
            if treatment.batching:
                batch_share = treatment.batch_max_share * util_prev[..., None] * on
            else:
                batch_share = np.zeros_like(fee)
            extra = batch_share * treatment.batch_extra_minutes
            quote = eta_prev[..., None] + extra
            conv = expit(
                logit0
                - cfg.beta_fee_per_1000 * (fee - cfg.base_fee) / 1000
                - cfg.beta_eta_per_10min * (quote - cfg.reference_eta_minutes) / 10
            )
            lam = theta * city.demand_curve[s] * demand_scale * conv
            orders = rng.poisson(lam)
            work_per_order = 1 - batch_share * (1 - treatment.batch_workload)
            load = backlog + (orders * work_per_order).sum(-1)
            cap = city.capacity[None, :, s] * day_supply[:, d, None]
            cap_eff = pool_capacity(load, cap, city.neighbourhood, cfg.floater_share)
            served = np.minimum(load, cap_eff)
            backlog = load - served
            rho = np.minimum(load / cap_eff, 1.0)
            wait = cfg.queue_wait_scale * rho**cfg.queue_wait_power + cfg.slot_minutes * backlog / cap_eff
            eta_zone = base_eta + wait
            eta = eta_zone[..., None] + extra
            b = bucket_of_step[t]
            if b >= 0:
                p_late = ndtr((eta - cfg.late_threshold_minutes) / cfg.delivery_time_sd)
                p_cancel = cfg.cancel_base + cfg.cancel_extra * expit(
                    (eta - cfg.cancel_mid_minutes) / cfg.cancel_scale_minutes
                )
                completed = orders * (1 - p_cancel)
                margin = cfg.commission * basket + fee - cfg.courier_cost_krw * work_per_order
                acc["orders"][..., b] += orders
                acc["completed"][..., b] += completed
                acc["late"][..., b] += orders * p_late
                acc["cancels"][..., b] += orders * p_cancel
                acc["eta_sum"][..., b] += orders * eta
                acc["gmv"][..., b] += completed * basket
                acc["contribution"][..., b] += completed * margin
                served_acc[..., b] += served
                cap_acc[..., b] += cap_eff
            eta_prev = eta_zone
            util_prev = served / cap_eff

    return SimOutput(**acc, served=served_acc, capacity=cap_acc, rain=rain)


def realize(out: SimOutput, rng: np.random.Generator) -> SimOutput:
    """Draw late deliveries and cancellations per (rep, zone, group, bucket) from their expected
    rates; completed orders, GMV and contribution follow the drawn cancellations."""
    safe = np.maximum(out.orders, 1)
    late = rng.binomial(out.orders.astype(np.int64), np.clip(out.late / safe, 0, 1)).astype(float)
    cancels = rng.binomial(out.orders.astype(np.int64), np.clip(out.cancels / safe, 0, 1)).astype(float)
    completed = out.orders - cancels
    safe_c = np.where(out.completed > 0, out.completed, 1.0)
    return SimOutput(
        orders=out.orders,
        completed=completed,
        late=late,
        cancels=cancels,
        eta_sum=out.eta_sum,
        gmv=completed * out.gmv / safe_c,
        contribution=completed * out.contribution / safe_c,
        served=out.served,
        capacity=out.capacity,
        rain=out.rain,
    )


@dataclass
class CustomerTable:
    """Per-customer totals for one bucket; arrays are (R, Z, G, n)."""

    orders: np.ndarray
    completed: np.ndarray
    late: np.ndarray
    cancels: np.ndarray
    eta_sum: np.ndarray
    gmv: np.ndarray
    contribution: np.ndarray


def customer_table(
    cfg: MarketConfig,
    out: SimOutput,
    customers: Customers,
    bucket: int,
    period: str,
    rng: np.random.Generator,
) -> CustomerTable:
    """Split a bucket's zone-group totals into per-customer totals.

    Orders are split multinomially in proportion to each customer's propensity, which gives exactly
    the per-customer Poisson-gamma counts the aggregate model implies. Late deliveries and
    cancellations are drawn per customer at the group's expected rate; each customer's delivery
    minutes are the group's mean plus their persistent offset plus order-level noise.
    """
    theta = customers.theta_pre if period == "pre" else customers.theta_exp
    tot = out.orders[..., bucket].astype(np.int64)
    probs = theta / theta.sum(-1, keepdims=True)
    orders = rng.multinomial(tot, probs)
    safe = np.maximum(out.orders[..., bucket], 1)[..., None]
    late = rng.binomial(orders, np.clip(out.late[..., bucket, None] / safe, 0, 1))
    cancels = rng.binomial(orders, np.clip(out.cancels[..., bucket, None] / safe, 0, 1))
    completed = orders - cancels
    eta_mean = out.eta_sum[..., bucket, None] / safe
    noise = rng.normal(0, cfg.delivery_time_sd, orders.shape) * np.sqrt(orders)
    eta_sum = orders * (eta_mean + customers.eta_offset) + noise
    gmv = completed * customers.basket
    safe_c = np.maximum(out.completed[..., bucket], 1)[..., None]
    margin_mean = out.contribution[..., bucket, None] / safe_c
    gmv_mean = out.gmv[..., bucket, None] / safe_c
    contribution = completed * margin_mean + cfg.commission * (gmv - completed * gmv_mean)
    return CustomerTable(orders, completed, late, cancels, eta_sum, gmv, contribution)
