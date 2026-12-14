"""Parameters of the synthetic marketplace and of the two treatments.

Every number here is chosen, not fitted: the marketplace is synthetic and the values are meant to be
plausible for a dense city delivery market, not to describe any real company. Money is in KRW.
"""

from __future__ import annotations

from dataclasses import dataclass

# 4 x 4 grid of zones, named after Seoul districts. The names are labels only: the grid is a
# stylized layout (north at row 0), not real geography, and zone sizes are random.
ZONE_NAMES: tuple[str, ...] = (
    "Eunpyeong", "Jongno", "Seongbuk", "Nowon",
    "Mapo", "Jung", "Seongdong", "Gwangjin",
    "Yeongdeungpo", "Yongsan", "Gangnam", "Songpa",
    "Guro", "Gwanak", "Seocho", "Gangdong",
)  # fmt: skip


@dataclass(frozen=True)
class MarketConfig:
    """Parameters of the simulated delivery marketplace.

    Time runs in slots of ``slot_minutes`` during opening hours. Each slot, customers in each zone
    open the app at a rate that follows a lunch/dinner curve, decide whether to order with a logit
    on delivery fee and quoted ETA, and the zone's couriers (plus a share of neighbouring couriers)
    work through the resulting workload. Unserved workload carries over to the next slot.
    """

    grid_rows: int = 4
    grid_cols: int = 4
    customers_per_zone: int = 1200
    days_pre: int = 14  # pre-period, everyone in control; used for CUPED covariates
    days_exp: int = 14  # experiment period
    open_hour: int = 10
    close_hour: int = 24
    slot_minutes: int = 10

    # Demand
    sessions_per_customer_day: float = 0.6  # app opens per day for an average customer
    customer_shape: float = 0.8  # gamma shape of customer order propensity (heavy users exist)
    customer_drift_shape: float = 8.0  # gamma shape of the pre -> experiment propensity drift
    zone_size_sd: float = 0.35  # log-sd of zone demand level (fixed city geography)
    zone_day_sd: float = 0.10  # log-sd of zone-by-day demand noise
    weekend_demand: float = 1.20
    rain_prob: float = 0.20  # chance that a day is rainy, city-wide
    rain_demand: float = 1.25
    rain_slowdown: float = 1.15  # travel and courier time multiplier when raining

    # Ordering decision: P(order | session) = logistic(a - b_fee*dfee - b_eta*deta)
    base_conversion: float = 0.25  # at the base fee and a 30-minute quoted ETA
    base_fee: float = 3000.0
    beta_fee_per_1000: float = 0.15  # logit points per 1,000 KRW of delivery fee
    beta_eta_per_10min: float = 0.12  # logit points per 10 minutes of quoted ETA

    # Supply and dispatch
    courier_minutes_per_order: float = 24.0  # pickup + drop-off + return, unbatched
    peak_headroom: float = 1.3  # planned capacity / expected workload at the busiest slot
    headroom_sd: float = 0.08  # zone-to-zone spread of that headroom
    supply_flatness: float = 0.75  # capacity follows expected demand ** this (<1: flatter)
    weekend_supply: float = 1.10
    floater_share: float = 0.20  # share of each zone's couriers that also serve adjacent zones

    # Delivery time
    prep_minutes: float = 12.0
    travel_minutes: float = 13.0
    zone_time_sd: float = 2.0  # zone-to-zone sd of prep and of travel minutes
    queue_wait_scale: float = 6.0  # minutes of assignment wait at full utilization
    queue_wait_power: float = 4.0
    late_threshold_minutes: float = 45.0
    delivery_time_sd: float = 8.0  # order-to-order spread around the slot's mean ETA
    customer_eta_sd: float = 3.0  # persistent customer offset (distance to restaurants)

    # Cancellations: base + extra * logistic((eta - mid) / scale)
    cancel_base: float = 0.01
    cancel_extra: float = 0.10
    cancel_mid_minutes: float = 45.0
    cancel_scale_minutes: float = 5.0

    # Unit economics
    basket_krw: float = 24000.0
    basket_customer_sd: float = 0.35  # log-sd of a customer's average basket
    commission: float = 0.098
    courier_cost_krw: float = 3500.0  # per unbatched delivery; batched deliveries cost less

    city_seed: int = 20261214  # fixes zone sizes, courier schedules and restaurant times

    @property
    def n_zones(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def slots_per_day(self) -> int:
        return (self.close_hour - self.open_hour) * 60 // self.slot_minutes

    @property
    def n_days(self) -> int:
        return self.days_pre + self.days_exp


@dataclass(frozen=True)
class Treatment:
    """A product change that can be switched on per customer group, zone and time slot.

    ``fee_delta`` changes the delivery fee (KRW). ``batching`` turns on a dispatch rule that pairs
    orders: a share of orders, growing with courier utilization up to ``batch_max_share``, ride with
    another order, using ``batch_workload`` of a courier trip each and adding
    ``batch_extra_minutes`` to their own delivery.
    """

    name: str
    fee_delta: float = 0.0
    batching: bool = False
    batch_max_share: float = 0.5
    batch_workload: float = 0.65
    batch_extra_minutes: float = 5.0


FEE_CUT = Treatment("fee_cut", fee_delta=-1000.0)
BATCHING = Treatment("batching", batching=True)
NULL = Treatment("null")  # A/A: assignment happens, nothing changes
TREATMENTS: dict[str, Treatment] = {t.name: t for t in (FEE_CUT, BATCHING, NULL)}
