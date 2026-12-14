"""Read out each experiment design the way an analyst would, from the simulator's totals.

Every function returns, for each replication in a batch, a dict ``metric -> Estimate``:

* ``orders_lift``: relative change in orders (fraction; 0.05 = +5%)
* ``orders_lift_cuped``: the same with a pre-period CUPED adjustment (customer and zone designs)
* ``eta_min``: change in mean delivery time per order, minutes
* ``late_pp`` / ``cancel_pp``: change in late-delivery / cancellation rate per order, points
* ``gmv_lift``: relative change in GMV
* ``contribution_per_order``: change in contribution per completed order, KRW

Per-order metrics are ratio metrics (sum over units of a numerator / sum of orders) and get
delta-method standard errors at the level of the randomization unit.
"""

from __future__ import annotations

import numpy as np

from .config import MarketConfig
from .designs import EXP, PRE, Design
from .simulator import Customers, SimOutput, customer_table, realize
from .stats import (
    Estimate,
    FixedEffectsProjector,
    cuped,
    make_estimate,
    ratio_metric_diff,
    relative_lift,
    srm_test,
)

RATIO_METRICS = {  # metric -> (numerator field, denominator field, scale)
    "eta_min": ("eta_sum", "orders", 1.0),
    "late_pp": ("late", "orders", 100.0),
    "cancel_pp": ("cancels", "orders", 100.0),
    "contribution_per_order": ("contribution", "completed", 1.0),
}


def _scale(est: Estimate, k: float) -> Estimate:
    return Estimate(est.estimate * k, est.se * k, est.ci_low * k, est.ci_high * k, est.p_value, est.df)


def _unit_readout(
    fields: dict[str, np.ndarray], treated: np.ndarray, pre_orders: np.ndarray, df: float
) -> dict[str, Estimate]:
    """Readout when units (customers or zones) are independent: arrays are (n_units,)."""
    t, c = treated, ~treated
    res = {
        "orders_lift": relative_lift(fields["orders"][t], fields["orders"][c], df),
        "gmv_lift": relative_lift(fields["gmv"][t], fields["gmv"][c], df),
    }
    adj = cuped(fields["orders"], pre_orders)
    res["orders_lift_cuped"] = relative_lift(adj[t], adj[c], df)
    for name, (num, den, k) in RATIO_METRICS.items():
        est = ratio_metric_diff(fields[num][t], fields[den][t], fields[num][c], fields[den][c], df)
        res[name] = _scale(est, k)
    res["srm_p"] = srm_test(np.array([t.sum(), c.sum()]))[1]  # type: ignore[assignment]
    return res


def analyze_customer_ab(
    cfg: MarketConfig, out: SimOutput, customers: Customers, rng: np.random.Generator
) -> list[dict[str, Estimate]]:
    """Customer-level A/B: customers are the units; group 1 of every zone is treated."""
    exp = customer_table(cfg, out, customers, EXP, "exp", rng)
    pre = customer_table(cfg, out, customers, PRE, "pre", rng)
    n_reps = exp.orders.shape[0]
    treated = np.zeros(exp.orders.shape[1:], dtype=bool)
    treated[:, 1, :] = True
    treated = treated.ravel()
    names = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")
    rows = []
    for r in range(n_reps):
        fields = {k: getattr(exp, k)[r].ravel().astype(float) for k in names}
        rows.append(_unit_readout(fields, treated, pre.orders[r].ravel().astype(float), float("inf")))
    return rows


def analyze_zone(out: SimOutput, design: Design, rng: np.random.Generator) -> list[dict[str, Estimate]]:
    """Zone (cluster) randomization: the 16 zones are the units; t with Z - 2 degrees of freedom."""
    out = realize(out, rng)
    names = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")
    tot = {k: getattr(out, k)[..., EXP].sum(2) for k in names}  # (R, Z)
    pre = out.orders[..., PRE].sum(2)
    n_reps, n_zones = pre.shape
    rows = []
    for r in range(n_reps):
        treated = design.assign[r, :, 0, 0]
        fields = {k: v[r].astype(float) for k, v in tot.items()}
        rows.append(_unit_readout(fields, treated, pre[r].astype(float), float(n_zones - 2)))
    return rows


def switchback_projector(cfg: MarketConfig, design: Design) -> tuple[FixedEffectsProjector, np.ndarray]:
    """Fixed effects (zone x window-of-day, day) and clusters for a switchback layout.

    Clusters are zone-days for a zone x time switchback and days for a city-wide one (where every
    zone shares the assignment, so zones within a window are not independent).
    """
    w = cfg.slots_per_day // design.window_slots
    n_periods = cfg.days_exp * w
    zone = np.repeat(np.arange(cfg.n_zones), n_periods)
    period = np.tile(np.arange(n_periods), cfg.n_zones)
    day, wod = period // w, period % w
    fe = np.zeros((zone.size, cfg.n_zones * w + cfg.days_exp))
    fe[np.arange(zone.size), zone * w + wod] = 1.0
    fe[np.arange(zone.size), cfg.n_zones * w + day] = 1.0
    clusters = day if design.city_wide else zone * cfg.days_exp + day
    return FixedEffectsProjector(fe), clusters


def analyze_switchback(
    out: SimOutput,
    design: Design,
    projector: FixedEffectsProjector,
    clusters: np.ndarray,
    rng: np.random.Generator,
) -> list[dict[str, Estimate]]:
    """Switchback: (zone, window) units, two-way fixed-effects regression, zone-day clustered SEs.

    For each count y (orders, late, ...), regress the window total on treatment plus zone x
    window-of-day and day fixed effects. The treated-world level of y is estimated as the
    control mean plus the coefficient, so ratio metrics are (m_num + b_num) / (m_den + b_den)
    minus m_num / m_den, with a delta-method SE from the joint cluster-robust covariance of the
    two coefficients. Effects measured in the burn-in part of each window are not used.
    """
    out = realize(out, rng)
    names = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")
    n_reps = out.orders.shape[0]
    d = design.assign[:, :, 0, :].reshape(n_reps, -1).T.astype(float)  # (N, R)
    ys = {k: getattr(out, k).sum(2).reshape(n_reps, -1).T for k in names}  # (N, R)

    dt = projector.residualize(d)
    sdd = (dt * dt).sum(0)
    _, cl = np.unique(clusters, return_inverse=True)
    g = cl.max() + 1
    corr = g / (g - 1) * (projector.n - 1) / (projector.n - projector.k)
    ctrl = d == 0
    beta, score, mean_c = {}, {}, {}
    for k, y in ys.items():
        yt = projector.residualize(y)
        b = (dt * yt).sum(0) / sdd
        s = np.zeros((g, n_reps))
        np.add.at(s, cl, dt * (yt - b * dt))
        beta[k], score[k] = b, s / sdd
        mean_c[k] = (y * ctrl).sum(0) / ctrl.sum(0)

    def cov(a: str, b: str) -> np.ndarray:
        return corr * (score[a] * score[b]).sum(0)

    df = float(g - 1)
    # SRM counts independent assignment units: (zone, window) cells, or windows if city-wide
    units = design.assign[:, :1, 0, :] if design.city_wide else design.assign[:, :, 0, :]
    n_treated = units.reshape(n_reps, -1).sum(1)
    n_units = units[0].size
    rows: list[dict[str, Estimate]] = [{} for _ in range(n_reps)]
    for r in range(n_reps):
        for name, field in (("orders_lift", "orders"), ("gmv_lift", "gmv")):
            m = mean_c[field][r]
            rows[r][name] = make_estimate(beta[field][r] / m, np.sqrt(cov(field, field)[r]) / m, df)
        for name, (num, den, k) in RATIO_METRICS.items():
            mn, md, bn, bd = mean_c[num][r], mean_c[den][r], beta[num][r], beta[den][r]
            r_t, r_c = (mn + bn) / (md + bd), mn / md
            grad = np.array([1 / (md + bd), -r_t / (md + bd)])
            cmat = np.array([[cov(num, num)[r], cov(num, den)[r]], [cov(num, den)[r], cov(den, den)[r]]])
            se = float(np.sqrt(grad @ cmat @ grad))
            rows[r][name] = _scale(make_estimate(r_t - r_c, se, df), k)
        rows[r]["srm_p"] = srm_test(np.array([n_treated[r], n_units - n_treated[r]]))[1]  # type: ignore[assignment]
    return rows


def world_totals(out: SimOutput) -> dict[str, np.ndarray]:
    """City-wide experiment-period totals per replication, for the ground-truth worlds."""
    names = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")
    tot = {k: getattr(out, k)[..., EXP].sum((1, 2)) for k in names}
    tot["served"] = out.served[..., EXP].sum(1)
    tot["capacity"] = out.capacity[..., EXP].sum(1)
    return tot


def world_metrics(tot: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-replication city-level metrics from :func:`world_totals`."""
    return {
        "orders": tot["orders"],
        "gmv": tot["gmv"],
        "eta_min": tot["eta_sum"] / tot["orders"],
        "late_pct": 100 * tot["late"] / tot["orders"],
        "cancel_pct": 100 * tot["cancels"] / tot["orders"],
        "contribution_per_order": tot["contribution"] / tot["completed"],
        "contribution_total": tot["contribution"],
        "courier_utilization_pct": 100 * tot["served"] / tot["capacity"],
    }
