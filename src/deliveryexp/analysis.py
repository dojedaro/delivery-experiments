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
    # one more parameter (theta) is estimated, so one fewer degree of freedom when df is finite
    res["orders_lift_cuped"] = relative_lift(adj[t], adj[c], df - 1)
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


FIELDS = ("orders", "completed", "late", "cancels", "eta_sum", "gmv", "contribution")
SWITCHBACK_METRICS = {  # metric -> (numerator, denominator or None for a lift, scale)
    "orders_lift": ("orders", None, 1.0),
    "gmv_lift": ("gmv", None, 1.0),
    **RATIO_METRICS,
}


def cluster_matrix(clusters: np.ndarray) -> np.ndarray:
    """0/1 matrix (G, N) mapping observations to clusters, so cluster sums are one matmul."""
    _, cl = np.unique(clusters, return_inverse=True)
    mat = np.zeros((cl.max() + 1, cl.size))
    mat[cl, np.arange(cl.size)] = 1.0
    return mat


def fwl_effects(projector: FixedEffectsProjector, cmat: np.ndarray, ys: dict[str, np.ndarray], d: np.ndarray):
    """Treatment coefficients, per-cluster scores / sdd (CR1 basis) and control means.

    ``d`` is (N, K): K assignment vectors (replications, or re-randomizations of one replication).
    Each y is (N, K), or (N, 1) for one replication's outcomes held fixed under re-randomization.
    Returns (beta, score, mean_c, dt, sdd, resid), dicts keyed by field.
    """
    dt = projector.residualize(d)
    sdd = (dt * dt).sum(0)
    ctrl = d == 0
    beta, score, mean_c, resid = {}, {}, {}, {}
    for k, y in ys.items():
        yt = projector.residualize(y)
        b = (dt * yt).sum(0) / sdd
        u = yt - b * dt
        beta[k], score[k], resid[k] = b, cmat @ (dt * u) / sdd, u
        mean_c[k] = (y * ctrl).sum(0) / ctrl.sum(0)
    return beta, score, mean_c, dt, sdd, resid


def switchback_readout(beta: dict, score: dict, mean_c: dict, corr: float) -> dict[str, tuple]:
    """Metric estimates and SEs (vectorized over columns) from FWL coefficients and scores.

    Lifts: b / m_c. Ratio metrics: (m_n + b_n) / (m_d + b_d) - m_n / m_d, with a delta-method SE
    from the joint cluster-robust covariance of the two coefficients.
    """
    out = {}
    for name, (num, den, k) in SWITCHBACK_METRICS.items():
        if den is None:
            m = mean_c[num]
            est, se = beta[num] / m, np.sqrt(corr * (score[num] ** 2).sum(0)) / m
        else:
            mn, md, bn, bd = mean_c[num], mean_c[den], beta[num], beta[den]
            r_t = (mn + bn) / (md + bd)
            est = r_t - mn / md
            g_n, g_d = 1 / (md + bd), -r_t / (md + bd)
            se = np.sqrt(corr * ((g_n * score[num] + g_d * score[den]) ** 2).sum(0))
        out[name] = (est * k, se * k)
    return out


def cr2_scores(projector: FixedEffectsProjector, cmat: np.ndarray, dt: np.ndarray, sdd: float, resid: dict):
    """Bias-reduced (CR2, Bell-McCaffrey) cluster scores for one replication.

    Residuals of cluster g are multiplied by (I - H_gg)^(-1/2) (pseudo-inverse square root), with H
    the hat matrix of the full regression, H = QQ' + dt dt' / sdd.
    """
    score = {k: np.zeros(cmat.shape[0]) for k in resid}
    for g in range(cmat.shape[0]):
        idx = np.flatnonzero(cmat[g])
        q, dg = projector.q[idx], dt[idx]
        h = q @ q.T + np.outer(dg, dg) / sdd
        lam, vec = np.linalg.eigh(np.eye(idx.size) - h)
        inv_sqrt = np.where(lam > 1e-8, 1 / np.sqrt(np.clip(lam, 1e-8, None)), 0.0)
        a = (vec * inv_sqrt) @ vec.T
        for k, u in resid.items():
            score[k][g] = dg @ (a @ u[idx]) / sdd
    return score


def ri_test(est: float, se: float, est_perm: np.ndarray, se_perm: np.ndarray) -> tuple[float, float]:
    """Randomization-inference p-value and critical value for a studentized statistic.

    p = (1 + #{|t*| >= |t|}) / (1 + B); the critical value is the 95th percentile of |t*|.
    """
    t_perm = np.abs(est_perm / se_perm)
    p = (1 + np.sum(t_perm >= abs(est / se))) / (1 + t_perm.size)
    return float(p), float(np.quantile(t_perm, 0.95))


def analyze_switchback(
    out: SimOutput,
    design: Design,
    projector: FixedEffectsProjector,
    clusters: np.ndarray,
    rng: np.random.Generator,
    cr2: bool = False,
    ri_draws: int = 0,
) -> list[dict[str, Estimate]]:
    """Switchback: (zone, window) units, two-way fixed-effects regression, cluster-robust SEs.

    For each count y (orders, late, ...), regress the window total on treatment plus zone x
    window-of-day and day fixed effects (solved once per layout by Frisch-Waugh-Lovell). Burn-in
    minutes are not in y. Three inference variants per metric:

    * plain names: CR1 cluster-robust SE, Student t with G - 1 df;
    * ``<metric>_cr2``: CR2 (Bell-McCaffrey bias-reduced) SE, t with G - 1 df;
    * ``<metric>_ri``: randomization inference. The design is re-run ``ri_draws`` times on the
      observed outcomes (same window-level Bernoulli(1/2) assignment; all zones together if
      city-wide). The p-value compares the observed |est / SE_CR1| to its re-randomization
      distribution, which is exact under the sharp null of no effect. The CI is
      est +/- q * SE_CR1 with q the 95th percentile of the re-randomized |t|: a calibrated
      critical value that approximates test inversion under a constant additive effect.
    """
    out = realize(out, rng)
    n_reps = out.orders.shape[0]
    d = design.assign[:, :, 0, :].reshape(n_reps, -1).T.astype(float)  # (N, R)
    ys = {k: getattr(out, k).sum(2).reshape(n_reps, -1).T for k in FIELDS}  # (N, R)
    cmat = cluster_matrix(clusters)
    g = cmat.shape[0]
    corr = g / (g - 1) * (projector.n - 1) / (projector.n - projector.k)
    df = float(g - 1)
    beta, score, mean_c, dt, sdd, resid = fwl_effects(projector, cmat, ys, d)
    main = switchback_readout(beta, score, mean_c, corr)

    # SRM counts independent assignment units: (zone, window) cells, or windows if city-wide
    units = design.assign[:, :1, 0, :] if design.city_wide else design.assign[:, :, 0, :]
    n_treated = units.reshape(n_reps, -1).sum(1)
    n_units = units[0].size
    n_zones, n_periods = design.assign.shape[1], design.assign.shape[-1]
    rows: list[dict[str, Estimate]] = [{} for _ in range(n_reps)]
    for r in range(n_reps):
        row = rows[r]
        for name, (est, se) in main.items():
            row[name] = make_estimate(est[r], se[r], df)
        row["srm_p"] = srm_test(np.array([n_treated[r], n_units - n_treated[r]]))[1]  # type: ignore[assignment]
        if cr2:
            s2 = cr2_scores(projector, cmat, dt[:, r], sdd[r], {k: v[:, r] for k, v in resid.items()})
            one = switchback_readout(
                {k: v[r : r + 1] for k, v in beta.items()},
                {k: v[:, None] for k, v in s2.items()},
                {k: v[r : r + 1] for k, v in mean_c.items()},
                1.0,
            )
            for name, (est, se) in one.items():
                row[f"{name}_cr2"] = make_estimate(est[0], se[0], df)
        if ri_draws:
            shape = (ri_draws, 1, n_periods) if design.city_wide else (ri_draws, n_zones, n_periods)
            draws = np.broadcast_to(rng.random(shape) < 0.5, (ri_draws, n_zones, n_periods))
            draws = draws.reshape(ri_draws, -1).T.astype(float)
            fixed = {k: v[:, r : r + 1] for k, v in ys.items()}
            b_ri, s_ri, m_ri, *_ = fwl_effects(projector, cmat, fixed, draws)
            perm = switchback_readout(b_ri, s_ri, m_ri, corr)
            for name, (est_p, se_p) in perm.items():
                est, se = float(main[name][0][r]), float(main[name][1][r])
                p, q = ri_test(est, se, est_p, se_p)
                row[f"{name}_ri"] = Estimate(est, se, est - q * se, est + q * se, p)
    return rows


def world_totals(out: SimOutput, slot_mask: np.ndarray) -> dict[str, np.ndarray]:
    """City-wide experiment-period totals per replication over the slots of the day in
    ``slot_mask``, from a run recorded with :func:`designs.global_world_by_slot`."""
    keep = 1 + np.flatnonzero(slot_mask)  # bucket 0 is the pre-period
    tot = {k: getattr(out, k)[..., keep].sum((1, 2, 3)) for k in FIELDS}
    tot["served"] = out.served[..., keep].sum((1, 2))
    tot["capacity"] = out.capacity[..., keep].sum((1, 2))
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
