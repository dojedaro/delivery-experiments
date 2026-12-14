"""The five studies. Each one runs the simulator over many replications and saves its results.

All randomness flows from ``base_seed`` through ``numpy.random.SeedSequence`` keyed by the study
and design name, so every number in ``results/`` is reproducible from a clean run.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import designs
from .analysis import (
    analyze_customer_ab,
    analyze_switchback,
    analyze_zone,
    switchback_projector,
    world_metrics,
    world_totals,
)
from .config import TREATMENTS, MarketConfig, Treatment
from .decision import PLANS, decide, decide_truth
from .sequential import first_crossing, msprt_reject, obrien_fleming_bounds
from .simulator import City, build_city, draw_customers, simulate
from .stats import Estimate, mde

METRICS = (
    "orders_lift",
    "orders_lift_cuped",
    "eta_min",
    "late_pp",
    "cancel_pp",
    "gmv_lift",
    "contribution_per_order",
)


TEST_WEEKS = 2  # the experiment period is 14 days


@dataclass(frozen=True)
class RunSpec:
    """How many replications and which seed."""

    n_reps: int = 500
    n_reps_truth: int = 1000
    n_reps_peeking: int = 1000
    chunk: int = 100
    base_seed: int = 2026


def _rng(base_seed: int, *keys: str | int) -> np.random.Generator:
    key = [base_seed] + [zlib.crc32(str(k).encode()) for k in keys]
    return np.random.default_rng(np.random.SeedSequence(key))


def _chunks(n: int, size: int) -> list[int]:
    return [min(size, n - i) for i in range(0, n, size)]


# --------------------------------------------------------------------------------------------
# Ground truth


def ground_truth(cfg: MarketConfig, city: City, treatment: Treatment, spec: RunSpec) -> dict:
    """Global average treatment effect: all-treated world vs all-control world.

    Both worlds of a replication share the seed (common random numbers: the same customers,
    weather and zone shocks), so the per-replication difference is precise. The GATE of each
    metric is the mean over replications of (treated-world metric - control-world metric); its
    Monte Carlo SE is the sd of those differences / sqrt(R).
    """
    diffs: dict[str, list[np.ndarray]] = {}
    levels: dict[str, list[np.ndarray]] = {}
    for i, n in enumerate(_chunks(spec.n_reps_truth, spec.chunk)):
        per_world = {}
        for treated in (False, True):
            rng = _rng(spec.base_seed, "truth", treatment.name, i)
            customers = draw_customers(cfg, n, rng)
            d = designs.global_world(cfg, n, treated)
            out = simulate(
                cfg, city, treatment, customers, d.assign, d.period_of_step, d.bucket_of_step, 2, rng
            )
            per_world[treated] = world_metrics(world_totals(out))
        for k in per_world[False]:
            c, t = per_world[False][k], per_world[True][k]
            levels.setdefault(k, []).append(c)
            if k in ("orders", "gmv", "contribution_total"):
                diffs.setdefault(k, []).append(t / c - 1)
            else:
                diffs.setdefault(k, []).append(t - c)
    res = {"n_reps": spec.n_reps_truth, "control_level": {}, "effect": {}, "effect_mc_se": {}}
    for k in diffs:
        dv, lv = np.concatenate(diffs[k]), np.concatenate(levels[k])
        res["control_level"][k] = float(lv.mean())
        res["effect"][k] = float(dv.mean())
        res["effect_mc_se"][k] = float(dv.std(ddof=1) / np.sqrt(dv.size))
    eff = res["effect"]
    # same names and units as the design estimates (lifts as fractions, rates in points)
    res["estimand"] = {
        "orders_lift": eff["orders"],
        "orders_lift_cuped": eff["orders"],
        "gmv_lift": eff["gmv"],
        "eta_min": eff["eta_min"],
        "late_pp": eff["late_pct"],
        "cancel_pp": eff["cancel_pct"],
        "contribution_per_order": eff["contribution_per_order"],
    }
    return res


# --------------------------------------------------------------------------------------------
# Running a design over replications

DesignRows = list[dict[str, Estimate | float]]


def run_design(
    cfg: MarketConfig,
    city: City,
    treatment: Treatment,
    kind: str,
    spec: RunSpec,
    window: int = 60,
    burn_in: int = 20,
    n_reps: int | None = None,
) -> DesignRows:
    """Simulate and analyze ``n_reps`` replications of one design.

    ``kind``: customer | zone | switchback (zone x time) | switchback_city (all zones together).
    """
    n_total = spec.n_reps if n_reps is None else n_reps
    rows: DesignRows = []
    proj = None
    for i, n in enumerate(_chunks(n_total, spec.chunk)):
        rng = _rng(spec.base_seed, "design", treatment.name, kind, window, burn_in, i)
        customers = draw_customers(cfg, n, rng)
        if kind == "customer":
            d = designs.customer_ab(cfg, n)
        elif kind == "zone":
            d = designs.zone_randomized(cfg, n, rng)
        elif kind in ("switchback", "switchback_city"):
            d = designs.switchback(cfg, n, rng, window, burn_in, city_wide=kind == "switchback_city")
            if proj is None:
                proj = switchback_projector(cfg, d)
        else:
            raise ValueError(kind)
        out = simulate(
            cfg, city, treatment, customers, d.assign, d.period_of_step, d.bucket_of_step, d.n_buckets, rng
        )
        if kind == "customer":
            rows += analyze_customer_ab(cfg, out, customers, rng)
        elif kind == "zone":
            rows += analyze_zone(out, d, rng)
        else:
            assert proj is not None
            rows += analyze_switchback(out, d, *proj, rng)
    return rows


def summarize(rows: DesignRows, truth: dict[str, float], metrics: tuple[str, ...] = METRICS) -> dict:
    """Bias, spread, SE calibration, CI coverage of the truth, and rejection rate per metric."""
    out = {}
    for m in metrics:
        if m not in rows[0]:
            continue
        est = np.array([r[m].estimate for r in rows])  # type: ignore[union-attr]
        se = np.array([r[m].se for r in rows])  # type: ignore[union-attr]
        cover = np.array([r[m].covers(truth[m]) for r in rows])  # type: ignore[union-attr]
        reject = np.array([r[m].p_value < 0.05 for r in rows])  # type: ignore[union-attr]
        bias = est.mean() - truth[m]
        out[m] = {
            "truth": truth[m],
            "mean_estimate": float(est.mean()),
            "bias": float(bias),
            "bias_mc_se": float(est.std(ddof=1) / np.sqrt(est.size)),
            "relative_bias": float(bias / truth[m]) if truth[m] != 0 else None,
            "sd_estimate": float(est.std(ddof=1)),
            "mean_se": float(se.mean()),
            "rmse": float(np.sqrt(((est - truth[m]) ** 2).mean())),
            "ci_coverage": float(cover.mean()),
            "rejection_rate": float(reject.mean()),
            "estimate_p05": float(np.percentile(est, 5)),
            "estimate_p95": float(np.percentile(est, 95)),
            "mde_80": mde(float(se.mean())),
            # test length for 80% power at the true effect if the SE shrinks as 1/sqrt(duration);
            # only meaningful for designs whose bias is small relative to the effect
            "weeks_for_80pct_power": float(TEST_WEEKS * (mde(float(se.mean())) / truth[m]) ** 2)
            if truth[m]
            else None,
        }
    return out


def rows_to_frame(rows: DesignRows, **labels: str) -> pd.DataFrame:
    recs = []
    for i, r in enumerate(rows):
        for m in METRICS:
            if m in r:
                e = r[m]
                recs.append({**labels, "rep": i, "metric": m, **e.to_dict()})  # type: ignore[union-attr]
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------------------------
# Tasks: every simulation job is independent and seeded by its own key, so they can run in
# parallel and the results do not depend on the number of workers.

# Pre-specified designs for the headline comparison. The switchback layouts were fixed after a
# 100-replication pilot with different seeds (see README); the final run uses fresh seeds.
DESIGNS: dict[str, tuple[str, int, int]] = {  # name -> (kind, window minutes, burn-in minutes)
    "customer": ("customer", 0, 0),
    "zone": ("zone", 0, 0),
    "switchback_zone": ("switchback", 60, 20),
    "switchback_city": ("switchback_city", 420, 60),
}
DESIGN_LABELS = {
    "customer": "Customer A/B (50/50 customers)",
    "zone": "Zone randomization (8 of 16 zones)",
    "switchback_zone": "Zone x time switchback (60-min windows, 20-min burn-in)",
    "switchback_city": "City-wide switchback (7-hour windows, 60-min burn-in)",
}
WINDOWS = (30, 60, 120, 210, 420)
BURN_INS = (0, 20, 60)


@dataclass(frozen=True)
class Task:
    study: str  # truth | design | window | peeking
    treatment: str
    kind: str = ""
    window: int = 0
    burn_in: int = 0
    name: str = ""


def build_tasks() -> list[Task]:
    tasks = [Task("truth", t) for t in ("fee_cut", "batching")]
    for t in ("fee_cut", "batching", "null"):
        for name, (kind, w, b) in DESIGNS.items():
            tasks.append(Task("design", t, kind, w, b, name))
    main = set(DESIGNS.values())
    for kind in ("switchback", "switchback_city"):
        for w in WINDOWS:
            for b in BURN_INS:
                if b < w and (kind, w, b) not in main:
                    tasks.append(Task("window", "fee_cut", kind, w, b))
    tasks += [Task("peeking", t) for t in ("null", "fee_cut")]
    return tasks


def run_task(task: Task, cfg: MarketConfig, spec: RunSpec):
    """Run one task; returns raw per-replication output (truth dicts, design rows, peeking stats)."""
    city = build_city(cfg)
    tr = TREATMENTS[task.treatment]
    if task.study == "truth":
        return ground_truth(cfg, city, tr, spec)
    if task.study in ("design", "window"):
        return run_design(cfg, city, tr, task.kind, spec, task.window, task.burn_in)
    if task.study == "peeking":
        return daily_stats(cfg, city, tr, spec)
    raise ValueError(task.study)


def _decisions(rows: DesignRows, plan) -> dict[str, float]:
    calls = [decide({k: v for k, v in r.items() if k != "srm_p"}, plan, r["srm_p"])[0] for r in rows]  # type: ignore[arg-type]
    return {c: calls.count(c) / len(calls) for c in sorted(set(calls))}


# --------------------------------------------------------------------------------------------
# Study 1: bias and coverage of each design, decisions, and A/A false-positive rates


def study_bias(results: dict) -> tuple[dict, pd.DataFrame]:
    summary: dict = {"designs_spec": {}, "truth": {}, "designs": {}, "aa": {}, "decisions": {}}
    for name, (kind, w, b) in DESIGNS.items():
        summary["designs_spec"][name] = {
            "label": DESIGN_LABELS[name],
            "kind": kind,
            "window_min": w,
            "burn_in_min": b,
        }
    frames = []
    zero = dict.fromkeys(METRICS, 0.0)
    for task, res in results.items():
        if task.study == "truth":
            summary["truth"][task.treatment] = res
    for task, rows in results.items():
        if task.study != "design":
            continue
        frames.append(rows_to_frame(rows, treatment=task.treatment, design=task.name))
        if task.treatment == "null":
            summary["aa"][task.name] = summarize(rows, zero)
            continue
        truth = summary["truth"][task.treatment]["estimand"]
        summary["designs"].setdefault(task.treatment, {})[task.name] = summarize(rows, truth)
        plan = PLANS[task.treatment]
        dec = summary["decisions"].setdefault(task.treatment, {"truth": decide_truth(truth, plan)})
        dec[task.name] = _decisions(rows, plan)
    return summary, pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------------
# Study 2: switchback window length


def study_windows(results: dict, truth: dict[str, float]) -> pd.DataFrame:
    """Bias-variance trade-off of the switchback window length, burn-in and scope (fee cut)."""
    recs = []
    for task, rows in results.items():
        main_sb = (
            task.study == "design" and task.treatment == "fee_cut" and task.kind.startswith("switchback")
        )
        if task.study != "window" and not main_sb:
            continue
        s = summarize(rows, truth, ("orders_lift", "eta_min", "late_pp"))
        scope = "city-wide" if task.kind == "switchback_city" else "zone x time"
        for m, v in s.items():
            recs.append(
                {"scope": scope, "window_min": task.window, "burn_in_min": task.burn_in, "metric": m, **v}
            )
    df = pd.DataFrame(recs)
    return df.sort_values(["metric", "scope", "window_min", "burn_in_min"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Study 3: CUPED


def study_cuped(results: dict, bias_summary: dict) -> dict:
    """Variance reduction from CUPED on the orders lift (customer and zone designs)."""
    res = {}
    for task, rows in results.items():
        if task.study != "design" or task.kind not in ("customer", "zone"):
            continue
        raw = np.array([r["orders_lift"].estimate for r in rows])
        adj = np.array([r["orders_lift_cuped"].estimate for r in rows])
        se_raw = np.array([r["orders_lift"].se for r in rows])
        se_adj = np.array([r["orders_lift_cuped"].se for r in rows])
        var_ratio = adj.var(ddof=1) / raw.var(ddof=1)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, raw.size, (2000, raw.size))
        boot = adj[idx].var(1, ddof=1) / raw[idx].var(1, ddof=1)
        df = 14.0 if task.kind == "zone" else float("inf")
        entry = {
            "n_reps": int(raw.size),
            "variance_reduction": float(1 - var_ratio),
            "variance_reduction_ci95": [
                float(1 - np.percentile(boot, 97.5)),
                float(1 - np.percentile(boot, 2.5)),
            ],
            "mean_se_raw": float(se_raw.mean()),
            "mean_se_cuped": float(se_adj.mean()),
            "se_reduction": float(1 - se_adj.mean() / se_raw.mean()),
            "equivalent_sample_size_saving": float(1 - var_ratio),
            "mde_80_raw": mde(float(se_raw.mean()), df=df),
            "mde_80_cuped": mde(float(se_adj.mean()), df=df),
        }
        if task.treatment == "null":
            src = bias_summary["aa"][task.name]
        else:
            src = bias_summary["designs"][task.treatment][task.name]
        for k, m in (("raw", "orders_lift"), ("cuped", "orders_lift_cuped")):
            entry[f"ci_coverage_{k}"] = src[m]["ci_coverage"]
            entry[f"bias_{k}"] = src[m]["bias"]
        res[f"{task.treatment}/{task.name}"] = entry
    return res


# --------------------------------------------------------------------------------------------
# Study 4: peeking


def daily_stats(cfg: MarketConfig, city: City, treatment: Treatment, spec: RunSpec):
    """Customer A/B read once a day: difference in orders per customer per day, at each look.

    Returns (estimate, variance), each (R, days).
    """
    thetas, variances = [], []
    for i, n in enumerate(_chunks(spec.n_reps_peeking, spec.chunk)):
        rng = _rng(spec.base_seed, "peeking", treatment.name, i)
        customers = draw_customers(cfg, n, rng)
        d = designs.customer_ab_daily(cfg, n)
        out = simulate(
            cfg, city, treatment, customers, d.assign, d.period_of_step, d.bucket_of_step, d.n_buckets, rng
        )
        probs = customers.theta_exp / customers.theta_exp.sum(-1, keepdims=True)
        cum = np.zeros(customers.theta_exp.shape)
        th = np.zeros((n, cfg.days_exp))
        va = np.zeros((n, cfg.days_exp))
        for k in range(cfg.days_exp):
            cum += rng.multinomial(out.orders[..., k].astype(np.int64), probs)
            t, c = cum[:, :, 1, :].reshape(n, -1), cum[:, :, 0, :].reshape(n, -1)
            th[:, k] = (t.mean(1) - c.mean(1)) / (k + 1)
            va[:, k] = (t.var(1, ddof=1) / t.shape[1] + c.var(1, ddof=1) / c.shape[1]) / (k + 1) ** 2
        thetas.append(th)
        variances.append(va)
    return np.concatenate(thetas), np.concatenate(variances)


def study_peeking(results: dict, cfg: MarketConfig) -> dict:
    """False-positive rate of daily peeking vs O'Brien-Fleming and mSPRT, and their power."""
    k = cfg.days_exp
    z95 = float(norm.ppf(0.975))
    obf = obrien_fleming_bounds(k, 0.05)
    naive = np.full(k, z95)
    fixed = np.r_[np.full(k - 1, np.inf), z95]
    # mixture scale fixed before the experiment: 10% of the planned orders per customer per day
    tau = 0.10 * cfg.sessions_per_customer_day * cfg.base_conversion
    res: dict = {"looks": k, "obf_bounds": obf.tolist(), "msprt_tau": tau, "scenarios": {}}
    for task, value in results.items():
        if task.study != "peeking":
            continue
        th, va = value
        z = th / np.sqrt(va)
        stops = {
            "fixed_horizon": first_crossing(z, fixed),
            "naive_daily_peeking": first_crossing(z, naive),
            "obrien_fleming": first_crossing(z, obf),
            "msprt": msprt_reject(th, va, tau**2),
        }
        sc: dict = {"n_reps": int(z.shape[0])}
        for name, s in stops.items():
            rate = float((s >= 0).mean())
            hit = s[s >= 0] + 1
            sc[name] = {
                "rejection_rate": rate,
                "rejection_rate_mc_se": float(np.sqrt(rate * (1 - rate) / s.size)),
                "median_stop_day": float(np.median(hit)) if hit.size else None,
                "mean_stop_day": float(hit.mean()) if hit.size else None,
            }
        sc["naive_cumulative_fpr_by_day"] = [
            float((np.abs(z[:, : j + 1]) >= z95).any(1).mean()) for j in range(k)
        ]
        res["scenarios"]["aa" if task.treatment == "null" else task.treatment] = sc
    return res
