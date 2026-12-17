"""The studies. Each one runs the simulator over many replications and saves its results.

All randomness flows from ``base_seed`` through ``numpy.random.SeedSequence`` keyed by the study
and design name, so every number in ``results/`` is reproducible from a clean run.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from . import designs
from .analysis import (
    Readout,
    analyze_customer_ab,
    analyze_switchback,
    analyze_zone,
    analyze_zone_paired,
    switchback_projector,
    world_metrics,
    world_totals,
)
from .config import TREATMENTS, MarketConfig, Treatment
from .decision import (
    CONTRIBUTION_GUARDRAIL,
    PLANS,
    Plan,
    decide,
    decide_truth,
    guardrail_passes,
    primary_status,
    with_guardrail,
    with_margin,
)
from .sequential import first_crossing, msprt_reject, obrien_fleming_bounds
from .simulator import City, build_city, draw_customers, simulate
from .stats import ALPHA, Estimate, mde

METRICS = (
    "orders_lift",
    "orders_lift_cuped",
    "eta_min",
    "late_pp",
    "cancel_pp",
    "gmv_lift",
    "contribution_lift",
    "contribution_per_order",
)
# alternative inference for the switchbacks: CR2 (bias-reduced) and randomization inference
INFERENCE_VARIANTS = tuple(
    f"{m}_{v}" for v in ("cr2", "ri") for m in ("orders_lift", "eta_min", "late_pp", "cancel_pp")
)
ALL_METRICS = METRICS + INFERENCE_VARIANTS


TEST_WEEKS = 2  # the experiment period is 14 days


@dataclass(frozen=True)
class RunSpec:
    """How many replications and which seed."""

    n_reps: int = 500
    n_reps_truth: int = 1000
    n_reps_peeking: int = 1000
    chunk: int = 100
    base_seed: int = 2026
    n_reps_sensitivity: int = 300
    ri_draws: int = 1000  # re-randomizations per replication for randomization inference


def _rng(base_seed: int, *keys: str | int) -> np.random.Generator:
    key = [base_seed] + [zlib.crc32(str(k).encode()) for k in keys]
    return np.random.default_rng(np.random.SeedSequence(key))


def _chunks(n: int, size: int) -> list[int]:
    return [min(size, n - i) for i in range(0, n, size)]


# --------------------------------------------------------------------------------------------
# Ground truth

PROFILE_LAYOUTS = ((120, 60), (210, 60), (420, 60))  # city-wide layouts profiled by window of day


def layout_mask(cfg: MarketConfig, window: int, burn_in: int) -> np.ndarray:
    """Slots of the day that a switchback layout measures (all slots if window == 0)."""
    slot = np.arange(cfg.slots_per_day)
    if window == 0:
        return np.ones(slot.size, dtype=bool)
    return (slot % (window // cfg.slot_minutes)) >= burn_in // cfg.slot_minutes


def _estimand(eff: dict[str, float]) -> dict[str, float]:
    """Same names and units as the design estimates (lifts as fractions, rates in points)."""
    return {
        "orders_lift": eff["orders"],
        "orders_lift_cuped": eff["orders"],
        "gmv_lift": eff["gmv"],
        "contribution_lift": eff["contribution_total"],
        "eta_min": eff["eta_min"],
        "late_pp": eff["late_pct"],
        "cancel_pp": eff["cancel_pct"],
        "contribution_per_order": eff["contribution_per_order"],
    }


def ground_truth(
    cfg: MarketConfig, city: City, treatment: Treatment, spec: RunSpec, layouts: tuple = ()
) -> dict:
    """Global average treatment effect: all-treated world vs all-control world.

    Both worlds of a replication share the seed (common random numbers: the same customers,
    weather and zone shocks), so the per-replication difference is precise. The GATE of each
    metric is the mean over replications of (treated-world metric - control-world metric); its
    Monte Carlo SE is the sd of those differences / sqrt(R).

    ``estimand`` uses every slot of the test. ``estimand_by_layout["<window>_<burn_in>"]`` uses
    only the slots a switchback layout measures (it drops each window's burn-in minutes), so a
    switchback is compared with the effect on the same minutes of the day it actually scores.
    """
    masks = {"all": layout_mask(cfg, 0, 0)}
    masks.update({f"{w}_{b}": layout_mask(cfg, w, b) for w, b in layouts})
    # each window of the day separately (measured minutes only), for the window-length diagnostic
    slot = np.arange(cfg.slots_per_day)
    for w, b in PROFILE_LAYOUTS:
        if (w, b) in layouts:
            for k in range(cfg.slots_per_day // (w // cfg.slot_minutes)):
                masks[f"wod_{w}_{b}_{k}"] = layout_mask(cfg, w, b) & (slot // (w // cfg.slot_minutes) == k)
    abs_diffs: dict[str, list[np.ndarray]] = {}
    diffs: dict[str, dict[str, list[np.ndarray]]] = {k: {} for k in masks}
    levels: dict[str, list[np.ndarray]] = {}
    for i, n in enumerate(_chunks(spec.n_reps_truth, spec.chunk)):
        per_world = {}
        for treated in (False, True):
            rng = _rng(spec.base_seed, "truth", treatment.name, i)
            customers = draw_customers(cfg, n, rng)
            d = designs.global_world_by_slot(cfg, n, treated)
            out = simulate(
                cfg,
                city,
                treatment,
                customers,
                d.assign,
                d.period_of_step,
                d.bucket_of_step,
                d.n_buckets,
                rng,
            )
            per_world[treated] = {k: world_metrics(world_totals(out, m)) for k, m in masks.items()}
        for lay in masks:
            for k in per_world[False][lay]:
                c, t = per_world[False][lay][k], per_world[True][lay][k]
                if lay == "all":
                    levels.setdefault(k, []).append(c)
                    abs_diffs.setdefault(k, []).append(t - c)
                elif lay.startswith("wod_"):
                    levels.setdefault(f"{lay}/{k}", []).append(c)
                rel = k in ("orders", "gmv", "contribution_total")
                diffs[lay].setdefault(k, []).append(t / c - 1 if rel else t - c)
    res: dict = {"n_reps": spec.n_reps_truth, "control_level": {}, "effect": {}, "effect_mc_se": {}}
    for k in diffs["all"]:
        dv, lv = np.concatenate(diffs["all"][k]), np.concatenate(levels[k])
        res["control_level"][k] = float(lv.mean())
        res["effect"][k] = float(dv.mean())
        res["effect_mc_se"][k] = float(dv.std(ddof=1) / np.sqrt(dv.size))
    # absolute changes over the whole test (16 zones x 14 days): orders, KRW
    res["effect_absolute"] = {
        k: float(np.concatenate(abs_diffs[k]).mean()) for k in ("orders", "gmv", "contribution_total")
    }
    d_orders, d_contrib = res["effect_absolute"]["orders"], res["effect_absolute"]["contribution_total"]
    res["contribution_change_per_incremental_order_krw"] = d_contrib / d_orders if d_orders else None
    res["estimand"] = _estimand(res["effect"])
    res["estimand_by_layout"] = {
        lay: _estimand({k: float(np.concatenate(v).mean()) for k, v in diffs[lay].items()})
        for lay in masks
        if lay != "all" and not lay.startswith("wod_")
    }
    profile: dict = {}
    for w, b in PROFILE_LAYOUTS:
        keys = sorted(
            (m for m in masks if m.startswith(f"wod_{w}_{b}_")), key=lambda m: int(m.split("_")[-1])
        )
        if not keys:
            continue
        orders = np.array([np.concatenate(levels[f"{m}/orders"]).mean() for m in keys])
        profile[f"{w}_{b}"] = {
            "control_order_share": (orders / orders.sum()).tolist(),
            "orders_lift": [float(np.concatenate(diffs[m]["orders"]).mean()) for m in keys],
            "eta_min": [float(np.concatenate(diffs[m]["eta_min"]).mean()) for m in keys],
        }
    res["by_window_of_day"] = profile
    return res


# --------------------------------------------------------------------------------------------
# Running a design over replications

DesignRows = list[Readout]


def run_design(
    cfg: MarketConfig,
    city: City,
    treatment: Treatment,
    kind: str,
    spec: RunSpec,
    window: int = 60,
    burn_in: int = 20,
    n_reps: int | None = None,
    cr2: bool = False,
    ri_draws: int = 0,
) -> DesignRows:
    """Simulate and analyze ``n_reps`` replications of one design.

    ``kind``: customer | zone | zone_paired (matched pairs + regression adjustment) |
    switchback (zone x time) | switchback_city (all zones together, Bernoulli windows) |
    switchback_city_balanced (all zones together, half the windows of every day treated).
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
        elif kind == "zone_paired":
            # expected pre-period orders per zone, known before the test starts
            size = city.zone_size[None, :] * customers.theta_pre.sum((2, 3))
            d = designs.zone_matched_pairs(cfg, n, rng, size)
        elif kind in SWITCHBACK_KINDS:
            city_wide = kind != "switchback"
            balanced = kind == "switchback_city_balanced"
            d = designs.switchback(cfg, n, rng, window, burn_in, city_wide=city_wide, balanced=balanced)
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
        elif kind == "zone_paired":
            rows += analyze_zone_paired(out, d, rng)
        else:
            assert proj is not None
            rows += analyze_switchback(out, d, *proj, rng, cr2=cr2, ri_draws=ri_draws)
    return rows


def summarize(rows: DesignRows, truth: dict[str, float], metrics: tuple[str, ...] = ALL_METRICS) -> dict:
    """Bias, spread, SE calibration, CI coverage of the truth, and rejection rate per metric.

    ``rejection_rate`` is two-sided (p < ALPHA); ``share_ci_above_zero`` / ``share_ci_below_zero``
    are one-directional (the 95% CI lies entirely above / below zero). ``sd_z`` is the SD of
    (estimate - truth) / SE, about 1 when SEs are calibrated. For switchbacks,
    ``ci_coverage_t_informative`` recomputes coverage with t(informative clusters - 1) critical
    values (a diagnostic, not a recommended method).

    The MDE uses the Student t quantile with the estimator's own degrees of freedom (e.g. 14 for
    zones, 13 for a city-wide switchback); ``weeks_for_80pct_power`` scales it assuming the SE
    shrinks as 1/sqrt(test length) with the df held fixed.
    """
    out = {}
    for name in metrics:
        if name not in rows[0]:
            continue
        m = name
        base = name.removesuffix("_cr2").removesuffix("_ri")
        df = rows[0][m].df
        truth = {**truth, m: truth[base]}
        est = np.array([r[m].estimate for r in rows])
        se = np.array([r[m].se for r in rows])
        lo = np.array([r[m].ci_low for r in rows])
        hi = np.array([r[m].ci_high for r in rows])
        cover = (lo <= truth[m]) & (truth[m] <= hi)
        reject = np.array([r[m].p_value < ALPHA for r in rows])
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
            "share_ci_above_zero": float((lo > 0).mean()),
            "share_ci_below_zero": float((hi < 0).mean()),
            "sd_z": float(((est - truth[m]) / se).std(ddof=1)),
            "estimate_p05": float(np.percentile(est, 5)),
            "estimate_p95": float(np.percentile(est, 95)),
            "df": df,
            "mde_80": mde(float(se.mean()), df=df),
            # test length for 80% power at the true effect if the SE shrinks as 1/sqrt(duration);
            # only meaningful for designs whose bias is small relative to the effect
            "weeks_for_80pct_power": float(TEST_WEEKS * (mde(float(se.mean()), df=df) / truth[m]) ** 2)
            if truth[m]
            else None,
            # same, from the across-replication SD instead of the mean SE: honest when SEs are too small
            "weeks_for_80pct_power_sd": float(
                TEST_WEEKS * (mde(float(est.std(ddof=1)), df=df) / truth[m]) ** 2
            )
            if truth[m]
            else None,
        }
        if name.endswith("_ri"):  # RI has its own critical value; t-based MDEs do not apply
            out[m].update(mde_80=None, weeks_for_80pct_power=None, weeks_for_80pct_power_sd=None, df=None)
        info = np.array([r.informative_clusters or 0 for r in rows])
        if rows[0].informative_clusters is not None and np.isfinite(df) and not name.endswith("_ri"):
            crit = student_t.ppf(1 - ALPHA / 2, np.maximum(info - 1, 1))
            out[m]["mean_informative_clusters"] = float(info.mean())
            out[m]["ci_coverage_t_informative"] = float((np.abs(est - truth[m]) <= crit * se).mean())
    return out


def rows_to_frame(rows: DesignRows, **labels: str) -> pd.DataFrame:
    """Long table: one row per (replication, metric) with estimate, SE, CI, p-value and df."""
    recs = []
    for i, r in enumerate(rows):
        for m in ALL_METRICS:
            if m in r:
                recs.append({**labels, "rep": i, "metric": m, **r[m].to_dict()})
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------------------------
# Tasks: every simulation job is independent and seeded by its own key, so they can run in
# parallel and the results do not depend on the number of workers.

# Pre-specified designs for the headline comparison. The switchback layouts were fixed after a
# 100-replication pilot with different seeds (see README); the final run uses fresh seeds.
DESIGNS: dict[str, tuple[str, int, int]] = {  # name -> (kind, window minutes, burn-in minutes)
    "customer": ("customer", 0, 0),
    "zone": ("zone", 0, 0),
    "zone_paired": ("zone_paired", 0, 0),
    "switchback_zone": ("switchback", 60, 20),
    "switchback_city": ("switchback_city", 420, 60),
    "switchback_city_balanced": ("switchback_city_balanced", 420, 60),
}
DESIGN_LABELS = {
    "customer": "Customer A/B (50/50 customers)",
    "zone": "Zone randomization (8 of 16 zones)",
    "zone_paired": "Zone matched pairs + regression adjustment (8 pairs)",
    "switchback_zone": "Zone x time switchback (60-min windows, 20-min burn-in)",
    "switchback_city": "City-wide switchback, Bernoulli windows (7-hour windows, 60-min burn-in)",
    "switchback_city_balanced": "City-wide switchback, balanced within day (7-hour windows, 60-min burn-in)",
    "switchback_city_day": "City-wide day-level switchback (7 of 14 days treated, whole day)",
}
SWITCHBACK_KINDS = ("switchback", "switchback_city", "switchback_city_balanced")
CITY_KINDS = ("switchback_city", "switchback_city_balanced")
# the off-peak fee cut is read with the two designs a team would actually run
OFFPEAK_DESIGNS: dict[str, tuple[str, int, int]] = {
    "customer": DESIGNS["customer"],
    "switchback_city_balanced": DESIGNS["switchback_city_balanced"],
    # the 14:00-17:00 cut sits inside the first 7-hour window, so a 7-hour switchback leaves it off
    # on the days whose second window is treated; a day-level switchback (7 of 14 days, whole day)
    # is the design that matches the change
    "switchback_city_day": ("switchback_city_balanced", 840, 0),
}
# diagnostic for the window-length study: the same city-wide layouts with no day-level demand shocks
NO_DAY_SHOCKS = (("rain_prob", 0.0), ("weekend_demand", 1.0), ("weekend_supply", 1.0), ("zone_day_sd", 0.0))
DIAGNOSTIC_WINDOWS = (120, 210, 420)
LATE_MARGINS = (0.5, 1.0, 1.5, 2.0, 3.0)  # late-delivery guardrail margins re-applied to saved runs
SENSITIVITY: dict[str, tuple[float, ...]] = {  # customer A/B bias vs these market parameters
    "peak_headroom": (1.1, 1.3, 1.5, 1.8),
    "beta_eta_per_10min": (0.0, 0.06, 0.12, 0.24),
}
WINDOWS = (30, 60, 120, 210, 420)
BURN_INS = (0, 20, 60)


@dataclass(frozen=True)
class Task:
    """One independent, separately seeded simulation job."""

    study: str  # truth | design | window | peeking | sens_truth | sens_design | diag
    treatment: str
    kind: str = ""
    window: int = 0
    burn_in: int = 0
    name: str = ""
    cr2: bool = False
    ri: bool = False
    override: tuple = ()  # (MarketConfig field, value) pairs, for the sensitivity sweep


def build_tasks() -> list[Task]:
    """Every simulation job of a full run."""
    tasks = [Task("truth", t) for t in ("fee_cut", "batching", "fee_cut_offpeak")]
    for t in ("fee_cut", "batching", "null"):
        for name, (kind, w, b) in DESIGNS.items():
            sb = kind in SWITCHBACK_KINDS
            ri = kind in CITY_KINDS
            tasks.append(Task("design", t, kind, w, b, name, cr2=sb, ri=ri))
    for name, (kind, w, b) in OFFPEAK_DESIGNS.items():
        tasks.append(Task("design", "fee_cut_offpeak", kind, w, b, name))
    main = set(DESIGNS.values())
    for kind in ("switchback", "switchback_city"):
        for w in WINDOWS:
            for b in BURN_INS:
                if b < w and (kind, w, b) not in main:
                    tasks.append(Task("window", "fee_cut", kind, w, b))
    tasks += [Task("peeking", t) for t in ("null", "fee_cut")]
    for param, values in SENSITIVITY.items():
        for v in values:
            if v != getattr(MarketConfig(), param):
                tasks.append(Task("sens_truth", "fee_cut", name=param, override=((param, v),)))
                tasks.append(Task("sens_design", "fee_cut", "customer", name=param, override=((param, v),)))
    for w in DIAGNOSTIC_WINDOWS:
        tasks.append(
            Task("diag", "fee_cut", "switchback_city", w, 60, "no_day_shocks", override=NO_DAY_SHOCKS)
        )
    return tasks


def switchback_layouts() -> tuple[tuple[int, int], ...]:
    """Every (window, burn-in) the switchback tasks use, for the slot-aligned ground truth."""
    lay = {(w, b) for k, w, b in (*DESIGNS.values(), *OFFPEAK_DESIGNS.values()) if k in SWITCHBACK_KINDS}
    lay |= {(w, b) for w in WINDOWS for b in BURN_INS if b < w}
    return tuple(sorted(lay))


def run_task(
    task: Task, cfg: MarketConfig, spec: RunSpec
) -> dict | DesignRows | tuple[np.ndarray, np.ndarray]:
    """Run one task; returns raw per-replication output (truth dicts, design rows, peeking stats)."""
    cfg = replace(cfg, **dict(task.override))
    city = build_city(cfg)
    tr = TREATMENTS[task.treatment]
    if task.study == "truth":
        return ground_truth(cfg, city, tr, spec, switchback_layouts())
    if task.study in ("design", "window"):
        return run_design(
            cfg,
            city,
            tr,
            task.kind,
            spec,
            task.window,
            task.burn_in,
            cr2=task.cr2,
            ri_draws=spec.ri_draws if task.ri else 0,
        )
    if task.study == "sens_truth":
        return ground_truth(cfg, city, tr, replace(spec, n_reps_truth=spec.n_reps_sensitivity))
    if task.study == "sens_design":
        return run_design(cfg, city, tr, task.kind, spec, n_reps=spec.n_reps_sensitivity)
    if task.study == "diag":
        return run_design(
            cfg, city, tr, task.kind, spec, task.window, task.burn_in, n_reps=spec.n_reps_sensitivity
        )
    if task.study == "peeking":
        return daily_stats(cfg, city, tr, spec)
    raise ValueError(task.study)


def decision_shares(rows: DesignRows, plan: Plan, inference: str = "") -> dict[str, float]:
    """Share of replications ending in each call (SHIP / DON'T SHIP / NO DECISION / INVALID).

    ``inference="_ri"`` reads every metric that has a randomization-inference variant with it.
    """

    def ests(r: Readout) -> dict[str, Estimate]:
        return {k: r.estimates.get(f"{k}{inference}", v) if inference else v for k, v in r.estimates.items()}

    calls = [decide(ests(r), plan, r.srm_p)[0] for r in rows]
    return {c: calls.count(c) / len(calls) for c in sorted(set(calls))}


def guardrail_shares(rows: DesignRows, plan: Plan) -> dict[str, float]:
    """Share of replications in which the primary metric wins and in which each guardrail passes."""
    out = {
        f"primary_{plan.primary.metric}_wins": float(
            np.mean([primary_status(r[plan.primary.metric], plan.primary) == "win" for r in rows])
        )
    }
    for g in plan.guardrails:
        out[f"guardrail_{g.metric}_passes"] = float(np.mean([guardrail_passes(r[g.metric], g) for r in rows]))
    return out


# --------------------------------------------------------------------------------------------
# Study 1: bias and coverage of each design, decisions, and A/A false-positive rates


def design_truth(truth: dict, task: Task) -> dict[str, float]:
    """The estimand a design is scored against: switchbacks on their measured slots only."""
    if task.kind in SWITCHBACK_KINDS:
        return truth["estimand_by_layout"][f"{task.window}_{task.burn_in}"]
    return truth["estimand"]


def study_bias(results: dict) -> tuple[dict, pd.DataFrame]:
    """Bias, coverage and A/A rates per design; decision shares under the plan, under the plan with
    a contribution guardrail, and under other late-delivery margins (re-read, not re-simulated)."""
    summary: dict = {
        "designs_spec": {},
        "truth": {},
        "designs": {},
        "aa": {},
        "decisions": {},
        "decisions_with_contribution_guardrail": {"guardrail": vars(CONTRIBUTION_GUARDRAIL)},
        "late_margin_sensitivity": {"margins_pp": list(LATE_MARGINS)},
        "decisions_randomization_inference": {},
        "guardrail_pass": {},
    }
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
        truth = design_truth(summary["truth"][task.treatment], task)
        summary["designs"].setdefault(task.treatment, {})[task.name] = summarize(rows, truth)
        plan = PLANS[task.treatment]
        dec = summary["decisions"].setdefault(task.treatment, {"truth": decide_truth(truth, plan)})
        dec[task.name] = decision_shares(rows, plan)
        summary["guardrail_pass"].setdefault(task.treatment, {})[task.name] = guardrail_shares(rows, plan)
        if "orders_lift_ri" in rows[0]:
            dri = summary["decisions_randomization_inference"].setdefault(task.treatment, {})
            dri[task.name] = decision_shares(rows, plan, "_ri")
        plan_c = with_guardrail(plan, CONTRIBUTION_GUARDRAIL)
        dec_c = summary["decisions_with_contribution_guardrail"].setdefault(
            task.treatment, {"truth": decide_truth(truth, plan_c)}
        )
        dec_c[task.name] = decision_shares(rows, plan_c)
        if any(g.metric == "late_pp" for g in plan.guardrails):
            sens = summary["late_margin_sensitivity"].setdefault(task.treatment, {})
            sens[task.name] = {
                f"{m:g}": decision_shares(rows, with_margin(plan, "late_pp", m)) for m in LATE_MARGINS
            }
            sens.setdefault(
                "truth",
                {f"{m:g}": decide_truth(truth, with_margin(plan, "late_pp", m)) for m in LATE_MARGINS},
            )
    return summary, pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------------
# Study 2: switchback window length


def study_windows(results: dict, truth: dict) -> pd.DataFrame:
    """Bias-variance trade-off of the switchback window length, burn-in and scope (fee cut)."""
    recs = []
    for task, rows in results.items():
        main_sb = (
            task.study == "design"
            and task.treatment == "fee_cut"
            and task.kind in ("switchback", "switchback_city")
        )
        if task.study != "window" and not main_sb:
            continue
        s = summarize(rows, design_truth(truth, task), ("orders_lift", "eta_min", "late_pp"))
        scope = "city-wide" if task.kind == "switchback_city" else "zone x time"
        for m, v in s.items():
            recs.append(
                {"scope": scope, "window_min": task.window, "burn_in_min": task.burn_in, "metric": m, **v}
            )
    df = pd.DataFrame(recs)
    return df.sort_values(["metric", "scope", "window_min", "burn_in_min"]).reset_index(drop=True)


def study_window_diagnostic(results: dict, truth: dict) -> dict:
    """Why the city-wide orders SD jumps at 3.5-hour windows: the SD of the estimate with and
    without day-level demand shocks (rain, weekends, zone-day noise), and how unequal the windows
    of the day are (control order share and true effect per window, from the ground truth)."""
    sd: dict = {"with_day_shocks": {}, "no_day_shocks": {}}
    for task, rows in results.items():
        if task.study == "diag":
            key = "no_day_shocks"
        elif (
            task.study in ("window", "design")
            and task.treatment == "fee_cut"
            and task.kind == "switchback_city"
        ):
            key = "with_day_shocks"
        else:
            continue
        if task.burn_in != 60 or task.window not in DIAGNOSTIC_WINDOWS:
            continue
        for m in ("orders_lift", "eta_min"):
            est = np.array([r[m].estimate for r in rows])
            sd[key].setdefault(m, {})[str(task.window)] = {
                "sd": float(est.std(ddof=1)),
                "n_reps": int(est.size),
            }
    return {
        "note": "city-wide Bernoulli switchback, fee cut, 60-min burn-in; no_day_shocks sets rain_prob=0, "
        "weekend_demand=weekend_supply=1 and zone_day_sd=0",
        "sd_estimate": sd,
        "by_window_of_day": truth["by_window_of_day"],
    }


# --------------------------------------------------------------------------------------------
# Sensitivity: how the customer A/B bias depends on the market parameters


def study_sensitivity(results: dict) -> pd.DataFrame:
    """Customer A/B bias on orders and ETA (fee cut) as courier headroom and ETA sensitivity vary.

    The base value of each parameter reuses the main run (1,000 truth / 500 design replications);
    the other values use ``RunSpec.n_reps_sensitivity`` replications each.
    """
    base = MarketConfig()
    truths, ab = {}, {}
    for task, res in results.items():
        if task.study == "truth" and task.treatment == "fee_cut":
            for param in SENSITIVITY:
                truths[(param, getattr(base, param))] = res
        elif task.study == "design" and task.treatment == "fee_cut" and task.kind == "customer":
            for param in SENSITIVITY:
                ab[(param, getattr(base, param))] = res
        elif task.study == "sens_truth":
            truths[task.override[0]] = res
        elif task.study == "sens_design":
            ab[task.override[0]] = res
    recs = []
    for key in sorted(truths):
        t = truths[key]
        s = summarize(ab[key], t["estimand"], ("orders_lift", "eta_min", "late_pp"))
        rec = {
            "parameter": key[0],
            "value": key[1],
            "truth_reps": t["n_reps"],
            "design_reps": len(ab[key]),
            "control_eta_min": t["control_level"]["eta_min"],
            "control_courier_utilization_pct": t["control_level"]["courier_utilization_pct"],
        }
        for m, v in s.items():
            for f in ("truth", "mean_estimate", "bias", "bias_mc_se", "relative_bias", "ci_coverage"):
                rec[f"{m}_{f}"] = v[f]
        recs.append(rec)
    return pd.DataFrame(recs)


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
        df_raw = rows[0]["orders_lift"].df
        df = rows[0]["orders_lift_cuped"].df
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
            "mde_80_raw": mde(float(se_raw.mean()), df=df_raw),
            "mde_80_cuped": mde(float(se_adj.mean()), df=df),
            # the same, from the spread of the estimates across runs (the basis of variance_reduction)
            "sd_raw": float(raw.std(ddof=1)),
            "sd_cuped": float(adj.std(ddof=1)),
            "mde_80_raw_sd": mde(float(raw.std(ddof=1)), df=df_raw),
            "mde_80_cuped_sd": mde(float(adj.std(ddof=1)), df=df),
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
