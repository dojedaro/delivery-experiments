"""README-ready numbers and tables, generated from the saved results.

``write_headline`` writes ``results/headline.json``: ``numbers`` (named strings quoted in the README
prose) and ``tables`` (Markdown tables pasted into the README). ``tests/test_readme_numbers.py``
checks that the README contains every one of them, so a README number cannot drift from the
pipeline's output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .decision import DONT_SHIP, NO_DECISION, SHIP

MINUS = "−"


def signed(x: float, nd: int = 1, unit: str = "") -> str:
    """'+8.7' / '−1.78' (typographic minus), with an optional unit suffix."""
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        s = f"{0:+.{nd}f}"
    return s.replace("-", MINUS) + unit


def lift(x: float, nd: int = 1) -> str:
    """A fractional lift as a signed percentage: 0.087 -> '+8.7%'."""
    return signed(x * 100, nd, "%")


def share(x: float) -> str:
    """A share as a percentage; 0 and 1 are printed as '0%' and '100%'."""
    if x in (0.0, 1.0):
        return f"{x * 100:.0f}%"
    return f"{x * 100:.1f}%"


def weeks(x: float) -> str:
    """Weeks for 80% power; under one week is printed as '<1' (the extrapolation is meaningless there)."""
    return "<1" if x < 1 else f"{x:.1f}"


def _load(results: Path, name: str) -> dict:
    return json.loads((results / name).read_text(encoding="utf-8"))


def _md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


CITY, BAL, DAY = "switchback_city", "switchback_city_balanced", "switchback_city_day"
NAMES = {
    "customer": "Customer A/B, 50/50",
    "zone": "Zone randomization, 8 of 16 zones",
    "zone_paired": "Zone matched pairs + regression adjustment",
    "switchback_zone": "Zone × time switchback, 60-min windows",
    CITY: "City-wide switchback, 7 h, Bernoulli windows",
    BAL: "**City-wide switchback, 7 h, balanced (recommended)**",
}


def build(results: Path) -> dict:
    """All README numbers and tables, as strings."""
    comp = _load(results, "design_comparison.json")
    truth = _load(results, "ground_truth.json")
    cuped = _load(results, "cuped.json")
    peek = _load(results, "peeking.json")
    diag = _load(results, "switchback_window_diagnostic.json")
    dz = comp["designs"]
    dec, decc = comp["decisions"], comp["decisions_with_contribution_guardrail"]
    marg = comp["late_margin_sensitivity"]
    tf, tb = truth["fee_cut"], truth["batching"]

    def g(tr: str, d: str, m: str, f: str = "mean_estimate") -> float:
        return dz[tr][d][m][f]

    n: dict[str, str] = {}
    T: dict[str, str] = {}

    # ---- headline
    over = g("fee_cut", "customer", "orders_lift") / tf["estimand"]["orders_lift"] - 1
    n["overstatement"] = (
        f"by {over * 100:.0f}% ({lift(g('fee_cut', 'customer', 'orders_lift'))} "
        f"vs. a true {lift(tf['estimand']['orders_lift'])})"
    )
    n["fee_eta_truth_short"] = f"{signed(tf['estimand']['eta_min'], 1)}-minute delivery-time cost"

    def calls(tr: str, d: str, src: dict = dec) -> str:
        c = src[tr][d]
        return f"{share(c.get(SHIP, 0))} / {share(c.get(DONT_SHIP, 0))} / {share(c.get(NO_DECISION, 0))}"

    mm = lambda tr, d, m: dz[tr][d][m]["truth"]  # noqa: E731
    rows = [
        [
            "Fee cut: orders",
            lift(tf["estimand"]["orders_lift"]),
            lift(g("fee_cut", "customer", "orders_lift")),
            lift(g("fee_cut", BAL, "orders_lift")) + " ¹",
        ],
        [
            "Fee cut: delivery time, min",
            signed(tf["estimand"]["eta_min"], 2),
            signed(g("fee_cut", "customer", "eta_min"), 2),
            signed(g("fee_cut", BAL, "eta_min"), 2) + " ¹",
        ],
        [
            "Batching: delivery time, min",
            signed(tb["estimand"]["eta_min"], 2),
            signed(g("batching", "customer", "eta_min"), 2),
            signed(g("batching", BAL, "eta_min"), 2) + " ¹",
        ],
        [
            "Fee cut (should not ship): says SHIP",
            "",
            share(dec["fee_cut"]["customer"].get(SHIP, 0)),
            share(dec["fee_cut"][BAL].get(SHIP, 0)),
        ],
        [
            "Batching (should ship): SHIP / DON'T SHIP / no decision",
            "",
            calls("batching", "customer"),
            calls("batching", BAL),
        ],
        [
            "Fee cut: late-delivery CI entirely above zero",
            "",
            share(g("fee_cut", "customer", "late_pp", "share_ci_above_zero")),
            share(g("fee_cut", BAL, "late_pp", "share_ci_above_zero")),
        ],
    ]
    T["first_screen"] = _md(["", "Truth", "Customer A/B", "City-wide switchback (balanced)"], rows)
    n["first_screen_footnote"] = (
        f"{lift(mm('fee_cut', BAL, 'orders_lift'))}, {signed(mm('fee_cut', BAL, 'eta_min'), 2)} and "
        f"{signed(mm('batching', BAL, 'eta_min'), 2)} min"
    )

    # ---- results tables (all designs)
    order = ["customer", "zone", "zone_paired", "switchback_zone", CITY, BAL]

    def rng5(tr: str, d: str, m: str, k: float, nd: int) -> str:
        lo, hi = g(tr, d, m, "estimate_p05") * k, g(tr, d, m, "estimate_p95") * k
        return f"{signed(lo, nd)} to {signed(hi, nd)}"

    rows = []
    for d in order:
        rows.append(
            [
                NAMES[d],
                f"{lift(g('fee_cut', d, 'orders_lift'))} ({rng5('fee_cut', d, 'orders_lift', 100, 1)})",
                lift(mm("fee_cut", d, "orders_lift")),
                share(g("fee_cut", d, "orders_lift", "ci_coverage")),
                f"{signed(g('fee_cut', d, 'eta_min'), 2)} ({rng5('fee_cut', d, 'eta_min', 1, 2)})",
                signed(mm("fee_cut", d, "eta_min"), 2),
                share(g("fee_cut", d, "eta_min", "ci_coverage")),
                f"{signed(g('fee_cut', d, 'late_pp'), 2)} ({signed(mm('fee_cut', d, 'late_pp'), 2)})",
            ]
        )
    T["fee_cut"] = _md(
        [
            "Design",
            "Orders lift: mean (5–95%)",
            "Truth",
            "Coverage",
            "Delivery time, min: mean (5–95%)",
            "Truth",
            "Coverage",
            "Late deliveries, pp (truth)",
        ],
        rows,
    )
    rows = []
    for d in order:
        rows.append(
            [
                NAMES[d],
                f"{lift(g('batching', d, 'orders_lift'))} ({lift(mm('batching', d, 'orders_lift'))})",
                f"{signed(g('batching', d, 'eta_min'), 2)} ({signed(mm('batching', d, 'eta_min'), 2)})",
                signed(g("batching", d, "eta_min", "sd_estimate"), 2).lstrip("+"),
                share(g("batching", d, "eta_min", "ci_coverage")),
                f"{signed(g('batching', d, 'late_pp'), 2)} ({signed(mm('batching', d, 'late_pp'), 2)})",
            ]
        )
    T["batching"] = _md(
        [
            "Design",
            "Orders lift (truth)",
            "Delivery time, min (truth)",
            "SD of delivery time",
            "Coverage (time)",
            "Late deliveries, pp (truth)",
        ],
        rows,
    )

    # ---- balanced vs Bernoulli
    def ratio(tr: str, m: str) -> float:
        return (g(tr, BAL, m, "sd_estimate") / g(tr, CITY, m, "sd_estimate")) ** 2

    rows = []
    for tr, m, label, k, nd in (
        ("fee_cut", "orders_lift", "Fee cut: orders lift, pp", 100, 2),
        ("fee_cut", "eta_min", "Fee cut: delivery time, min", 1, 2),
        ("fee_cut", "late_pp", "Fee cut: late deliveries, pp", 1, 2),
        ("batching", "eta_min", "Batching: delivery time, min", 1, 2),
    ):
        rows.append(
            [
                label,
                f"{signed(g(tr, CITY, m, 'bias') * k, nd)} / {g(tr, CITY, m, 'sd_estimate') * k:.{nd}f}",
                f"{signed(g(tr, BAL, m, 'bias') * k, nd)} / {g(tr, BAL, m, 'sd_estimate') * k:.{nd}f}",
                f"{ratio(tr, m):.2f}",
                f"{weeks(g(tr, CITY, m, 'weeks_for_80pct_power_sd'))} → "
                f"{weeks(g(tr, BAL, m, 'weeks_for_80pct_power_sd'))}",
            ]
        )
    T["balanced"] = _md(
        [
            "Metric",
            "Bernoulli: bias / SD",
            "Balanced: bias / SD",
            "Variance ratio (balanced / Bernoulli)",
            "Weeks for 80% power, Bernoulli → balanced",
        ],
        rows,
    )
    n["bal_informative"] = f"{g('fee_cut', CITY, 'eta_min', 'mean_informative_clusters'):.1f} of 14"

    # ---- inference
    aa = comp["aa"]

    def trio(src: dict, suffix: str, f: str) -> str:
        return " / ".join(share(src[f"{m}{suffix}"][f]) for m in ("orders_lift", "eta_min", "late_pp"))

    rows = []
    for d, lab in ((CITY, "Bernoulli"), (BAL, "Balanced")):
        for suffix, inf in (
            ("", "CR1, t(13)"),
            ("_cr2", "CR2, t(13)"),
            ("_ri", "RI p-values; CI ≈ est ± RI critical value × SE"),
        ):
            rows.append(
                [
                    f"{lab}: {inf}",
                    trio(aa[d], suffix, "rejection_rate"),
                    trio(dz["fee_cut"][d], suffix, "ci_coverage"),
                    trio(dz["batching"][d], suffix, "ci_coverage"),
                ]
            )
    T["inference"] = _md(
        [
            "City-wide switchback",
            "A/A false-positive rate: orders / time / late",
            "Fee cut coverage: orders / time / late",
            "Batching coverage: orders / time / late",
        ],
        rows,
    )
    rows = []
    for d, lab in ((CITY, "Bernoulli"), (BAL, "Balanced")):
        rows.append(
            [
                lab,
                f"{g('fee_cut', d, 'eta_min', 'mean_informative_clusters'):.1f}",
                f"{share(g('fee_cut', d, 'eta_min', 'ci_coverage'))} / "
                f"{share(g('batching', d, 'eta_min', 'ci_coverage'))}",
                f"{share(g('fee_cut', d, 'eta_min', 'ci_coverage_t_informative'))} / "
                f"{share(g('batching', d, 'eta_min', 'ci_coverage_t_informative'))}",
                f"{g('fee_cut', d, 'eta_min', 'sd_z'):.2f} / {g('batching', d, 'eta_min', 'sd_z'):.2f}",
                f"{g('fee_cut', d, 'eta_min', 'sd_estimate') / g('fee_cut', d, 'eta_min', 'mean_se'):.2f}",
            ]
        )
    T["coverage_diag"] = _md(
        [
            "City-wide switchback",
            "Informative days (mean)",
            "Delivery-time coverage, t(13): fee cut / batching",
            "With t(informative days − 1)",
            "SD of (estimate − truth) / SE: fee cut / batching",
            "SD across runs / mean SE (fee cut)",
        ],
        rows,
    )

    # ---- decisions
    rows = []
    for d in order:
        rows.append(
            [
                NAMES[d],
                share(dec["fee_cut"][d].get(SHIP, 0)),
                share(g("fee_cut", d, "late_pp", "share_ci_above_zero")),
                calls("batching", d),
                share(decc["fee_cut"][d].get(SHIP, 0)),
                calls("batching", d, decc),
            ]
        )
    T["decisions"] = _md(
        [
            "Design",
            "Fee cut: SHIP (wrong)",
            "Fee cut: late CI above zero",
            "Batching: SHIP / DON'T SHIP / no decision",
            "+ contribution guardrail: fee cut SHIP",
            "+ contribution guardrail: batching SHIP / DON'T / none",
        ],
        rows,
    )
    n["contribution_total"] = lift(tf["estimand"]["contribution_lift"])
    n["contribution_per_order_level"] = (
        f"{tf['control_level']['contribution_per_order']:,.0f} → "
        f"{tf['control_level']['contribution_per_order'] + tf['estimand']['contribution_per_order']:,.0f} KRW"
    )
    n["contribution_per_incremental_order"] = (
        f"{-tf['contribution_change_per_incremental_order_krw']:,.0f} KRW"
    )
    n["batching_contribution"] = lift(tb["estimand"]["contribution_lift"])

    # ---- margin sensitivity
    rows = []
    for m in marg["margins_pp"]:
        k = f"{m:g}"
        rows.append(
            [
                f"{k} pp" + (" (plan)" if k == "2" else ""),
                share(marg["fee_cut"]["customer"][k].get(SHIP, 0)),
                share(marg["fee_cut"][BAL][k].get(SHIP, 0)),
                marg["fee_cut"]["truth"][k],
                share(marg["batching"]["customer"][k].get(SHIP, 0)),
                share(marg["batching"][BAL][k].get(SHIP, 0)),
                marg["batching"]["truth"][k],
            ]
        )
    T["margins"] = _md(
        [
            "Late-delivery margin",
            "Fee cut: customer A/B SHIP",
            "Fee cut: balanced switchback SHIP",
            "Fee cut: call on truth",
            "Batching: customer A/B SHIP",
            "Batching: balanced switchback SHIP",
            "Batching: call on truth",
        ],
        rows,
    )

    # ---- off-peak fee cut
    if "fee_cut_offpeak" in dz:

        def go(d: str, m: str, f: str = "mean_estimate") -> float:
            return g("fee_cut_offpeak", d, m, f)

        rows = []
        for d, lab in (
            ("customer", "Customer A/B"),
            (BAL, "City-wide switchback, 7 h, balanced"),
            (DAY, "City-wide day-level switchback, 7 of 14 days"),
        ):
            rows.append(
                [
                    lab,
                    f"{lift(go(d, 'orders_lift'))} ({lift(go(d, 'orders_lift', 'truth'), 2)})",
                    f"{signed(go(d, 'eta_min'), 2)} ({signed(go(d, 'eta_min', 'truth'), 2)})",
                    f"{signed(go(d, 'late_pp'), 2)} ({signed(go(d, 'late_pp', 'truth'), 2)})",
                    f"{lift(go(d, 'contribution_lift'))} ({lift(go(d, 'contribution_lift', 'truth'))})",
                    f"{go(d, 'orders_lift', 'sd_estimate') * 100:.1f} pp",
                    calls("fee_cut_offpeak", d),
                ]
            )
        T["offpeak"] = _md(
            [
                "Design (off-peak cut)",
                "Orders (truth)",
                "Delivery time, min (truth)",
                "Late deliveries, pp (truth)",
                "Total contribution (truth)",
                "SD of orders lift",
                "SHIP / DON'T SHIP / no decision",
            ],
            rows,
        )
        to = truth["fee_cut_offpeak"]["estimand"]
        n["offpeak_truth"] = (
            f"{lift(to['orders_lift'])} orders, {signed(to['eta_min'], 2)} min delivery time and "
            f"{signed(to['late_pp'], 2)} pp late deliveries over the whole day"
        )
        gp = comp["guardrail_pass"]["fee_cut_offpeak"]
        n["offpeak_late_pass"] = share(gp[BAL]["guardrail_late_pp_passes"])
        n["offpeak_day_ship"] = share(dec["fee_cut_offpeak"][DAY].get(SHIP, 0))
        n["offpeak_bal_dont"] = share(dec["fee_cut_offpeak"][BAL].get(DONT_SHIP, 0))

    # ---- zone designs
    rows = []
    for d in ("zone", "zone_paired"):
        rows.append(
            [
                NAMES[d],
                f"{g('fee_cut', d, 'orders_lift', 'sd_estimate') * 100:.1f} pp",
                f"{g('fee_cut', d, 'eta_min', 'sd_estimate'):.2f} min",
                f"{g('fee_cut', d, 'eta_min', 'mde_80'):.1f} min",
                f"{share(g('fee_cut', d, 'eta_min', 'ci_coverage'))}",
                f"{signed(g('fee_cut', d, 'orders_lift', 'bias') * 100, 1)} pp",
            ]
        )
    T["zones"] = _md(
        [
            "Design (fee cut)",
            "SD of orders lift",
            "SD of delivery-time effect",
            "MDE, delivery time (80% power)",
            "Coverage (time)",
            "Orders bias",
        ],
        rows,
    )

    # ---- windows
    sbw = pd.read_csv(results / "switchback_windows.csv")

    def win(scope: str, w: int, b: int, m: str, f: str) -> float:
        sel = (sbw.scope == scope) & (sbw.window_min == w) & (sbw.burn_in_min == b) & (sbw.metric == m)
        return float(sbw[sel][f].iloc[0])

    n["win_city_bias_short"] = signed(win("city-wide", 30, 0, "eta_min", "bias"), 2)
    n["win_city_bias_long"] = signed(win("city-wide", 420, 60, "eta_min", "bias"), 2)
    n["win_city_sd_short"] = f"{win('city-wide', 30, 0, 'eta_min', 'sd_estimate'):.2f}"
    n["win_city_sd_long"] = f"{win('city-wide', 420, 60, 'eta_min', 'sd_estimate'):.2f}"
    zt = sbw[(sbw.scope == "zone x time") & (sbw.metric == "eta_min")]
    n["win_zone_best"] = signed(float(zt.bias.max()), 2)
    sdo = {w: win("city-wide", w, 60, "orders_lift", "sd_estimate") * 100 for w in (120, 210, 420)}
    n["win_orders_sd"] = f"{sdo[120]:.1f}, {sdo[210]:.1f} and {sdo[420]:.1f} pp"
    ns = diag["sd_estimate"]["no_day_shocks"]["orders_lift"]
    n["win_orders_sd_noshock"] = (
        f"{ns['120']['sd'] * 100:.1f}, {ns['210']['sd'] * 100:.1f} and {ns['420']['sd'] * 100:.1f} pp"
    )
    sh = diag["by_window_of_day"]
    n["win_shares_210"] = " / ".join(f"{x * 100:.0f}" for x in sh["210_60"]["control_order_share"]) + "%"
    n["win_shares_420"] = " / ".join(f"{x * 100:.0f}" for x in sh["420_60"]["control_order_share"]) + "%"

    # ---- sensitivity
    sens = pd.read_csv(results / "sensitivity.csv")
    rows = []
    labels = {
        "peak_headroom": "Courier headroom at peak",
        "beta_eta_per_10min": "ETA sensitivity of demand (logit / 10 min)",
    }
    base = {"peak_headroom": 1.3, "beta_eta_per_10min": 0.12}
    for param in ("peak_headroom", "beta_eta_per_10min"):
        sub = sens[sens.parameter == param].sort_values("value")
        for i, (_, r) in enumerate(sub.iterrows()):
            v = f"{r.value:g}"
            rows.append(
                [
                    labels[param] if i == 0 else "",
                    f"**{v} (base)**" if r.value == base[param] else v,
                    lift(r.orders_lift_truth),
                    lift(r.orders_lift_mean_estimate),
                    signed(r.eta_min_truth, 2),
                    signed(r.eta_min_mean_estimate, 2),
                ]
            )
    T["sensitivity"] = _md(
        [
            "Parameter",
            "Value",
            "True orders lift",
            "A/B estimate",
            "True delivery-time effect, min",
            "A/B estimate",
        ],
        rows,
    )

    # ---- CUPED
    rows = []
    for key, lab, unit in (
        ("fee_cut/customer", "Customer A/B", "customers"),
        ("fee_cut/zone", "Zone randomization", "zones (or weeks)"),
    ):
        c = cuped[key]
        lo, hi = c["variance_reduction_ci95"]
        rows.append(
            [
                lab,
                f"{c['variance_reduction'] * 100:.0f}% ({lo * 100:.0f}–{hi * 100:.0f}%)",
                f"{c['variance_reduction'] * 100:.0f}% fewer {unit}",
                f"{c['mde_80_raw_sd'] * 100:.1f}% → {c['mde_80_cuped_sd'] * 100:.1f}%",
            ]
        )
    T["cuped"] = _md(
        [
            "Design (fee cut)",
            "Variance reduction (95% CI)",
            "Equivalent sample-size saving",
            "MDE at 80% power, without → with",
        ],
        rows,
    )
    n["cuped_coverage"] = (
        f"{share(cuped['fee_cut/customer']['ci_coverage_raw'])} to "
        f"{share(cuped['fee_cut/customer']['ci_coverage_cuped'])}"
    )

    # ---- peeking
    a, f = peek["scenarios"]["aa"], peek["scenarios"]["fee_cut"]
    rows = []
    for key, lab in (
        ("fixed_horizon", "Fixed horizon, one look at day 14"),
        ("naive_daily_peeking", "Stop at the first daily p < 0.05"),
        ("obrien_fleming", "O'Brien-Fleming, 14 planned looks"),
        ("msprt", "mSPRT (always valid)"),
    ):
        r = a[key]
        rows.append(
            [
                lab,
                f"{r['rejection_rate'] * 100:.1f}% ± {r['rejection_rate_mc_se'] * 100:.1f}",
                f"{share(f[key]['rejection_rate'])}, day {f[key]['mean_stop_day']:.1f}",
            ]
        )
    T["peeking"] = _md(
        ["Rule", "A/A false-positive rate (± MC SE)", "Fee cut (customer A/B): power, mean day of stopping"],
        rows,
    )
    # ---- every other number the README quotes
    gpb = comp["guardrail_pass"]["batching"][BAL]
    dri = comp["decisions_randomization_inference"]["batching"]
    lvl = tf["control_level"]
    n["batching_weeks"] = f"about {weeks(g('batching', BAL, 'eta_min', 'weeks_for_80pct_power_sd'))} weeks"
    ratios = [ratio(tr, m) for tr, m in (("fee_cut", "orders_lift"), ("fee_cut", "eta_min"),
                                          ("fee_cut", "late_pp"), ("batching", "eta_min"))]  # fmt: skip
    n["variance_ratio_range"] = f"variance ratio {min(ratios):.2f}–{max(ratios):.2f}"
    covs = [g(tr, d, "eta_min", "ci_coverage") for tr in ("fee_cut", "batching") for d in (CITY, BAL)]
    n["eta_coverage_range"] = f"{min(covs) * 100:.0f}–{max(covs) * 100:.0f}% instead of 95%"
    n["zone_mde"] = f"{g('fee_cut', 'zone_paired', 'eta_min', 'mde_80'):.1f} minutes"
    n["fee_late_truth"] = f"{tf['estimand']['late_pp']:.1f} points of late deliveries"
    n["fee_late_levels"] = f"{lvl['late_pct']:.1f}% → {lvl['late_pct'] + tf['estimand']['late_pp']:.1f}%"
    n["fee_orders_truth"] = f"grow orders ({lift(tf['estimand']['orders_lift'])})"
    n["fee_eta_truth_rec"] = f"adds {tf['estimand']['eta_min']:.1f} minutes to every delivery"
    n["ri_aa_orders"] = (
        f"{share(comp['aa'][CITY]['orders_lift']['rejection_rate'])} → "
        f"{share(comp['aa'][CITY]['orders_lift_ri']['rejection_rate'])}"
    )
    ms = marg["fee_cut"]["customer"]
    n["margin_ship_range"] = f"from {share(ms['0.5'].get(SHIP, 0))} to {share(ms['3'].get(SHIP, 0))}"
    n["batching_ship"] = f"SHIP in only {share(dec['batching'][BAL].get(SHIP, 0))} of runs"
    n["batching_dont"] = f"DON'T SHIP in {share(dec['batching'][BAL].get(DONT_SHIP, 0))}"
    n["batching_orders_guard"] = f"{share(gpb['guardrail_orders_lift_passes'])} of runs"
    n["batching_late_guard"] = f"{share(gpb['guardrail_late_pp_passes'])}"
    n["batching_ship_ri"] = (
        f"{share(dri[BAL].get(SHIP, 0))} with randomization inference vs. "
        f"{share(dec['batching'][BAL].get(SHIP, 0))} with CR1"
    )
    n["bal_eta_vs_truth"] = (
        f"{signed(g('batching', BAL, 'eta_min'), 2)} vs. {signed(mm('batching', BAL, 'eta_min'), 2)} minutes"
    )
    n["fee_late_above_zero"] = share(g("fee_cut", BAL, "late_pp", "share_ci_above_zero"))
    n["ab_ship_fee"] = share(dec["fee_cut"]["customer"].get(SHIP, 0))
    run = _load(results, "run_info.json")
    n["runtime"] = f"{run['runtime_seconds']:.0f} s with {run['workers']} worker processes"
    return {"numbers": n, "tables": T}


def write_headline(results: Path) -> None:
    """Write ``results/headline.json`` from the other results files."""
    out = build(results)
    (results / "headline.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
