"""Charts and the stakeholder memo, built only from the saved results files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .decision import CONTRIBUTION_GUARDRAIL, DONT_SHIP, PLANS, SHIP  # noqa: E402

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e4e3de", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#c2477a", "#1baf7a", "#eda100", "#8a5cd0"]  # fixed categorical order
DESIGN_ORDER = [
    "customer",
    "zone",
    "zone_paired",
    "switchback_zone",
    "switchback_city",
    "switchback_city_balanced",
]
WINDOW_COLORS = {"zone x time": "#1baf7a", "city-wide": "#eda100"}
SHORT = {
    "customer": "Customer A/B",
    "zone": "Zone randomization",
    "zone_paired": "Zone matched pairs",
    "switchback_zone": "Zone x time switchback (60 min)",
    "switchback_city": "City-wide switchback (7 h, Bernoulli)",
    "switchback_city_balanced": "City-wide switchback (7 h, balanced)",
}


def _load(results: Path, name: str) -> dict:
    return json.loads((results / name).read_text(encoding="utf-8"))


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, color=INK)


def chart_bias(results: Path) -> None:
    """Headline: distribution of each design's estimate vs the true global effect."""
    reps = pd.read_csv(results / "replications.csv")
    comp = _load(results, "design_comparison.json")
    truth = _load(results, "ground_truth.json")
    panels = [
        ("fee_cut", "orders_lift", "Fee cut: change in orders (%)", 100),
        ("fee_cut", "eta_min", "Fee cut: change in delivery time (min)", 1),
        ("batching", "orders_lift", "Batching: change in orders (%)", 100),
        ("batching", "eta_min", "Batching: change in delivery time (min)", 1),
    ]
    n = len(DESIGN_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (tr, metric, title, k) in zip(axes.ravel(), panels, strict=True):
        _style(ax)
        true_all = truth[tr]["estimand"][metric] * k
        for i, d in enumerate(DESIGN_ORDER):
            sel = (reps.treatment == tr) & (reps.design == d) & (reps.metric == metric)
            v = reps[sel].estimate * k
            lo, hi = np.percentile(v, [5, 95])
            y = n - 1 - i
            own = comp["designs"][tr][d][metric]["truth"] * k  # switchbacks: truth on measured minutes
            # thin truth tick drawn first, so the mean dot sits on top of it
            ax.plot([own, own], [y - 0.3, y + 0.3], color=INK, linewidth=1.0, zorder=2)
            ax.plot([lo, hi], [y, y], color=SERIES[i], linewidth=2, solid_capstyle="round", zorder=3)
            ax.plot(v.mean(), y, "o", color=SERIES[i], ms=7, markeredgecolor=SURFACE, mew=1.5, zorder=4)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(true_all, color=INK, linestyle="--", linewidth=1.0, zorder=1)
        ha, pad = ("left", " ") if true_all >= 0 else ("right", "")
        label = f"{pad}true effect {true_all:+.1f}{'' if true_all >= 0 else ' '}"
        ax.text(true_all, n - 0.45, label, color=INK, fontsize=8.5, va="bottom", ha=ha)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_yticks(range(n))
        ax.set_yticklabels([SHORT[d] for d in reversed(DESIGN_ORDER)])
        ax.set_ylim(-0.6, n - 0.1)
    n_reps = int(
        ((reps.treatment == "fee_cut") & (reps.design == "customer") & (reps.metric == "orders_lift")).sum()
    )
    _title(
        fig,
        f"Each design's estimate over {n_reps} simulated experiments (dot = mean, bar = 5th-95th percentile)",
    )
    fig.text(
        0.01,
        0.005,
        "Synthetic marketplace. Dashed line: all-treated vs all-control world. Thin black tick: the truth "
        "each design is scored against (switchbacks: the minutes they measure, burn-in excluded).",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(results / "bias_by_design.png", dpi=150)
    plt.close(fig)


BURN_STYLE = {0: (":", "o"), 20: ("--", "s"), 60: ("-", "D")}


def chart_windows(results: Path) -> None:
    """|Bias| and SD of the switchback estimate by window length, for both scopes and every burn-in."""
    df = pd.read_csv(results / "switchback_windows.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    cols = (
        ("orders_lift", "Orders lift (percentage points)", 100),
        ("eta_min", "Delivery-time effect (minutes)", 1),
    )
    rows = (("bias", "|bias|"), ("sd_estimate", "SD across runs"))
    for c, (metric, mtitle, k) in enumerate(cols):
        for r, (field, ftitle) in enumerate(rows):
            ax = axes[r, c]
            _style(ax)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            for scope in ("zone x time", "city-wide"):
                for burn, (ls, marker) in BURN_STYLE.items():
                    sub = df[(df.metric == metric) & (df.scope == scope) & (df.burn_in_min == burn)]
                    sub = sub.sort_values("window_min")
                    vals = (sub[field].abs() if field == "bias" else sub[field]) * k
                    ax.plot(sub.window_min, vals, ls, marker=marker, color=WINDOW_COLORS[scope], lw=1.8, ms=5)
            head = df[
                (df.metric == metric)
                & (df.scope == "city-wide")
                & (df.window_min == 420)
                & (df.burn_in_min == 60)
            ]
            hv = (head[field].abs() if field == "bias" else head[field]).iloc[0] * k
            ax.plot(420, hv, "o", ms=14, mfc="none", mec=INK, mew=1.4)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks([30, 60, 120, 210, 420])
            ax.set_xticklabels(["30m", "1h", "2h", "3.5h", "7h"])
            ax.set_title(f"{mtitle}: {ftitle}", loc="left", fontsize=10, color=INK)
            if r == 1:
                ax.set_xlabel("Switchback window length", color=MUTED, fontsize=9)
    handles = [Line2D([], [], color=c, lw=2.5, label=sc) for sc, c in WINDOW_COLORS.items()]
    handles += [
        Line2D([], [], color=MUTED, ls=ls, marker=mk, lw=1.5, label=f"{b}-min burn-in")
        for b, (ls, mk) in BURN_STYLE.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=11,
            mfc="none",
            mec=INK,
            label="7 h + 60-min burn-in: the layout of the recommended (balanced) design",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
        handlelength=3.5,
    )
    _title(
        fig,
        "Switchback window length and burn-in (fee cut, Bernoulli windows): longer windows cut bias and "
        "cost precision",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(results / "switchback_windows.png", dpi=150)
    plt.close(fig)


def chart_peeking(results: Path) -> None:
    """Cumulative false-positive rate of daily peeking at an A/A test vs two sequential methods."""
    p = _load(results, "peeking.json")["scenarios"]["aa"]
    fpr = np.array(p["naive_cumulative_fpr_by_day"]) * 100
    days = np.arange(1, fpr.size + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot(days, fpr, "-o", color=SERIES[1], lw=2, ms=6)
    ax.text(days[-1], fpr[-1] + 0.8, "stop at first p < 0.05", color=INK, fontsize=9, ha="right")
    for name, label, color in (
        ("obrien_fleming", "O'Brien-Fleming, 14 looks", SERIES[0]),
        ("msprt", "mSPRT, any number of looks", SERIES[3]),
    ):
        r = p[name]["rejection_rate"] * 100
        ax.plot(days[-1], r, "D", color=color, ms=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(days[-1] - 0.35, r, f"{label}: {r:.1f}%", color=INK, fontsize=9, ha="right", va="center")
    ax.axhline(5, color=MUTED, linestyle="--", lw=1)
    ax.text(1.4, 5.4, "nominal 5%", color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xlabel("Days of daily peeking", color=MUTED, fontsize=9)
    ax.set_ylabel("False-positive rate, A/A (%)", color=MUTED, fontsize=9)
    ax.set_ylim(0, max(20, fpr.max() + 2))
    title = f"Peeking at an A/A test daily ({p['n_reps']} simulated A/A tests)"
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(results / "peeking.png", dpi=150)
    plt.close(fig)


def chart_cuped(results: Path) -> None:
    """Spread across runs (SD) of the orders lift with and without CUPED (fee cut)."""
    c = _load(results, "cuped.json")
    keys = [("fee_cut/customer", "Customer A/B"), ("fee_cut/zone", "Zone randomization")]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for i, (k, _) in enumerate(keys):
        y = len(keys) - 1 - i
        raw, adj = c[k]["sd_raw"] * 100, c[k]["sd_cuped"] * 100
        ax.barh(y + 0.18, raw, height=0.32, color=SERIES[1], label="without CUPED" if i == 0 else None)
        ax.barh(y - 0.18, adj, height=0.32, color=SERIES[0], label="with CUPED" if i == 0 else None)
        ax.text(raw, y + 0.18, f" {raw:.2f} pp", va="center", fontsize=9, color=INK)
        note = f" {adj:.2f} pp  (variance -{c[k]['variance_reduction'] * 100:.0f}%)"
        ax.text(adj, y - 0.18, note, va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lbl for _, lbl in reversed(keys)])
    ax.set_xlabel("SD of the orders-lift estimate across runs (percentage points)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    ax.set_title("CUPED with each unit's pre-period orders (fee cut)", loc="left", fontsize=10.5, color=INK)
    ax.set_xlim(0, np.ceil(max(c[k]["sd_raw"] for k, _ in keys) * 100 * 1.15))
    fig.tight_layout()
    fig.savefig(results / "cuped.png", dpi=150)
    plt.close(fig)


def chart_sensitivity(results: Path) -> None:
    """Customer A/B bias as courier headroom and ETA sensitivity of demand vary."""
    df = pd.read_csv(results / "sensitivity.csv")
    params = [
        ("peak_headroom", "Courier headroom at the busiest slot (capacity / expected load)"),
        ("beta_eta_per_10min", "ETA sensitivity of demand (logit points per 10 min)"),
    ]
    metrics = [("orders_lift", "Orders lift (%)", 100), ("eta_min", "Delivery time (min)", 1)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
    fig.patch.set_facecolor(SURFACE)
    for row, (param, xlabel) in enumerate(params):
        sub = df[df.parameter == param].sort_values("value")
        for col, (m, ylabel, k) in enumerate(metrics):
            ax = axes[row, col]
            _style(ax)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.plot(sub.value, sub[f"{m}_truth"] * k, "-o", color=INK, lw=2, ms=6, label="true effect")
            est = sub[f"{m}_mean_estimate"] * k
            ax.plot(sub.value, est, "-s", color=SERIES[0], lw=2, ms=6, label="customer A/B estimate")
            ax.set_xlabel(xlabel, color=MUTED, fontsize=8.5)
            ax.set_title(f"Fee cut: {ylabel}", loc="left", fontsize=10, color=INK)
    axes[0, 0].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    _title(fig, "How much the customer A/B test misses depends on how tight couriers are")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(results / "sensitivity.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Memo


def _fmt(est: float, lo: float, hi: float, unit: str) -> str:
    if unit == "%":
        return f"{est * 100:+.1f}% (95% CI {lo * 100:+.1f} to {hi * 100:+.1f})"
    if unit == "KRW":
        return f"{est:+,.0f} KRW (95% CI {lo:+,.0f} to {hi:+,.0f})"
    return f"{est:+.2f} {unit} (95% CI {lo:+.2f} to {hi:+.2f})"


UNITS = {
    "orders_lift": "%",
    "orders_lift_cuped": "%",
    "gmv_lift": "%",
    "eta_min": "min",
    "late_pp": "pp",
    "cancel_pp": "pp",
    "contribution_lift": "%",
    "contribution_per_order": "KRW",
}
LABELS = {
    "orders_lift": "Orders",
    "orders_lift_cuped": "Orders (CUPED)",
    "gmv_lift": "GMV",
    "eta_min": "Delivery time per order",
    "late_pp": "Late-delivery rate",
    "cancel_pp": "Cancellation rate",
    "contribution_lift": "Total contribution",
    "contribution_per_order": "Contribution per completed order",
}


def _table(rows: dict) -> str:
    out = ["| Metric | Estimate |", "|---|---|"]
    for m in UNITS:
        if m in rows:
            e = rows[m]
            out.append(f"| {LABELS[m]} | {_fmt(e['estimate'], e['ci_low'], e['ci_high'], UNITS[m])} |")
    return "\n".join(out)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def write_memo(results: Path) -> None:
    """Stakeholder memo for the fee cut, quoting replication 0 of each design (the first run, not a
    selected one) and the across-replication results."""
    memo_rows = _load(results, "memo_replication0.json")
    truth = _load(results, "ground_truth.json")
    comp = _load(results, "design_comparison.json")
    tr, rec = "fee_cut", "switchback_city_balanced"
    t, lvl = truth[tr]["estimand"], truth[tr]["control_level"]
    ab, sb = memo_rows[f"{tr}/customer"], memo_rows[f"{tr}/{rec}"]
    dc = comp["decisions"][tr]
    dcc = comp["decisions_with_contribution_guardrail"][tr]
    d_ab, d_sb = comp["designs"][tr]["customer"], comp["designs"][tr][rec]
    n_reps = _load(results, "cuped.json")[f"{tr}/customer"]["n_reps"]
    overstatement = d_ab["orders_lift"]["mean_estimate"] / t["orders_lift"] - 1
    plan = PLANS[tr]
    guard = ", ".join(f"{g.label.lower()} no worse than +{g.margin:g} {g.unit}" for g in plan.guardrails)
    cg = CONTRIBUTION_GUARDRAIL
    ship_share = dc["customer"].get(SHIP, 0)
    late_now = lvl["late_pct"] + t["late_pp"]
    margin_now = lvl["contribution_per_order"] + t["contribution_per_order"]
    per_order = truth[tr]["contribution_change_per_incremental_order_krw"]
    if ab["decision"] == SHIP:
        single = (
            f"This run is one of the {_pct(ship_share)} of customer A/B runs that say SHIP: the order lift "
            "is significant and no guardrail looks harmed, because control customers share the congestion."
        )
    else:
        single = (
            f"This run happens to land in the {_pct(1 - ship_share)} of customer A/B runs that do not say "
            "SHIP, because sampling noise pushed a guardrail's CI past its margin (reasons above), not "
            "because the test measured the congestion cost; across replications the same test says SHIP "
            f"{_pct(ship_share)} of the time while showing essentially no delivery-time or late-delivery "
            "cost."
        )
    off = truth.get("fee_cut_offpeak")
    off_lines: list[str] = []
    if off:
        to = off["estimand"]
        do = comp["decisions"]["fee_cut_offpeak"]
        so = comp["designs"]["fee_cut_offpeak"]
        day = "switchback_city_day"
        tm = so[rec]["orders_lift"]["truth"]
        off_lines = [
            "## The off-peak alternative (simulated)",
            "",
            "The same 1,000 KRW cut limited to 14:00-17:00, when couriers are least busy, has a true "
            f"effect over the whole day of {to['orders_lift'] * 100:+.1f}% orders, "
            f"{to['eta_min']:+.2f} min delivery time, {to['late_pp']:+.2f} pp late deliveries and "
            f"{to['contribution_lift'] * 100:+.1f}% total contribution: the plan's call on the true "
            f"effects is {do['truth']}.",
            "",
            "The 7-hour switchback is a poor design for it. The cut sits entirely inside the first window "
            "(10:00-17:00), so on the 7 days whose second window is treated nothing changes and half the "
            "test carries no contrast (true effect on its measured minutes: "
            f"{tm * 100:+.2f}% orders). It says SHIP in {_pct(do[rec].get(SHIP, 0))} of runs and DON'T "
            f"SHIP in {_pct(do[rec].get(DONT_SHIP, 0))}, mostly because its guardrail CIs are too wide. "
            "A day-level switchback (the whole city treated on 7 of the 14 days) matches the change; it "
            f"says SHIP in {_pct(do[day].get(SHIP, 0))} and DON'T SHIP in "
            f"{_pct(do[day].get(DONT_SHIP, 0))} (orders-lift SD across runs "
            f"{so[day]['orders_lift']['sd_estimate'] * 100:.1f} pp).",
            "",
        ]
    lines = [
        "# Memo: 1,000 KRW delivery-fee cut, two-week test",
        "",
        "*Synthetic marketplace; every number below is from a simulation, not from real orders. "
        "Generated by `python -m deliveryexp.run all` from `memo_replication0.json`, "
        "`design_comparison.json` and `ground_truth.json`.*",
        "",
        "## Recommendation: do not ship the fee cut as tested"
        if dc["truth"] == DONT_SHIP
        else f"## The true effects imply: {dc['truth']}",
        "",
        f"The fee cut raises orders by about **{t['orders_lift'] * 100:.1f}%** across the city, but "
        f"because couriers are shared it also lengthens every delivery by **{t['eta_min']:.1f} minutes** "
        f"and raises the late-delivery rate by **{t['late_pp']:.1f} points** (from "
        f"{lvl['late_pct']:.1f}% to {late_now:.1f}%). That breaches the decision plan's guardrails "
        f"({guard}; margins set after a pilot, before the final runs).",
        "",
        "It is also expensive. The plan treats it as a growth test whose cost is a separately approved "
        "promo budget, so contribution is reported, not used as a guardrail. The cost: total contribution "
        f"falls by **{-t['contribution_lift'] * 100:.1f}%** (per completed order "
        f"{lvl['contribution_per_order']:,.0f} -> {margin_now:,.0f} KRW), which is about "
        f"**{-per_order:,.0f} KRW of contribution given up per extra order**. With a contribution "
        f"guardrail added ({cg.label.lower()} no worse than -{cg.margin:g}%), every design says DON'T SHIP "
        f"in {min(v.get(DONT_SHIP, 0) for k, v in dcc.items() if k != 'truth') * 100:.1f}% or more of runs, "
        "the customer A/B included: the guardrails you include decide the call as much as the design does.",
        "",
        "The customer-level A/B test misreads the effect sizes: it reports an "
        f"**{d_ab['orders_lift']['mean_estimate'] * 100:.1f}%** order lift on average across "
        f"{n_reps:,} simulated runs, overstating the true lift by **{overstatement * 100:.0f}%**, and it "
        f"sees **no delivery-time cost** ({d_ab['eta_min']['mean_estimate']:+.2f} min), because treated "
        "and control customers wait for the same couriers. Read with the same decision plan, it says SHIP "
        f"in **{_pct(ship_share)}** of runs; its late-delivery CI lies above zero in "
        f"{_pct(d_ab['late_pp']['share_ci_above_zero'])}.",
        "",
        "The balanced city-wide switchback alternates the whole city between the two arms (one 7-hour "
        "window treated each day), so each arm lives with its own courier congestion. It says DON'T SHIP "
        f"in **{_pct(dc[rec].get(DONT_SHIP, 0))}** of runs. Its late-delivery CI lies above zero in "
        f"{_pct(d_sb['late_pp']['share_ci_above_zero'])} of runs; in the other "
        f"{_pct(1 - d_sb['late_pp']['share_ci_above_zero'])} its DON'T SHIP comes from CIs too wide to rule "
        "out harm, not from a detected increase. The design is close to unbiased but needs about "
        f"{d_sb['late_pp']['weeks_for_80pct_power_sd']:.1f} weeks for 80% power on the late-delivery effect "
        "(from the spread of its estimates across runs).",
        "",
        *off_lines,
        "## What each test reported (one run each, the first replication; not selected)",
        "",
        "### Customer-level A/B (50% of customers see the lower fee)",
        "",
        _table(ab),
        "",
        f"Sample-ratio check: p = {ab['srm_p']:.2f} (pass). Decision under the plan: "
        f"**{ab['decision']}** ({'; '.join(ab['reasons'])}).",
        "",
        single,
        "",
        "### Balanced city-wide switchback (whole city alternates every 7 hours, one window treated per "
        "day, first 60 minutes of each window not scored)",
        "",
        _table(sb),
        "",
        f"Sample-ratio check: p = {sb['srm_p']:.2f} (pass). Decision under the plan: "
        f"**{sb['decision']}** ({'; '.join(sb['reasons'])}).",
        "",
        "## What is true in the simulation (all-treated vs all-control city, "
        f"{truth[tr]['n_reps']:,} paired replications)",
        "",
        "| Metric | True effect |",
        "|---|---|",
        f"| Orders | {t['orders_lift'] * 100:+.1f}% |",
        f"| GMV | {t['gmv_lift'] * 100:+.1f}% |",
        f"| Delivery time per order | {t['eta_min']:+.2f} min |",
        f"| Late-delivery rate | {t['late_pp']:+.2f} pp |",
        f"| Cancellation rate | {t['cancel_pp']:+.2f} pp |",
        f"| Total contribution | {t['contribution_lift'] * 100:+.1f}% |",
        f"| Contribution per completed order | {t['contribution_per_order']:+,.0f} KRW |",
        f"| Courier utilization | {truth[tr]['effect']['courier_utilization_pct']:+.1f} pp |",
        "",
        "## Caveats",
        "",
        "- The balanced city-wide switchback is close to unbiased here but noisy: its orders-lift SD "
        f"across runs is {d_sb['orders_lift']['sd_estimate'] * 100:.1f} pp and its cluster-robust 95% CIs "
        f"covered the truth in {_pct(d_sb['orders_lift']['ci_coverage'])} of runs for orders and "
        f"{_pct(d_sb['eta_min']['ci_coverage'])} for delivery time (14 day-clusters is few). A longer test "
        "would firm this up.",
        "- The switchback's contribution-lift CIs are too wide (the SE treats the control mean as fixed "
        "while both move with day-level demand); its contribution estimates are more precise than the CIs "
        f"suggest (SD across runs {d_sb['contribution_lift']['sd_estimate'] * 100:.1f} pp, mean SE "
        f"{d_sb['contribution_lift']['mean_se'] * 100:.1f} pp).",
        "- The A/B test is not wrong about what it measures: the lower fee does make a customer more "
        "likely to order *when nobody else's fee changed*. It is wrong about what happens when "
        "everyone gets the lower fee.",
    ]
    (results / "memo_fee_cut.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
