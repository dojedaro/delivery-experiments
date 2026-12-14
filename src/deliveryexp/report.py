"""Charts and the stakeholder memo, built only from the saved results files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .decision import DONT_SHIP, PLANS  # noqa: E402

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e4e3de", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical order, fixed
DESIGN_ORDER = ["customer", "zone", "switchback_zone", "switchback_city"]
SHORT = {
    "customer": "Customer A/B",
    "zone": "Zone randomization",
    "switchback_zone": "Zone x time switchback (60 min)",
    "switchback_city": "City-wide switchback (7 h)",
}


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
    comp = json.loads((results / "design_comparison.json").read_text())
    truth = json.loads((results / "ground_truth.json").read_text())
    panels = [
        ("fee_cut", "orders_lift", "Fee cut: change in orders (%)", 100),
        ("fee_cut", "eta_min", "Fee cut: change in delivery time (min)", 1),
        ("batching", "orders_lift", "Batching: change in orders (%)", 100),
        ("batching", "eta_min", "Batching: change in delivery time (min)", 1),
    ]
    n = len(DESIGN_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (tr, metric, title, k) in zip(axes.ravel(), panels, strict=True):
        _style(ax)
        true_all = truth[tr]["estimand"][metric] * k
        for i, d in enumerate(DESIGN_ORDER):
            sel = (reps.treatment == tr) & (reps.design == d) & (reps.metric == metric)
            v = reps[sel].estimate * k
            lo, hi = np.percentile(v, [5, 95])
            y = n - 1 - i
            ax.plot([lo, hi], [y, y], color=SERIES[i], linewidth=2, solid_capstyle="round")
            ax.plot(v.mean(), y, "o", color=SERIES[i], ms=8, markeredgecolor=SURFACE, markeredgewidth=2)
            own = comp["designs"][tr][d][metric]["truth"] * k  # switchbacks: truth on measured minutes
            ax.plot([own, own], [y - 0.28, y + 0.28], color=INK, linewidth=1.6)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.axvline(true_all, color=INK, linestyle="--", linewidth=1.0)
        ha, pad = ("left", " ") if true_all >= 0 else ("right", "")
        label = f"{pad}true effect {true_all:+.1f}{'' if true_all >= 0 else ' '}"
        ax.text(true_all, n - 0.45, label, color=INK, fontsize=8.5, va="bottom", ha=ha)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_yticks(range(n))
        ax.set_yticklabels([SHORT[d] for d in reversed(DESIGN_ORDER)])
        ax.set_ylim(-0.6, n - 0.1)
    _title(
        fig, "Each design's estimate over 500 simulated experiments (dot = mean, bar = 5th-95th percentile)"
    )
    fig.text(
        0.01,
        0.005,
        "Synthetic marketplace. Dashed line: all-treated vs all-control world. Black tick: the truth each "
        "design is scored against (switchbacks: the minutes they measure, burn-in excluded).",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(results / "bias_by_design.png", dpi=150)
    plt.close(fig)


def chart_windows(results: Path) -> None:
    """Bias and spread of the switchback estimate by window length, for both scopes."""
    df = pd.read_csv(results / "switchback_windows.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor(SURFACE)
    for ax, metric, title, k in (
        (axes[0], "orders_lift", "Orders lift (percentage points)", 100),
        (axes[1], "eta_min", "Delivery-time effect (minutes)", 1),
    ):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for j, scope in enumerate(("zone x time", "city-wide")):
            sub = df[(df.metric == metric) & (df.scope == scope) & (df.burn_in_min == 20)]
            sub = sub.sort_values("window_min")
            color = SERIES[2 + j]
            ax.plot(
                sub.window_min, sub.bias.abs() * k, "-o", color=color, lw=2, ms=6, label=f"{scope}: |bias|"
            )
            ax.plot(sub.window_min, sub.sd_estimate * k, "--s", color=color, lw=2, ms=6, label=f"{scope}: SD")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([30, 60, 120, 210, 420])
        ax.set_xticklabels(["30m", "1h", "2h", "3.5h", "7h"])
        ax.set_xlabel("Switchback window length", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    _title(
        fig,
        "Switchback windows (all with a 20-min burn-in; 0 and 60 min are in switchback_windows.csv): "
        "short windows are precise but biased",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(results / "switchback_windows.png", dpi=150)
    plt.close(fig)


def chart_peeking(results: Path) -> None:
    p = json.loads((results / "peeking.json").read_text())["scenarios"]["aa"]
    fpr = np.array(p["naive_cumulative_fpr_by_day"]) * 100
    days = np.arange(1, fpr.size + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot(days, fpr, "-o", color=SERIES[1], lw=2, ms=6)
    ax.text(days[-1], fpr[-1] + 1, "stop at first p < 0.05", color=INK, fontsize=9, ha="right")
    for name, label, color, dy in (
        ("obrien_fleming", "O'Brien-Fleming, 14 looks", SERIES[0], 1.0),
        ("msprt", "mSPRT, any number of looks", SERIES[2], -2.2),
    ):
        r = p[name]["rejection_rate"] * 100
        ax.plot(days[-1], r, "D", color=color, ms=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(days[-1] - 0.3, r + dy, f"{label}: {r:.1f}%", color=INK, fontsize=9, ha="right")
    ax.axhline(5, color=MUTED, linestyle="--", lw=1)
    ax.text(1.4, 5.6, "nominal 5%", color=MUTED, fontsize=8.5)
    ax.set_xlabel("Days of daily peeking", color=MUTED, fontsize=9)
    ax.set_ylabel("False-positive rate, A/A (%)", color=MUTED, fontsize=9)
    ax.set_ylim(-3, max(30, fpr.max() + 5))
    title = f"Peeking at an A/A test daily ({p['n_reps']} simulated A/A tests)"
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(results / "peeking.png", dpi=150)
    plt.close(fig)


def chart_cuped(results: Path) -> None:
    c = json.loads((results / "cuped.json").read_text())
    keys = [("fee_cut/customer", "Customer A/B"), ("fee_cut/zone", "Zone randomization")]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for i, (k, _) in enumerate(keys):
        y = len(keys) - 1 - i
        raw, adj = c[k]["mean_se_raw"] * 100, c[k]["mean_se_cuped"] * 100
        ax.barh(y + 0.18, raw, height=0.32, color=SERIES[1], label="without CUPED" if i == 0 else None)
        ax.barh(y - 0.18, adj, height=0.32, color=SERIES[0], label="with CUPED" if i == 0 else None)
        ax.text(raw, y + 0.18, f" {raw:.2f} pp", va="center", fontsize=9, color=INK)
        note = f" {adj:.2f} pp  (variance -{c[k]['variance_reduction'] * 100:.0f}%)"
        ax.text(adj, y - 0.18, note, va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lbl for _, lbl in reversed(keys)])
    ax.set_xlabel("Standard error of the orders lift (percentage points)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    ax.set_title("CUPED with each unit's pre-period orders (fee cut)", loc="left", fontsize=10.5, color=INK)
    ax.set_xlim(0, max(c[k]["mean_se_raw"] for k, _ in keys) * 100 * 1.6)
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
    "contribution_per_order": "KRW",
}
LABELS = {
    "orders_lift": "Orders",
    "orders_lift_cuped": "Orders (CUPED)",
    "gmv_lift": "GMV",
    "eta_min": "Delivery time per order",
    "late_pp": "Late-delivery rate",
    "cancel_pp": "Cancellation rate",
    "contribution_per_order": "Contribution per completed order",
}


def _table(rows: dict) -> str:
    out = ["| Metric | Estimate |", "|---|---|"]
    for m in UNITS:
        if m in rows:
            e = rows[m]
            out.append(f"| {LABELS[m]} | {_fmt(e['estimate'], e['ci_low'], e['ci_high'], UNITS[m])} |")
    return "\n".join(out)


def write_memo(results: Path, memo_rows: dict) -> None:
    """Stakeholder memo for replication 0 of each design (not selected: the first one run)."""
    truth = json.loads((results / "ground_truth.json").read_text())
    comp = json.loads((results / "design_comparison.json").read_text())
    tr = "fee_cut"
    t = truth[tr]["estimand"]
    lvl = truth[tr]["control_level"]
    ab = memo_rows[(tr, "customer")]
    sb = memo_rows[(tr, "switchback_city")]
    dc = comp["decisions"][tr]
    d_ab, d_sb = comp["designs"][tr]["customer"], comp["designs"][tr]["switchback_city"]
    overstatement = d_ab["orders_lift"]["mean_estimate"] / t["orders_lift"] - 1
    plan = PLANS[tr]
    guard = ", ".join(f"{g.label} no worse than +{g.margin:g} {g.unit}" for g in plan.guardrails)
    ship_share = dc["customer"].get("SHIP", 0) * 100
    late_now = lvl["late_pct"] + t["late_pp"]
    margin_now = lvl["contribution_per_order"] + t["contribution_per_order"]
    if ab["decision"] == "SHIP":
        single = (
            f"This run is one of the {ship_share:.0f}% of customer A/B runs that say SHIP: the order lift is "
            "significant and no guardrail looks harmed, because control customers share the congestion."
        )
    else:
        single = (
            f"This run happens to land in the {100 - ship_share:.0f}% of customer A/B runs that do not say "
            "SHIP, because sampling noise pushed a guardrail's CI past its margin (reasons above), "
            "not because the test measured the congestion cost; across replications the same test says SHIP "
            f"{ship_share:.1f}% of the time while showing essentially no delivery-time or late-delivery cost."
        )
    ri = d_sb.get("orders_lift_ri", {})
    ri_note = (
        f" Randomization inference brings orders-lift coverage to {ri['ci_coverage'] * 100:.0f}% "
        f"(CR1: {d_sb['orders_lift']['ci_coverage'] * 100:.0f}%)."
        if ri
        else ""
    )
    lines = [
        "# Memo: 1,000 KRW delivery-fee cut, two-week test",
        "",
        "*Synthetic marketplace; every number below is from a simulation, not from real orders. "
        "Generated by `python -m deliveryexp.run all` from `replications.csv`, "
        "`design_comparison.json` and `ground_truth.json`.*",
        "",
        "## Recommendation: do not ship the fee cut as tested"
        if dc["truth"] == DONT_SHIP
        else f"## The true effects imply: {dc['truth']}",
        "",
        f"The fee cut raises orders by about **{t['orders_lift'] * 100:.1f}%** across the city, but "
        f"because couriers are shared it also lengthens every delivery by **{t['eta_min']:.1f} minutes** "
        f"and raises the late-delivery rate by **{t['late_pp']:.1f} points** (from "
        f"{lvl['late_pct']:.1f}% to {late_now:.1f}%). That breaches the pre-specified guardrails "
        f"({guard}; margins set after a pilot, before the final runs). It also costs 1,000 KRW of "
        "contribution on every order (contribution per completed "
        f"order {lvl['contribution_per_order']:,.0f} -> {margin_now:,.0f} KRW).",
        "",
        "The customer-level A/B test reads this very differently: it reports a "
        f"**{d_ab['orders_lift']['mean_estimate'] * 100:.1f}%** order lift on average across 500 "
        f"simulated runs, overstating the true lift by **{overstatement * 100:.0f}%**, and it sees "
        f"**no delivery-time cost** ({d_ab['eta_min']['mean_estimate']:+.2f} min), because treated "
        "and control customers wait for the same couriers. Read with the same pre-specified decision "
        f"rule, the customer A/B says SHIP in **{ship_share:.1f}%** of runs and detects the "
        f"late-delivery increase (95% CI above zero) in {d_ab['late_pp']['rejection_rate'] * 100:.1f}%. "
        "The city-wide switchback, which compares whole-city time windows so both arms get their own "
        f"courier congestion, says DON'T SHIP in **{dc['switchback_city'].get(DONT_SHIP, 0) * 100:.1f}%** "
        "of runs and detects the late-delivery increase in "
        f"{d_sb['late_pp']['rejection_rate'] * 100:.1f}%. In the other "
        f"{(1 - d_sb['late_pp']['rejection_rate']) * 100:.1f}% of runs its late-delivery CI includes "
        "zero, so a DON'T SHIP there comes from CIs too wide to rule out harm, not from a detected "
        "late-delivery increase: the design is close to unbiased but under-powered at two weeks (about "
        f"{d_sb['late_pp']['weeks_for_80pct_power_sd']:.1f} weeks for 80% power on the late-delivery "
        "effect, from the spread of its estimates across runs).",
        "",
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
        "### City-wide switchback (whole city alternates every 7 hours, first 60 minutes of each "
        "window dropped)",
        "",
        _table(sb),
        "",
        f"Sample-ratio check: p = {sb['srm_p']:.2f} (pass). Decision under the plan: "
        f"**{sb['decision']}** ({'; '.join(sb['reasons'])}).",
        "",
        "## What is true in the simulation (all-treated vs all-control city, "
        f"{truth[tr]['n_reps']} paired replications)",
        "",
        "| Metric | True effect |",
        "|---|---|",
        f"| Orders | {t['orders_lift'] * 100:+.1f}% |",
        f"| GMV | {t['gmv_lift'] * 100:+.1f}% |",
        f"| Delivery time per order | {t['eta_min']:+.2f} min |",
        f"| Late-delivery rate | {t['late_pp']:+.2f} pp |",
        f"| Cancellation rate | {t['cancel_pp']:+.2f} pp |",
        f"| Contribution per completed order | {t['contribution_per_order']:+,.0f} KRW |",
        f"| Courier utilization | {truth[tr]['effect']['courier_utilization_pct']:+.1f} pp |",
        "",
        "## Caveats",
        "",
        "- The city-wide switchback is close to unbiased here but noisy: its orders-lift SD across "
        f"runs is {d_sb['orders_lift']['sd_estimate'] * 100:.1f} pp and its cluster-robust 95% CIs "
        f"covered the truth in {d_sb['orders_lift']['ci_coverage'] * 100:.0f}% of runs (14 "
        f"day-clusters is few).{ri_note} A longer test would firm this up.",
        "- The A/B test is not wrong about what it measures: the lower fee does make a customer more "
        "likely to order *when nobody else's fee changed*. It is wrong about what happens when "
        "everyone gets the lower fee.",
        "- A fee cut targeted at off-peak hours, when couriers are idle, could pass the guardrails; it "
        "was not tested.",
    ]
    (results / "memo_fee_cut.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
