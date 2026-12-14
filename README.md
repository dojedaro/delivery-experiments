# Why the A/B test lies in a delivery marketplace, and which experiment design doesn't

**In a simulated delivery city, the standard customer-level A/B test overstates a 1,000 KRW fee cut's order lift by 37% (+11.9% vs. a true +8.7%) and misses its +3.0-minute delivery-time cost. For courier batching it gets the sign wrong. A city-wide switchback is right on average for both; with one of each day's two 7-hour windows treated (balanced assignment), two weeks are enough to block the fee cut (late-delivery harm detected in 84.2% of runs) but not to clear batching, whose order-loss guardrail is still too uncertain after two weeks. The marketplace is synthetic, so the true effect is known.**

Why: customers in test and control share the same couriers, so the control group is affected too.

[![CI](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![CPU only](https://img.shields.io/badge/runs%20on-CPU-lightgrey)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Each design's estimate over 500 simulated experiments vs. the true effect](results/bias_by_design.png)

Average over 500 simulated two-week experiments per design; every table and every result number
in this README is generated into [`results/headline.json`](results/headline.json), and a test checks
the README against it (setup numbers such as 500 runs or the margins are not in it):

|  | Truth | Customer A/B | City-wide switchback (balanced) |
|---|---|---|---|
| Fee cut: orders | +8.7% | +11.9% | +8.5% ¹ |
| Fee cut: delivery time, min | +2.98 | +0.04 | +3.13 ¹ |
| Batching: delivery time, min | −1.78 | +1.41 | −1.94 ¹ |
| Fee cut (should not ship): says SHIP |  | 75.8% | 0% |
| Batching (should ship): SHIP / DON'T SHIP / no decision |  | 0% / 100% / 0% | 21.4% / 55.6% / 23.0% |
| Fee cut: late-delivery CI entirely above zero |  | 4.2% | 84.2% |

¹ The switchback does not score the first hour of each 7-hour window (burn-in), so it is scored
against the true effect on the minutes it measures: +8.5%, +3.18 and −1.97 min. The calls use
one decision plan for every design, read with CR1 intervals and t(13) for the switchbacks (margins
set after a pilot, before the final runs; see [below](#what-the-decision-plan-would-have-said)):
the fee cut should not ship, batching should.

- **The A/B test misreads effect sizes, not just decisions.** It sees almost none of the fee cut's
  delivery-time cost and says SHIP in 75.8% of runs.
- **Balanced assignment is the switchback's biggest free win.** With independent 50/50 windows,
  only about half the days have both arms, and days without both carry no information once day
  effects are removed. Treating exactly one window per day cuts the variance of its
  estimates by more than half (variance ratio 0.37–0.44) with no change in bias
  ([table](#balanced-vs-bernoulli-switchback)).
- **Two weeks is still short for batching.** The balanced switchback says SHIP in only 21.4% of runs
  and DON'T SHIP in 55.6%, almost always because its orders guardrail cannot rule out a 1% loss
  (it passes in 47.8% of runs; the late-delivery guardrail passes in
  95.6%). Even 80% power on the delivery-time effect alone needs
  about 4.4 weeks; clearing the orders guardrail needs longer (not simulated). Delivery-time
  intervals also still under-cover (79–88% instead of 95%).

Everything is synthetic and the parameters are chosen, not fitted: see
[What this does not show](#what-this-does-not-show). Methods, glossary, file list and code layout:
[`docs/METHODS.md`](docs/METHODS.md).

## Recommendation for this launch

Written as the product readout the simulation supports (synthetic numbers, not a real launch):

- **Fee cut: do not ship it city-wide.** It does grow orders (+8.7%), but because couriers
  are already busy at peaks it adds 3.0 minutes to every delivery and 6.9 points of late deliveries
  (20.6% → 27.4%). It is also a costly growth lever: total contribution changes by −50.4%
  (1,851 → 851 KRW per completed order), about 10,411 KRW
  of contribution given up per extra order. The customer A/B test that would have greenlit it sees
  neither the congestion nor (unless contribution is a guardrail) the cost.
- **An off-peak fee cut (14:00–17:00) is the safer variant but no two-week design here can show
  it** ([simulated](#off-peak-fee-cut)): its true effect passes the plan, but the 7-hour
  switchback is a poor fit (the cut sits inside one window, so half the test carries no contrast)
  and a day-level switchback, the design that matches it, is far too noisy over 14 days.
- **Batching: promising, not yet proven; extend the test.** The balanced switchback's average
  reading matches the truth (−1.94 vs. −1.97 minutes) and batching raises total contribution
  (+24.2%), but two weeks say SHIP in only 21.4% of runs, mostly because the orders
  guardrail cannot yet rule out a 1% loss. Run it longer than about 4.4 weeks (that is the
  delivery-time power; the orders guardrail needs more).
- **Do not use customer-level A/B tests for anything that changes courier load.** Use them for
  changes whose effect on total courier load is negligible, where they are precise and correct.

## Which design to use

| Situation | Design | What it costs |
|---|---|---|
| The change affects shared supply (fees, promotions, dispatch, courier pay) | **City-wide switchback**, long windows with a burn-in, **balanced within each day** | Few independent units: weeks of runtime; intervals still somewhat narrow, use randomization inference for p-values |
| Units really are independent (no shared capacity, no network) | **Customer-level A/B**, with CUPED | Cheapest and most precise; biased the moment units interact |
| Supply is local and geographies barely interact | **Zone randomization**, matched pairs + regression adjustment | Few clusters: here the delivery-time MDE is still 6.4 minutes over two weeks |
| Interference is local in space and time | Zone × time switchback | Still biased here: floating couriers and backlog cross zone and window borders |

## Results

Two-week tests in a 16-zone city with 19,200 customers. 500 replications per design (fresh
customers, weather, demand shocks and assignment each time); ground truth from 1,000 paired
all-treated / all-control replications (Monte Carlo SE ≤ 0.04 points or minutes on every truth
value). Switchbacks are compared with the true effect on the minutes they measure, the other
designs with the full-day truth. Ranges are the 5th–95th percentile of the estimate across
replications; coverage is the share of 95% CIs containing the truth (Monte Carlo SE about ±1
point). Source: [`results/design_comparison.csv`](results/design_comparison.csv).

**Fee cut (1,000 KRW lower delivery fee)**

| Design | Orders lift: mean (5–95%) | Truth | Coverage | Delivery time, min: mean (5–95%) | Truth | Coverage | Late deliveries, pp (truth) |
|---|---|---|---|---|---|---|---|
| Customer A/B, 50/50 | +11.9% (+8.0 to +15.5) | +8.7% | 71.6% | +0.04 (−0.29 to +0.37) | +2.98 | 0% | +0.11 (+6.88) |
| Zone randomization, 8 of 16 zones | +9.7% (+2.6 to +17.8) | +8.7% | 95.0% | +1.96 (−4.75 to +9.06) | +2.98 | 94.6% | +4.42 (+6.88) |
| Zone matched pairs + regression adjustment | +9.8% (+6.0 to +13.7) | +8.7% | 91.2% | +2.00 (−1.55 to +5.19) | +2.98 | 91.6% | +4.58 (+6.88) |
| Zone × time switchback, 60-min windows | +10.5% (+8.3 to +12.8) | +8.7% | 70.6% | +1.50 (+0.98 to +2.16) | +2.99 | 3.8% | +3.70 (+6.89) |
| City-wide switchback, 7 h, Bernoulli windows | +8.6% (+5.7 to +12.0) | +8.5% | 90.8% | +3.16 (+0.57 to +6.45) | +3.18 | 84.4% | +7.28 (+7.26) |
| **City-wide switchback, 7 h, balanced (recommended)** | +8.5% (+6.5 to +10.5) | +8.5% | 94.2% | +3.13 (+1.34 to +5.23) | +3.18 | 88.4% | +7.15 (+7.26) |

**Batching (pair orders when couriers are busy)**

| Design | Orders lift (truth) | Delivery time, min (truth) | SD of delivery time | Coverage (time) | Late deliveries, pp (truth) |
|---|---|---|---|---|---|
| Customer A/B, 50/50 | −1.5% (+1.6%) | +1.41 (−1.78) | 0.17 | 0% | +2.98 (−5.11) |
| Zone randomization, 8 of 16 zones | +0.6% (+1.6%) | −0.79 (−1.78) | 3.16 | 94.2% | −2.68 (−5.11) |
| Zone matched pairs + regression adjustment | +0.7% (+1.6%) | −0.72 (−1.78) | 1.81 | 90.6% | −2.62 (−5.11) |
| Zone × time switchback, 60-min windows | +0.0% (+1.6%) | −0.40 (−1.78) | 0.32 | 2.4% | −1.84 (−5.13) |
| City-wide switchback, 7 h, Bernoulli windows | +1.7% (+1.8%) | −2.00 (−1.97) | 1.45 | 79.2% | −5.65 (−5.55) |
| **City-wide switchback, 7 h, balanced (recommended)** | +1.8% (+1.8%) | −1.94 (−1.97) | 0.97 | 80.2% | −5.47 (−5.55) |

- **The customer A/B test is precise and wrong.** Its SEs are right for what it measures, but it
  measures a world where only half the customers got the change.
- **Zone designs are nearly unbiased and nearly useless for delivery time** ([more](docs/RESULTS.md#zone-designs-matched-pairs)).
- **A zone × time switchback is not enough.** Neighbouring zones in opposite arms still share
  floating couriers, and backlog carries across windows: it captures half the fee cut's
  delivery-time cost.
- **The city-wide switchbacks are close to unbiased; the balanced one is much more precise.**

### Balanced vs. Bernoulli switchback

Both are city-wide, 7-hour windows, 60-minute burn-in, analysed identically (zone × window-of-day
and day fixed effects, CR1 by day). Bernoulli draws each window 50/50; balanced treats exactly one
of each day's two windows, with the first window treated on exactly 7 of the 14 days (so the arm
can never coincide with time of day). Weeks for 80% power use the spread of estimates across runs.

| Metric | Bernoulli: bias / SD | Balanced: bias / SD | Variance ratio (balanced / Bernoulli) | Weeks for 80% power, Bernoulli → balanced |
|---|---|---|---|---|
| Fee cut: orders lift, pp | +0.13 / 1.88 | +0.06 / 1.23 | 0.43 | <1 → <1 |
| Fee cut: delivery time, min | −0.02 / 1.85 | −0.05 / 1.15 | 0.38 | 6.2 → 2.4 |
| Fee cut: late deliveries, pp | +0.02 / 3.88 | −0.11 / 2.36 | 0.37 | 5.2 → 1.9 |
| Batching: delivery time, min | −0.03 / 1.45 | +0.04 / 0.97 | 0.44 | 9.9 → 4.4 |

### What the decision plan would have said

Every design was read with the same plan ([`decision.py`](src/deliveryexp/decision.py)): ship if
the primary metric wins and every guardrail rules out harm beyond its margin (fee cut: late
deliveries +2 pp, delivery time +2 min, cancellations +0.5 pp; batching: orders −1%, late
deliveries +2 pp). The fee cut is framed as a **growth test with a separately approved promo
budget**, so contribution is reported, not a guardrail. The last two columns add a guardrail,
stated before the v2 runs: total contribution no worse than −5%.

| Design | Fee cut: SHIP (wrong) | Fee cut: late CI above zero | Batching: SHIP / DON'T SHIP / no decision | + contribution guardrail: fee cut SHIP | + contribution guardrail: batching SHIP / DON'T / none |
|---|---|---|---|---|---|
| Customer A/B, 50/50 | 75.8% | 4.2% | 0% / 100% / 0% | 0% | 0% / 100% / 0% |
| Zone randomization, 8 of 16 zones | 1.2% | 8.0% | 1.2% / 98.8% / 0% | 0% | 1.2% / 98.8% / 0% |
| Zone matched pairs + regression adjustment | 2.4% | 13.6% | 1.4% / 97.0% / 1.6% | 0% | 1.4% / 97.0% / 1.6% |
| Zone × time switchback, 60-min windows | 0% | 97.6% | 1.8% / 86.6% / 11.6% | 0% | 1.8% / 86.6% / 11.6% |
| City-wide switchback, 7 h, Bernoulli windows | 0.2% | 55.6% | 5.4% / 82.2% / 12.2% | 0% | 5.4% / 82.2% / 12.2% |
| **City-wide switchback, 7 h, balanced (recommended)** | 0% | 84.2% | 21.4% / 55.6% / 23.0% | 0% | 21.4% / 55.6% / 23.0% |

"Late CI above zero" is the share of runs whose 95% late-delivery CI lies entirely above zero; the
rest of a design's DON'T SHIP calls come from intervals too wide to rule out harm. Two readings:
the A/B test misleads on effect sizes, and the call also depends on which guardrails you include.
With the contribution guardrail, every design (the customer A/B included) blocks the fee cut,
because the 1,000 KRW per order shows up in any design.

Two cautions on reading the balanced switchback's calls. Its fee-cut 0% SHIP is not the evidence:
a two-week balanced switchback cannot clear the 2-pp late guardrail even for a nearly harmless
change (the off-peak cut below passes it in only 11.2% of runs). The evidence is
that its late-delivery CI lies above zero in 84.2% of runs. And its CR1 intervals
are conservative under the null (A/A rates in [docs/RESULTS.md](docs/RESULTS.md)); read with
randomization-inference intervals instead, batching says SHIP in 35.2% with randomization inference vs. 21.4% with CR1.

### Off-peak fee cut

The same 1,000 KRW cut, only from 14:00 to 17:00 (the lull between lunch and dinner). Its true
effect is +0.8% orders, +0.16 min delivery time and +0.37 pp late deliveries over the whole day, and the plan's call on it is SHIP. Each design is scored against the
truth on the minutes it measures (in brackets). The 7-hour switchback is a poor design for this
change: the cut sits entirely inside the first window (10:00–17:00), so on the 7 days whose second
window is treated nothing changes and half the test carries no contrast. A day-level switchback
(the whole city treated on 7 of the 14 days, no day effects possible) matches the change.

| Design (off-peak cut) | Orders (truth) | Delivery time, min (truth) | Late deliveries, pp (truth) | Total contribution (truth) | SD of orders lift | SHIP / DON'T SHIP / no decision |
|---|---|---|---|---|---|---|
| Customer A/B | +0.9% (+0.80%) | +0.01 (+0.16) | +0.02 (+0.37) | −4.0% (−4.1%) | 2.2 pp | 5.2% / 23.2% / 71.6% |
| City-wide switchback, 7 h, balanced | +1.0% (+0.97%) | +0.25 (+0.15) | +0.60 (+0.34) | −4.7% (−4.7%) | 1.1 pp | 0.2% / 91.2% / 8.6% |
| City-wide day-level switchback, 7 of 14 days | +1.3% (+0.80%) | +0.33 (+0.16) | +0.83 (+0.37) | −3.7% (−4.1%) | 5.2 pp | 0% / 98.4% / 1.6% |

The off-peak cut barely congests couriers, but its order lift is under 1%. The customer A/B
mostly cannot call it; the 7-hour switchback blocks it in 91.2% of runs because its
guardrail intervals are too wide; the day-level switchback says SHIP in 0% of runs:
with 14 whole days as units and no day effects, weekday and rain noise swamp the effect. No
two-week design here can show this change; it would need a longer test, or the plan's guardrails
evaluated only on the hours the change touches (not simulated).

### More results

In [`docs/RESULTS.md`](docs/RESULTS.md), each from the same `results/` files:

- **Inference:** CR1 vs. CR2 vs. randomization inference for both city-wide switchbacks, and a
  coverage diagnostic. Randomization inference fixes the Bernoulli design's A/A false-positive rate
  on orders (9.0% → 5.6%); the balanced design is calibrated under the null with any method;
  no method fixes delivery-time coverage on real effects (79–88% instead of 95%).
- **Decision-margin sensitivity:** the customer A/B's SHIP rate on the fee cut moves from 9.6% to 82.6% as the late-delivery margin goes from 0.5 to 3 points; the balanced switchback's calls do
  not move.
- **Zone designs:** matched pairs + regression adjustment halve the spread of complete zone
  randomization, but the delivery-time MDE is still 6.4 minutes.
- **Switchback window length** (with a diagnostic of why the orders SD peaks at 3.5-hour windows),
  **how the A/B bias depends on the market**, **CUPED** and **peeking**.

## How it works

The simulator ([`simulator.py`](src/deliveryexp/simulator.py), parameters in
[`config.py`](src/deliveryexp/config.py)): a 4 × 4 grid of zones with random sizes, 1,200
customers per zone, simulated in 10-minute slots from 10:00 to 24:00 over a two-week pre-period
and a two-week test. All replications in a batch run at once as numpy arrays.

- **Demand.** Gamma-distributed customer propensities that drift between pre-period and test; a
  lunch/dinner curve with weekend, rain and zone-by-day shocks.
- **Ordering.** A logistic conversion that falls with the delivery fee and with the ETA the app
  quotes (the previous slot's ETA in that zone): congestion lowers demand for everyone.
- **Couriers.** Capacity per zone planned from expected weekday demand, 30% headroom at the
  busiest slot; 20% of couriers float to adjacent zones; unserved work waits as backlog.
- **Delivery time** = prep + travel + an assignment wait that grows with utilization and backlog.
  Late = over 45 minutes; cancellations rise past 45 minutes.
- **Treatments.** Fee cut: 3,000 → 2,000 KRW (optionally only in some hours). Batching: up to 50%
  of orders ride with another order when couriers are busy.

Designs, estimators (FWL fixed effects, CR1/CR2, randomization inference, CUPED, O'Brien-Fleming,
mSPRT) and the decision readout are described in [`docs/METHODS.md`](docs/METHODS.md).

## What this does not show

- **No real data.** The marketplace is synthetic and its parameters are chosen to be plausible,
  not fitted to any company's data. The direction of the biases follows from shared capacity; the
  numbers are not real-world estimates.
- **Carryover is benign by construction.** Backlog, quoted ETAs and utilization reset every
  morning, courier supply is exogenous (couriers do not log on or off in response to demand or
  pay), and customers do not learn across days. So effects cannot spill across nights or build up
  over the test, and the near-zero bias of 7-hour windows partly reflects that. A real
  marketplace with supply response or habit formation would need a check of its own.
- **Simplified dispatch.** Couriers are a fluid capacity per zone, not agents with routes;
  batching is a share of orders, not a matching algorithm; restaurants never run out of kitchen
  capacity. Cancelled orders still use courier time.
- **The switchback layouts and guardrail margins were chosen after a pilot.** A 100-replication
  pilot with different seeds picked the two headline layouts and the margins (late-delivery: 1 →
  2 points). The full window grid and the margin re-read are reported so the choice can be
  checked; final numbers come from fresh seeds. The balanced design and the contribution margin
  were added in v2, before its final run.
- **Delivery-time intervals still under-cover** for the city-wide switchbacks on real effects, and
  the switchbacks' contribution-lift intervals are too wide (the SE treats the control mean as
  fixed; see [`docs/METHODS.md`](docs/METHODS.md)).
- **One city, one test length.** "Weeks for 80% power" extrapolates from two weeks, assuming the
  SE shrinks with the square root of test length.
- **Spillovers only through couriers.** No restaurant-side queues, word of mouth or long-run
  retention effect of a cheaper fee.

## Run it

CPU only.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m deliveryexp.run all      # every file in results/; or: make results
pytest -q
```

The full run took 425 s with 3 worker processes on a 12-core laptop; the exact command, seeds,
library versions and run time are in [`results/run_info.json`](results/run_info.json).
Reproduction is byte-identical with the numpy version recorded there (numpy's random streams can
change between versions). **Quick mode** for a smoke test (under a minute with 3 workers in our test; noisy,
not the published numbers):

```bash
python -m deliveryexp.run all --reps 50 --truth-reps 100 --peeking-reps 200 --sensitivity-reps 50 --ri-draws 200 --out quick
```

`python -m deliveryexp.run charts` redraws the charts, memo and `headline.json` from saved results.
The [stakeholder memo](results/memo_fee_cut.md) writes up the fee cut from the first replication
of each design (not a selected one).

## License

MIT. Synthetic data only.
