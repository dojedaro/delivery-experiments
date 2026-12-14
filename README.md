# Why the A/B test lies in a delivery marketplace, and which experiment design doesn't

**In a simulated delivery city, the standard customer-level A/B test overstates a 1,000 KRW fee cut's order lift by 37% (+11.9% vs. a true +8.7%) and misses its +3.0-minute delivery-time cost. For courier batching it gets the sign wrong. A city-wide switchback recovers both, at the price of much wider intervals. The marketplace is synthetic, so the true effect is known.**

Why: customers in test and control share the same couriers, so the control group is affected too.

[![CI](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![CPU only](https://img.shields.io/badge/runs%20on-CPU%2C%205--7%20min-lightgrey)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Each design's estimate over 500 simulated experiments vs. the true effect](results/bias_by_design.png)

Average over 500 simulated two-week experiments per design
([`results/design_comparison.csv`](results/design_comparison.csv),
[`results/ground_truth.json`](results/ground_truth.json)):

| | Truth | Customer A/B | City-wide switchback |
|---|---|---|---|
| Fee cut: orders | +8.7% | +11.9% | +8.6% (truth on its measured minutes: +8.5%) |
| Fee cut: delivery time | +2.98 min | +0.04 | +3.16 (truth on its measured minutes: +3.18) |
| Batching: delivery time | −1.78 min | +1.41 | −2.00 (truth on its measured minutes: −1.97) |
| Right call made (fee cut / batching) | | 24.2% / 0% | 99.8% / 5.4% |

The switchback does not score the first hour of each 7-hour window (burn-in), so its truth is the
effect on the minutes it measures; the full-day truth is in the Truth column. "Right call" uses
a pre-specified decision rule (margins set after a pilot, before the final runs): the fee cut
should not ship, batching should.

- **The switchback's price is noise.** On average it lands within 0.13 points of the true order
  lift, 0.03 minutes of the true delivery-time effect and about 0.1 points of the true
  late-delivery effect, but its delivery-time estimates vary 9× more from run to run than the
  A/B test's (SD 1.85 vs. 0.21 minutes).
- **Its intervals are too narrow with only 14 days as clusters.** Randomization inference fixes
  the A/A false-positive rate on orders (9.0% → 5.6%) but not delivery-time coverage on real
  effects (81–87% instead of 95%).
- **Two weeks is too short** to settle the guardrails: about 5 weeks for the fee cut's
  late-delivery effect and about 10 for batching's delivery-time effect at 80% power.

```bash
pip install -e ".[dev]"
python -m deliveryexp.run all
pytest -q
```

Everything is synthetic and the parameters are chosen, not fitted: see
[What this does not show](#what-this-does-not-show).

## Recommendation for this launch

Written as the product readout the simulation supports (synthetic numbers, not a real launch):

- **Fee cut: do not ship it city-wide.** It does grow orders (+8.7%), but it costs 1,000 KRW of
  contribution on every order (1,851 → 851 KRW per completed order) and, because couriers are
  already busy at peaks, it adds 3.0 minutes to every delivery and 6.9 points of late deliveries
  (20.6% → 27.4%). The customer A/B test that would have greenlit it cannot see either cost. If
  growth is the goal, test a fee cut limited to off-peak hours, when couriers are idle; that was
  not simulated here.
- **Batching: promising, not yet proven; extend the test rather than ship on two weeks.** The
  city-wide switchback's average reading (−2.0 minutes, −5.7 points of late deliveries, +1.7%
  orders) matches the truth, but a single two-week run is too noisy to clear the
  guardrails: it says SHIP in only 5.4% of runs. Run the city-wide switchback for about 10 weeks
  (80% power on the delivery-time effect, from the spread of estimates across runs) or accept a
  lower bar of evidence explicitly.
- **Do not use customer-level A/B tests for anything that changes courier load.** Use them for
  changes whose effect on total courier load is negligible, where they are precise and correct.

## Which design to use

| Situation | Design | What it costs |
|---|---|---|
| The change affects shared supply (fees, promotions, dispatch, courier pay) | **City-wide switchback**, long windows with a burn-in | Few independent units: wide intervals, weeks of runtime; use randomization inference for p-values |
| Units really are independent (no shared capacity, no network) | **Customer-level A/B**, with CUPED | Cheapest and most precise; biased the moment units interact |
| Supply is local and geographies barely interact | **Zone (cluster) randomization**, with CUPED | Few clusters: here the minimum detectable delivery-time effect is 11.8 minutes over two weeks |
| Interference is local in space and time | Zone × time switchback | Still biased here: floating couriers and backlog cross zone and window borders |

## Results

Two-week tests in a 16-zone city with 19,200 customers. 500 replications per design (fresh
customers, weather, demand shocks and assignment each time); ground truth from 1,000 paired
all-treated / all-control replications (Monte Carlo SE ≤ 0.04 points or minutes on every truth
value). Switchbacks drop the first minutes of every window from scoring, so they are compared
with the true effect **on the minutes they measure** (`estimand_by_layout` in
[`results/ground_truth.json`](results/ground_truth.json)); the other designs with the full-day
truth. Ranges are the 5th–95th percentile of the estimate across replications. Coverage is the
share of 95% CIs that contain the truth (Monte Carlo SE about ±1 point). Source:
[`results/design_comparison.csv`](results/design_comparison.csv).

**Fee cut (1,000 KRW lower delivery fee)**

| Design | Orders lift: mean (5–95%) | Truth | Coverage | Delivery time, min: mean (5–95%) | Truth | Coverage | Late deliveries, pp (truth) |
|---|---|---|---|---|---|---|---|
| Customer A/B, 50/50 | +11.9% (8.0 to 15.5) | +8.7% | 71.6% | +0.04 (−0.29 to +0.37) | +2.98 | 0.0% | +0.11 (+6.88) |
| Zone randomization, 8 of 16 zones | +9.7% (2.6 to 17.8) | +8.7% | 95.0% | +1.96 (−4.75 to +9.06) | +2.98 | 94.6% | +4.42 (+6.88) |
| Zone randomization + CUPED | +9.2% | +8.7% | 96.0% | | | | |
| Zone × time switchback, 60-min windows | +10.5% (8.3 to 12.8) | +8.7% | 70.6% | +1.50 (+0.98 to +2.16) | +2.99 | 3.8% | +3.70 (+6.89) |
| **City-wide switchback, 7-hour windows** | **+8.6%** (5.7 to 12.0) | +8.5% | 90.8% | **+3.16** (+0.57 to +6.45) | +3.18 | 84.4% | **+7.28** (+7.26) |

**Batching (pair orders when couriers are busy)**

| Design | Orders lift (truth) | Delivery time, min (truth) | Coverage (time) | Late deliveries, pp (truth) |
|---|---|---|---|---|
| Customer A/B | −1.5% (+1.6%) | **+1.41** (−1.78), wrong sign | 0.0% | +2.98 (−5.11) |
| Zone randomization | +0.6% (+1.6%) | −0.79 (−1.78) | 94.2% | −2.68 (−5.11) |
| Zone × time switchback, 60 min | +0.0% (+1.6%) | −0.40 (−1.78) | 2.4% | −1.84 (−5.13) |
| City-wide switchback, 7 h | +1.7% (+1.8%) | −2.00 (−1.97) | 79.2% | −5.65 (−5.55) |

- **The customer A/B test is precise and wrong.** Its SEs are right for what it measures (A/A
  false-positive rate on orders 4.8%; SE 0.0227 vs. across-run SD 0.0233), but it measures a
  world where only half the customers got the change.
- **Zone randomization is nearly unbiased and nearly useless for delivery time.** With 16 zones
  the SD of its delivery-time estimate is 4.0 minutes and its minimum detectable effect at 80%
  power is 11.8 minutes (t with 14 df). Couriers floating across zone borders leave a small
  spillover bias on orders: +1.0 point, +0.5 after CUPED.
- **A zone × time switchback is not enough.** Neighbouring zones in opposite arms still share
  floating couriers, and backlog carries across windows: it captures half the fee cut's
  delivery-time cost (+1.50 vs. +2.99 min).
- **The city-wide switchback is close to unbiased but its standard CIs are too narrow** (next
  table). At two weeks it is under-powered for the guardrails.
- **Toolkit checks:** CUPED cuts variance 42% (customers) and 74% (zones); peeking daily at an
  A/A test gives 16.9% false positives, against 4.4% for O'Brien-Fleming and 1.4% for mSPRT
  (sections below).

**Inference for the city-wide switchback: CR1 vs. CR2 vs. randomization inference.** 500
replications each; Monte Carlo SE about ±1.0 point on a 5% rate and ±1.3 points on a 90%
coverage ([`results/design_comparison.csv`](results/design_comparison.csv), metrics with `_cr2`
and `_ri` suffixes).

| | CR1, t(13) | CR2 (Bell-McCaffrey), t(13) | Randomization inference |
|---|---|---|---|
| A/A false-positive rate: orders / delivery time / late | 9.0% / 4.4% / 4.8% | 8.6% / 3.6% / 4.4% | 5.6% / 4.0% / 3.8% |
| Fee cut coverage: orders / delivery time / late | 90.8% / 84.4% / 88.6% | 91.8% / 85.6% / 89.2% | 94.2% / 86.8% / 92.0% |
| Batching coverage: orders / delivery time / late | 92.2% / 79.2% / 85.6% | 92.2% / 81.4% / 87.2% | 94.4% / 81.2% / 89.2% |

Randomization inference re-runs the design's own window assignment 1,000 times on the observed
outcomes and compares the studentized statistic. That makes the A/A test exact (the sharp null
holds there), and it brings the orders false-positive rate from 9.0% to 5.6%. It does **not**
fix coverage when there is a real effect: the RI interval (estimate ± RI critical value × SE)
assumes a constant additive effect; the likely reason is that in this model the delivery-time
effect is concentrated in the peaks, where utilization is high. CR2 helps only a little. With two
windows a day and day fixed effects, roughly half of the 14 days (those whose two windows got
different arms) carry information about treatment, so no small-sample correction recovers much;
more weeks should (not simulated).

**What the decision rule would have said.** Each design was read with the same pre-specified
plan ([`decision.py`](src/deliveryexp/decision.py)): ship if the primary metric wins and every
guardrail rules out harm beyond its margin (fee cut: late deliveries +2 pp, delivery time +2
min, cancellations +0.5 pp; batching: orders −1%, late deliveries +2 pp). Share of the 500 runs
ending in each call ([`results/design_comparison.json`](results/design_comparison.json),
`decisions`):

| | Right call | Customer A/B | Zone | Zone × time switchback | City-wide switchback |
|---|---|---|---|---|---|
| Fee cut | DON'T SHIP | **SHIP 75.8%** | DON'T SHIP 98.8% | DON'T SHIP 99.6% | DON'T SHIP 99.8% |
| Batching | SHIP | **DON'T SHIP 100%** | SHIP 1.2% | SHIP 1.8% | SHIP 5.4% (no decision 12.2%) |

The customer A/B test makes the wrong call most of the time on both changes. The other designs
mostly say DON'T SHIP on the fee cut, often for a weak reason: the city-wide switchback detects
the late-delivery increase (CI above zero) in 55.8% of runs and zone randomization in 8.8%; the
rest of their DON'T SHIP calls come from CIs too wide to rule out harm. For 80% power at the
true effect, the city-wide switchback would need about 5.2 weeks for the fee cut's late-delivery
effect and about 10 weeks for batching's delivery-time effect, using the spread of estimates across
runs (3.7 and 6.2 weeks if the too-small CR1 SEs were taken at face value;
`weeks_for_80pct_power_sd` and `weeks_for_80pct_power`).

The [stakeholder memo](results/memo_fee_cut.md) writes this up for the fee cut from one run of
each design (the first replication, not a selected one).

### Switchback window length: bias against variance

![Switchback bias and SD by window length](results/switchback_windows.png)

Fee cut, 500 replications per layout, 30-minute to 7-hour windows with 0, 20 or 60 minutes of
burn-in, scored against the truth on each layout's measured minutes
([`results/switchback_windows.csv`](results/switchback_windows.csv); the chart shows the
20-minute burn-in rows). Longer windows cut carryover bias; switching the whole city removes
spillover between zones; both cost precision. For delivery time, the city-wide bias goes from
−1.62 minutes (30-min windows, no burn-in) to −0.02 (7-hour windows, 60-min burn-in)
while the SD grows from 0.51 to 1.85 minutes. The zone × time design never gets closer than
−0.94 minutes: its spillover does not go away with longer windows.

### How much the A/B bias depends on the market

![Customer A/B bias vs. courier headroom and ETA sensitivity](results/sensitivity.png)

Fee cut, customer A/B vs. its own ground truth while one parameter moves
([`results/sensitivity.csv`](results/sensitivity.csv); 300 replications per point, 500/1,000 at
the base values; Monte Carlo SE ≤ 0.13 points on the bias):

| Parameter | Value | True orders lift | A/B estimate | True delivery-time effect, min | A/B estimate |
|---|---|---|---|---|---|
| Courier headroom at peak | 1.1 | +7.2% | +12.1% | +4.38 | +0.09 |
| | **1.3 (base)** | +8.7% | +11.9% | +2.98 | +0.04 |
| | 1.5 | +9.7% | +11.9% | +2.04 | +0.04 |
| | 1.8 | +10.6% | +11.8% | +1.21 | +0.01 |
| ETA sensitivity of demand (logit / 10 min) | 0 | +11.7% | +11.8% | +12.94 | +0.06 |
| | 0.06 | +9.4% | +11.9% | +4.51 | +0.05 |
| | **0.12 (base)** | +8.7% | +11.9% | +2.98 | +0.04 |
| | 0.24 | +8.0% | +12.0% | +1.87 | +0.05 |

The A/B test's number barely moves (about +12%) while the truth moves with the market. The
order-lift bias grows from 1.2 to 4.9 points as couriers get tighter, and disappears only when
customers ignore delivery time (then the whole cost shows up as congestion: +12.9 minutes, which
the A/B test still does not see). The delivery-time miss is near-total in every setting.

### CUPED

![CUPED standard errors](results/cuped.png)

Adjusting each unit's outcome with its own pre-period orders (two weeks before the test,
everyone in control) ([`results/cuped.json`](results/cuped.json)):

| Design (fee cut) | Variance reduction (95% CI) | Equivalent sample-size saving | MDE at 80% power, without → with |
|---|---|---|---|
| Customer A/B | 42% (35–48%) | 42% fewer customers | 6.4% → 4.6% |
| Zone randomization | 74% (71–77%) | 74% fewer zones (or weeks) | 13.2% → 7.3% (t with 14 → 13 df) |

CUPED helps most where units are heterogeneous (zones differ a lot in size). It changes
precision, not bias: on the customer A/B it tightens the CI around the wrong number (coverage
falls from 71.6% to 50.6%). **The size of the gain is a property of the synthetic data:**
customers' propensities drift between the pre-period and the test by a gamma factor with shape 8
(`customer_drift_shape`); more drift, or more new customers without history, would shrink it.

### Peeking

![False-positive rate of daily peeking](results/peeking.png)

2,000 simulated customer-level A/A tests read once a day for 14 days ([`results/peeking.json`](results/peeking.json)):

| Rule | False-positive rate (± MC SE) | Fee cut: power, mean day of stopping |
|---|---|---|
| Fixed horizon, one look at day 14 | 5.6% ± 0.5 | 100%, day 14 |
| Stop at the first daily p < 0.05 | **16.9% ± 0.8** | 100%, day 1.3 |
| O'Brien-Fleming, 14 planned looks | 4.4% ± 0.5 | 100%, day 4.2 |
| mSPRT (always valid) | 1.4% ± 0.3 | 99.8%, day 2.2 |

Daily peeking triples the false-positive rate. Both sequential methods hold it at or below 5%
and still stop early when there is a real effect. mSPRT is conservative here (1.4%), the price of
being valid at any number of looks.

## How it works

### The simulator ([`simulator.py`](src/deliveryexp/simulator.py), parameters in [`config.py`](src/deliveryexp/config.py))

A 4 × 4 grid of zones labelled with Seoul district names (labels only; the layout and sizes are
random), 1,200 customers per zone, simulated in 10-minute slots from 10:00 to 24:00 over a
two-week pre-period and a two-week test. All replications in a batch run at once as numpy arrays.

- **Demand.** Each customer has a gamma-distributed order propensity (shape 0.8: a few heavy
  users) that drifts between the pre-period and the test. App sessions follow a lunch/dinner
  curve, with weekend (+20%), rain (+25%, 20% of days) and zone-by-day shocks.
- **Ordering.** A session becomes an order with a logistic probability that falls with the
  delivery fee (0.15 logit points per 1,000 KRW) and with the ETA the app quotes, which is the
  previous slot's ETA in that zone (0.12 logit points per 10 minutes). This is the feedback loop:
  congestion lowers demand for everyone.
- **Couriers.** Each zone's courier capacity is planned from expected weekday demand, flatter
  than the demand peaks, with 30% headroom at the busiest slot; weekends and rain push demand
  past the plan. 20% of every zone's couriers float to adjacent zones in proportion to load
  (total capacity is conserved). Workload not served in a slot waits as backlog for the next one.
- **Delivery time** = restaurant prep + travel (slower in rain) + an assignment wait that grows
  with utilization (6 min × ρ⁴) plus the time to clear the backlog. Late = over 45 minutes
  (order-level spread 8 min); cancellations rise steeply past 45 minutes.
- **Treatments.** Fee cut: 3,000 → 2,000 KRW. Batching: a share of orders (up to 50%, growing
  with courier utilization) ride with another order, using 65% of a courier trip each and adding
  5 minutes to their own delivery.
- **Money.** Basket ~24,000 KRW (varies by customer), 9.8% commission, delivery fee, minus 3,500
  KRW courier cost per unbatched trip.

Invariants are unit-tested: capacity pooling conserves couriers, per-customer orders sum to the
zone totals, more demand means longer deliveries, the fee cut lengthens control customers' ETAs
in an A/B test, and runs are bit-for-bit reproducible from the seed.

### Designs ([`designs.py`](src/deliveryexp/designs.py))

Customer A/B (half of every zone's customers); zone randomization (exactly 8 of 16 zones);
zone × time switchback (each zone-window independently 50/50); city-wide switchback (each window
50/50 for the whole city); A/A versions of each. Switchbacks drop the first minutes of every
window (burn-in) so leftover backlog and quoted ETAs from the previous window are not scored.

### Estimators ([`stats.py`](src/deliveryexp/stats.py), [`analysis.py`](src/deliveryexp/analysis.py), [`sequential.py`](src/deliveryexp/sequential.py))

- Difference in means and relative lift with delta-method SEs; **ratio metrics** (ETA per order,
  late rate, contribution per order) with unit-level delta-method variance (tested against a
  bootstrap, and shown to be wider than a naive per-order SE).
- **Zone design:** zones are the units, Student t with 14 df (13 with CUPED).
- **Switchbacks:** two-way fixed-effects regression (zone × window-of-day, day) solved once per
  layout by Frisch–Waugh–Lovell; CR1 cluster-robust SEs by zone-day (by day for the city-wide
  design) with t(G − 1); CR2 bias-reduced SEs; ratio metrics via the joint covariance of
  numerator and denominator effects. Matches statsmodels' dummy-variable regression to 1e-8, and
  CR2 matches statsmodels' HC2 in the singleton-cluster case.
- **Randomization inference** for the city-wide switchback: 1,000 re-draws of the window
  assignment per replication, each one matrix product through the fixed projector; tested for
  exactness by full enumeration on a toy design.
- **CUPED**, **SRM** chi-square check on assignment units, **power / MDE** with the design's own
  t degrees of freedom, **O'Brien–Fleming** boundaries by exact recursive numerical integration
  (reproduces the published K = 5 constant 2.040) and **mSPRT** with a normal mixture.
- **Decision readout** ([`decision.py`](src/deliveryexp/decision.py)): primary metric plus
  non-inferiority guardrails, SRM gate, SHIP / DON'T SHIP / NO DECISION / INVALID.

### Glossary

- **GATE** (global average treatment effect): everyone treated vs. no one treated. What a launch
  decision needs.
- **Switchback:** randomize time windows (here, the whole city at once) instead of customers, so
  each arm lives with its own congestion. **Burn-in:** the first minutes of a window, not scored.
- **CUPED:** subtract the part of the outcome predicted by the same unit's pre-experiment value;
  same mean, less variance.
- **CR1 / CR2:** cluster-robust standard errors; CR2 (Bell-McCaffrey) corrects their downward
  bias with few clusters. **RI** (randomization inference): get the null distribution by
  re-running the random assignment on the observed data.
- **O'Brien-Fleming:** pre-planned interim looks with strict early boundaries. **mSPRT:** a test
  that stays valid however often you look.
- **SRM** (sample-ratio mismatch): the arms are not the size the design says; a sign of broken
  assignment or logging.

## What this does not show

- **No real data.** The marketplace is synthetic and its parameters are chosen to be plausible,
  not fitted to any company's data. The sensitivity sweep shows how the biases move with two of
  them; the direction follows from shared capacity, but the numbers are not real-world
  estimates.
- **Simplified dispatch.** Couriers are a fluid capacity per zone, not individual agents with
  routes; batching is a share of orders, not a matching algorithm; restaurants never run out of
  kitchen capacity; customers do not learn across days. Cancelled orders still use courier time.
- **The switchback layouts and guardrail margins were chosen after a pilot.** A 100-replication
  pilot with different seeds was used to pick the two headline switchback layouts (60-min zone ×
  time, 7-hour city-wide) and the guardrail margins (the late-delivery margin went from 1 to 2
  points because at 1 point even the customer A/B failed it on noise). The full window grid is
  reported so the choice can be checked; the final numbers come from fresh seeds.
- **City-wide switchback intervals still under-cover** for delivery time on real effects
  (81–87% with randomization inference, 79–84% with CR1); more weeks are the real fix.
- **One city, one test length.** The "weeks for 80% power" figures extrapolate from two weeks,
  assuming the SE shrinks with the square root of test length and the degrees of freedom stay
  fixed.
- **Spillovers only through couriers.** No restaurant-side queues, no word of mouth, no long-run
  effect of a cheaper fee on retention.

## Run it

CPU only. One command reproduces every file in `results/` (5–7 minutes on a 12-core laptop with
8 worker processes):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m deliveryexp.run all      # or: make results
pytest -q                          # 43 tests, ~30 s
```

`python -m deliveryexp.run charts` redraws the charts from the saved results. The run is
deterministic: two clean runs produce byte-identical JSON/CSV files (seeds are derived from
`--seed 2026` and the task name, so the worker count does not matter).

**Provenance.** [`results/run_info.json`](results/run_info.json) records the command, seeds,
replication counts, every simulator parameter, the library versions (Python 3.14.2, numpy 2.5.5,
scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2) and the run time (412 s; earlier identical runs took 300–304 s).

| File | Contents |
|---|---|
| `ground_truth.json` | true effects for both treatments, full day and per switchback layout, with control-world levels and Monte Carlo SEs |
| `design_comparison.json` / `.csv` | bias, SD, mean SE, RMSE, CI coverage, rejection rate, MDE and weeks for 80% power per design × metric (CR1, CR2, RI); A/A rates; decision shares |
| `replications.csv` | every estimate, SE, CI and p-value from every replication |
| `switchback_windows.csv` | the window × burn-in × scope grid |
| `sensitivity.csv` | customer A/B bias vs. courier headroom and ETA sensitivity |
| `cuped.json`, `peeking.json` | CUPED and peeking studies |
| `memo_fee_cut.md`, `memo_replication0.json` | the stakeholder memo and the single runs it quotes |

## Layout

```
src/deliveryexp/
  config.py       market and treatment parameters
  simulator.py    the marketplace (vectorized over replications)
  designs.py      assignment and measurement layouts
  stats.py        estimators: delta method, CUPED, cluster-robust / FWL, SRM, power
  sequential.py   O'Brien-Fleming and mSPRT
  analysis.py     per-design readouts, CR2, randomization inference
  decision.py     primary metric + guardrails -> ship / don't ship
  experiments.py  the studies, as independent seeded tasks
  report.py       charts and memo
  run.py          entry point
tests/            43 tests: known-answer estimators, bootstrap and statsmodels cross-checks,
                  RI exactness, sequential alpha control, simulator invariants, headline direction
```

## License

MIT. Synthetic data only; district names are used as labels.
