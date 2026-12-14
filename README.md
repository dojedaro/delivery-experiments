# Why the A/B test lies in a delivery marketplace, and which experiment design doesn't

**In a simulated food-delivery city where every customer shares the same couriers, a customer-randomized A/B test overstates the order lift of a 1,000 KRW delivery-fee cut by 37% (+11.9% vs. a true +8.7%) and misses its whole delivery cost: it measures +0.04 minutes of delivery time where the true effect is +3.0 minutes and +6.9 points of late deliveries. For a courier-batching change it gets the sign wrong (+1.4 minutes vs. a true −1.8). A city-wide switchback with 7-hour windows recovers the order-lift and delivery-time effects of both changes to within 0.2 points and 0.25 minutes, but its delivery-time CIs are 7× wider than the A/B test's and cover the truth 85–92% of the time instead of 95%.** Everything here is synthetic: a documented simulator, 500 replications per design, and a ground truth that a real company never gets to see.

[![CI](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/dojedaro/delivery-experiments/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![CPU only](https://img.shields.io/badge/runs%20on-CPU%2C%20~3%20min-lightgrey)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Each design's estimate over 500 simulated experiments vs. the true effect](results/bias_by_design.png)

## Why this matters

A delivery marketplace has two sides that share capacity. If half the customers get a cheaper
delivery fee, they order more, couriers get busier, and **the control half waits longer too**.
The A/B test compares two groups that both live in the congested world, so it sees the demand
lift (inflated, because control demand is suppressed by the congestion the treatment created)
and none of the delivery-time cost. A dispatch change has the mirror-image problem: batching
frees courier time for everyone, so the treated group's batching delay shows up and the shared
benefit does not.

The decision this repo is built around: a team wants to test (a) a **1,000 KRW lower delivery
fee** to grow orders, and (b) **order batching** to shorten deliveries. Decision metrics are
orders, GMV, contribution per order, delivery time (ETA), late-delivery rate, cancellations and
courier utilization. Ground truth is the **global average treatment effect (GATE)**: the same
simulated city run once with everyone treated and once with no one treated.

## Results

Two-week tests in a 16-zone city with 19,200 customers. 500 replications per design (fresh
customers, weather, demand shocks and assignment each time); ground truth from 1,000 paired
all-treated / all-control replications (Monte Carlo SE ≤ 0.04 points or minutes on every truth value below).
Ranges are the 5th–95th percentile of the estimate across replications. Source:
[`results/design_comparison.csv`](results/design_comparison.csv), [`results/ground_truth.json`](results/ground_truth.json).

**Fee cut (1,000 KRW lower delivery fee)**

| Design | Orders lift: mean (5–95%) | CI covers truth | Delivery time, min: mean (5–95%) | CI covers truth | Late deliveries, pp | A/A false-positive rate (orders) |
|---|---|---|---|---|---|---|
| **Truth (GATE)** | **+8.7%** | | **+2.98** | | **+6.88** | |
| Customer A/B, 50/50 | +11.9% (8.0 to 15.5) | 72% | +0.04 (−0.29 to +0.37) | 0% | +0.11 | 4.8% |
| Zone randomization, 8 of 16 zones | +9.7% (2.6 to 17.8) | 95% | +1.96 (−4.8 to +9.1) | 95% | +4.42 | 4.2% |
| Zone randomization + CUPED | +9.2% | 96% | | | | 5.2% |
| Zone × time switchback, 60-min windows | +10.5% (8.3 to 12.8) | 71% | +1.50 (+0.98 to +2.16) | 4% | +3.70 | 4.8% |
| **City-wide switchback, 7-hour windows** | **+8.6%** (5.7 to 12.0) | 90% | **+3.16** (+0.57 to +6.45) | 87% | **+7.28** | 9.0% |

**Batching (pair orders when couriers are busy)**

| Design | Orders lift | Delivery time, min | CI covers truth (time) | Late deliveries, pp |
|---|---|---|---|---|
| **Truth (GATE)** | **+1.6%** | **−1.78** | | **−5.11** |
| Customer A/B | −1.5% | **+1.41** (wrong sign) | 0% | +2.98 |
| Zone randomization | +0.6% | −0.79 | 94% | −2.68 |
| Zone × time switchback, 60 min | +0.0% | −0.40 | 2% | −1.84 |
| City-wide switchback, 7 h | +1.7% | −2.00 | 85% | −5.65 |

- **The customer A/B test is precise and wrong.** Its SEs are honest for what it measures (A/A
  false-positive rate 4.8%, SE 0.0227 vs. an across-run SD of 0.0233), but what it measures is
  not what happens when everyone gets the change. For the fee cut it overstates orders by 3.2
  points and never sees the delivery cost; for batching it reports a significant slowdown in
  100% of runs when the real effect is a speed-up.
- **Zone randomization is roughly unbiased and nearly useless for delivery time.** With 16 zones,
  the SD of its delivery-time estimate is 4.0 minutes, and the minimum detectable effect at 80%
  power is 10.9 minutes. It still carries a small spillover bias (couriers float across zone
  borders): +1.0 point on the orders lift, +0.5 after CUPED.
- **A zone × time switchback is not enough.** Short windows in neighbouring zones still share
  floating couriers, and the backlog from the previous window carries over. At 60-minute windows
  it captures only half of the fee cut's delivery cost (+1.50 vs. +2.98 min).
- **Switching the whole city at once, in long windows, removes the bias but costs precision.**
  The city-wide switchback is within 0.25 minutes and 0.2 points of lift of the truth on both treatments.
  Its CIs under-cover (85–92% instead of 95%; A/A false-positive rate 9.0% on orders) because 14
  days are only 14 independent clusters. At two weeks it is under-powered for the guardrails:
  80% power on the fee cut's late-delivery effect needs about 3.5 weeks, and on batching's
  delivery-time effect about 6.6 weeks (`weeks_for_80pct_power` in the results).

**What the decision rule would have said.** Each design was read with the same pre-registered
plan ([`decision.py`](src/deliveryexp/decision.py)): ship if the primary metric wins and every
guardrail rules out harm beyond its margin (late deliveries +2 pp, delivery time +2 min,
cancellations +0.5 pp for the fee cut). Share of the 500 runs ending in each call
([`results/design_comparison.json`](results/design_comparison.json), `decisions`):

| | Right call | Customer A/B | Zone | Zone × time switchback | City-wide switchback |
|---|---|---|---|---|---|
| Fee cut | DON'T SHIP | **SHIP 76%** | DON'T SHIP 99% | DON'T SHIP 100% | DON'T SHIP 100% |
| Batching | SHIP | **DON'T SHIP 100%** | SHIP 1% | SHIP 2% | SHIP 5% (no decision 12%) |

The customer A/B test makes the wrong call most of the time on both changes. The other designs
mostly say DON'T SHIP on the fee cut, but often for a weak reason: the city-wide switchback
detects the late-delivery increase (CI above zero) in 56% of runs, zone randomization in 9%; the
rest of their DON'T SHIP calls come from CIs too wide to rule out harm. On batching no design
gets to SHIP reliably in two weeks. The honest conclusion is that the right design here is the
city-wide switchback **run for longer**, not that any two-week design is good enough.

The [stakeholder memo](results/memo_fee_cut.md) writes this up for the fee cut from one run of
each design (the first replication, not a selected one).

### Switchback window length: bias against variance

![Switchback bias and SD by window length](results/switchback_windows.png)

Fee cut, 500 replications per layout, 30-minute to 7-hour windows with 0, 20 or 60 minutes of
burn-in ([`results/switchback_windows.csv`](results/switchback_windows.csv)). Longer windows
and longer burn-in cut carryover bias; switching the whole city removes spillover between zones.
Both cost precision. For delivery time, the city-wide bias falls from −1.6 minutes (30-min
windows, no burn-in) to +0.2 (7-hour windows, 60-min burn-in) while the SD grows from 0.5 to 1.8
minutes. The zone × time design never gets below −0.8 minutes of bias: its spillover does not
go away with longer windows.

### CUPED

![CUPED standard errors](results/cuped.png)

Adjusting each unit's outcome with its own pre-period orders (two weeks before the test,
everyone in control) ([`results/cuped.json`](results/cuped.json)):

| Design (fee cut) | Variance reduction (95% CI) | Equivalent sample-size saving | MDE at 80% power, without → with |
|---|---|---|---|
| Customer A/B | 42% (35–48%) | 42% fewer customers | 6.4% → 4.6% |
| Zone randomization | 74% (71–77%) | 74% fewer zones (or weeks) | 13.2% → 7.3% |

CUPED gives the largest gain where units are heterogeneous: zones differ a lot in size, and last
fortnight's orders predict this fortnight's well. It changes precision, not bias: on the
customer A/B it makes the CI tighter around the wrong number (coverage falls from 72% to 51%).

### Peeking

![False-positive rate of daily peeking](results/peeking.png)

2,000 simulated customer-level A/A tests read once a day for 14 days ([`results/peeking.json`](results/peeking.json)):

| Rule | False-positive rate (± MC SE) | Fee cut: power, mean day of stopping |
|---|---|---|
| Fixed horizon, one look at day 14 | 5.6% ± 0.5 | 100%, day 14 |
| Stop at the first daily p < 0.05 | **16.9% ± 0.8** | 100%, day 1.3 |
| O'Brien-Fleming, 14 planned looks | 4.4% ± 0.5 | 100%, day 4.2 |
| mSPRT (always-valid) | 1.4% ± 0.3 | 99.8%, day 2.2 |

Daily peeking triples the false-positive rate. Both sequential methods hold it at or below 5%
and still stop early when there is a real effect. mSPRT is conservative here (1.4%), the price of
being valid at any number of looks.

## How it works

### The simulator ([`simulator.py`](src/deliveryexp/simulator.py), parameters in [`config.py`](src/deliveryexp/config.py))

A 4 × 4 grid of zones labelled with Seoul district names (labels only; the layout and sizes are
random), 1,200 customers per zone, simulated in 10-minute slots from 10:00 to 24:00 over a
two-week pre-period and a two-week test. All replications in a batch run at once as numpy arrays;
500 replications of a design take about 15 seconds on one CPU core.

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
- **Zone design:** zones are the units, Student t with 14 df.
- **Switchbacks:** two-way fixed-effects regression (zone × window-of-day, day) solved once per
  layout by Frisch–Waugh–Lovell, CR1 cluster-robust SEs by zone-day (or by day for the city-wide
  design), ratio metrics via the joint covariance of numerator and denominator effects. Matches
  statsmodels' dummy-variable regression to 1e-8 in the tests.
- **CUPED** with the pre-period value of the same metric; **SRM** chi-square check on assignment
  units; **power / MDE** calculator; **O'Brien–Fleming** boundaries by exact recursive numerical
  integration (reproduces the published K = 5 constant 2.040) and **mSPRT** with a normal mixture.
- **Decision readout** ([`decision.py`](src/deliveryexp/decision.py)): primary metric plus
  non-inferiority guardrails, SRM gate, SHIP / DON'T SHIP / NO DECISION / INVALID.

## What this does not show

- **No real data.** The marketplace is synthetic and its parameters are chosen to be plausible,
  not fitted to any company's data. The sizes of the biases depend on them: with more courier
  headroom the A/B bias shrinks; with stronger ETA sensitivity it grows. The direction of the
  bias follows from shared capacity and should hold generally; the numbers should not be quoted
  as real-world estimates.
- **Simplified dispatch.** Couriers are a fluid capacity per zone, not individual agents with
  routes; batching is a share of orders, not a matching algorithm; restaurants never run out of
  kitchen capacity; customers do not learn across days. Cancelled orders still use courier time.
- **The switchback layouts and guardrail margins were chosen after a pilot.** A 100-replication
  pilot with different seeds was used to pick the two headline switchback layouts (60-min zone ×
  time, 7-hour city-wide) and the guardrail margins. The full window grid is reported so the
  choice can be checked; the final numbers come from fresh seeds.
- **City-wide switchback CIs under-cover** (85–92%) with only 14 day-clusters. A
  randomization-inference p-value, or more weeks, would fix this; neither is implemented.
- **One city, one test length.** No variation in city size, number of zones or test duration
  beyond the window grid; the "weeks for 80% power" figures assume the SE shrinks with the square
  root of test length.
- **Customer-level spillovers only through couriers.** No restaurant-side effects (prep queues),
  no cross-customer word of mouth, no long-run effects of a cheaper fee on retention.

## Run it

CPU only. One command reproduces every file in `results/` (about 3 minutes on a 12-core laptop
with 8 worker processes):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m deliveryexp.run all      # or: make results
pytest -q                          # 39 tests, ~30 s
```

`python -m deliveryexp.run charts` redraws the charts from the saved results. The run is
deterministic: two clean runs produce byte-identical JSON/CSV files (seeds are derived from
`--seed 2026` and the task name, so the worker count does not matter).

**Provenance.** [`results/run_info.json`](results/run_info.json) records the command, seeds,
replication counts, every simulator parameter, the library versions (Python 3.14.2, numpy 2.5.5,
scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2) and the run time (183 s).

| File | Contents |
|---|---|
| `ground_truth.json` | GATE of every metric for both treatments, with control-world levels and Monte Carlo SEs |
| `design_comparison.json` / `.csv` | bias, SD, mean SE, RMSE, CI coverage, rejection rate, MDE and weeks for 80% power, per design × metric; A/A rates; decision shares |
| `replications.csv` | every estimate, SE, CI and p-value from every replication |
| `switchback_windows.csv` | the window × burn-in × scope grid |
| `cuped.json`, `peeking.json` | studies 3 and 4 |
| `memo_fee_cut.md`, `memo_replication0.json` | the stakeholder memo and the single runs it quotes |

## Layout

```
src/deliveryexp/
  config.py       market and treatment parameters
  simulator.py    the marketplace (vectorized over replications)
  designs.py      assignment and measurement layouts
  stats.py        estimators: delta method, CUPED, cluster-robust / FWL, SRM, power
  sequential.py   O'Brien-Fleming and mSPRT
  analysis.py     per-design readouts
  decision.py     primary metric + guardrails -> ship / don't ship
  experiments.py  the studies, as independent seeded tasks
  report.py       charts and memo
  run.py          entry point
tests/            39 tests: known-answer estimators, bootstrap and statsmodels cross-checks,
                  sequential alpha control, simulator invariants
```

## License

MIT. Synthetic data only; district names are used as labels.
