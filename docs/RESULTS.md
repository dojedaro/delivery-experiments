# More results

Companion to the [README](../README.md); every table here is generated into
[`results/headline.json`](../results/headline.json) and checked by a test.

### Inference for the city-wide switchbacks

**Inference.** A/A false-positive rates and CI coverage. The RI
p-values are exact under the sharp null; the RI intervals (estimate ± RI critical value × SE) are an
approximation, not a test inversion. Rates and coverage, 500 replications each (Monte Carlo SE
about ±1.0 point on a 5% rate and ±1.3 points on a 90% coverage). Randomization inference re-runs
each design's own assignment scheme 1,000 times on the observed outcomes.

| City-wide switchback | A/A false-positive rate: orders / time / late | Fee cut coverage: orders / time / late | Batching coverage: orders / time / late |
|---|---|---|---|
| Bernoulli: CR1, t(13) | 9.0% / 4.4% / 4.8% | 90.8% / 84.4% / 88.6% | 92.2% / 79.2% / 85.6% |
| Bernoulli: CR2, t(13) | 8.6% / 3.6% / 4.4% | 91.8% / 85.6% / 89.2% | 92.2% / 81.4% / 87.2% |
| Bernoulli: RI p-values; CI ≈ est ± RI critical value × SE | 5.6% / 4.0% / 3.8% | 94.2% / 86.8% / 92.0% | 94.4% / 81.2% / 89.2% |
| Balanced: CR1, t(13) | 5.2% / 2.8% / 3.6% | 94.2% / 88.4% / 93.4% | 95.8% / 80.2% / 86.4% |
| Balanced: CR2, t(13) | 5.6% / 2.8% / 3.6% | 93.8% / 88.0% / 93.0% | 95.6% / 80.0% / 86.2% |
| Balanced: RI p-values; CI ≈ est ± RI critical value × SE | 5.0% / 4.8% / 4.4% | 93.6% / 88.2% / 93.2% | 95.4% / 80.2% / 86.4% |

Randomization inference fixes the Bernoulli design's A/A false-positive rate on orders, and the
balanced design is calibrated under the null with any of the three methods. Neither fixes
delivery-time coverage on real effects. **Coverage diagnostic:** with Bernoulli windows only
7.1 of 14 days are informative on average; using t(informative days − 1) instead of
t(13) recovers a few points, and the errors are still about 1.6 times their SEs. Under balanced
assignment all 14 days are informative and the SE matches the spread across runs for the fee cut,
yet batching's delivery-time coverage stays near 80%. We have not isolated why; a plausible but
untested reason is that the effect differs by window of day, which a constant-effect interval
ignores.

| City-wide switchback | Informative days (mean) | Delivery-time coverage, t(13): fee cut / batching | With t(informative days − 1) | SD of (estimate − truth) / SE: fee cut / batching | SD across runs / mean SE (fee cut) |
|---|---|---|---|---|---|
| Bernoulli | 7.1 | 84.4% / 79.2% | 87.8% / 85.6% | 1.60 / 1.65 | 1.22 |
| Balanced | 14.0 | 88.4% / 80.2% | 88.4% / 80.2% | 1.30 / 1.85 | 0.98 |

### Decision-margin sensitivity

The late-delivery margin went from 1 to 2 points after a pilot. Re-reading
the saved runs under other margins (no re-simulation) shows how much the customer A/B's SHIP rate
depends on that choice; the balanced switchback's calls do not:

| Late-delivery margin | Fee cut: customer A/B SHIP | Fee cut: balanced switchback SHIP | Fee cut: call on truth | Batching: customer A/B SHIP | Batching: balanced switchback SHIP | Batching: call on truth |
|---|---|---|---|---|---|---|
| 0.5 pp | 9.6% | 0% | DON'T SHIP | 0% | 21.2% | SHIP |
| 1 pp | 33.0% | 0% | DON'T SHIP | 0% | 21.4% | SHIP |
| 1.5 pp | 58.4% | 0% | DON'T SHIP | 0% | 21.4% | SHIP |
| 2 pp (plan) | 75.8% | 0% | DON'T SHIP | 0% | 21.4% | SHIP |
| 3 pp | 82.6% | 0% | DON'T SHIP | 0% | 21.4% | SHIP |

### Zone designs: matched pairs

Complete randomization of 16 unequal zones is a weak baseline. Pairing zones by expected
pre-period orders and adjusting for pre-period orders halves the spread and brings the
delivery-time MDE down to 6.4 minutes, still too large for a 3-minute effect over two weeks:

| Design (fee cut) | SD of orders lift | SD of delivery-time effect | MDE, delivery time (80% power) | Coverage (time) | Orders bias |
|---|---|---|---|---|---|
| Zone randomization, 8 of 16 zones | 4.6 pp | 4.01 min | 11.8 min | 94.6% | +1.0 pp |
| Zone matched pairs + regression adjustment | 2.4 pp | 2.08 min | 6.4 min | 91.6% | +1.1 pp |

The matched-pair SEs run slightly below the spread across runs (8 pairs is few clusters); the rest of its under-coverage is the design's own bias.

### Switchback window length: bias against variance

![Switchback bias and SD by window length](../results/switchback_windows.png)

Fee cut, 500 replications per layout, 30-minute to 7-hour windows with 0, 20 or 60 minutes of
burn-in, Bernoulli windows, scored against the truth on each layout's measured minutes
([`results/switchback_windows.csv`](../results/switchback_windows.csv); the chart plots every row
and circles the headline layout). For delivery time, the city-wide bias goes from
−1.62 minutes (30-min windows, no burn-in) to −0.02 (7-hour
windows, 60-min burn-in) while the SD grows from 0.51 to 1.85
minutes. The zone × time design never gets closer than −0.94 minutes.

**Why the city-wide orders SD peaks at 3.5-hour windows** (2.1, 2.7 and 1.9 pp at 2 h, 3.5 h and 7 h,
60-min burn-in). A diagnostic rerun without day-level demand shocks (no rain, no weekend effect, no
zone-by-day noise; [`switchback_window_diagnostic.json`](../results/switchback_window_diagnostic.json))
gives 1.7, 1.7 and 1.4 pp: the peak disappears, so it comes from day-level shocks. Those
shocks scale every window of a day, while the regression's day effects are additive, so what is
left depends on how unequal the windows are: the four 3.5-hour windows hold 33 / 9 / 46 / 12%
of control orders, the two 7-hour windows 41 / 59%. That fits the 3.5-hour peak, but
we have not shown why 2-hour windows, which are also unequal, are less affected.

### How much the A/B bias depends on the market

![Customer A/B bias vs. courier headroom and ETA sensitivity](../results/sensitivity.png)

Fee cut, customer A/B vs. its own ground truth while one parameter moves
([`results/sensitivity.csv`](../results/sensitivity.csv); 300 replications per point, 500/1,000 at
the base values):

| Parameter | Value | True orders lift | A/B estimate | True delivery-time effect, min | A/B estimate |
|---|---|---|---|---|---|
| Courier headroom at peak | 1.1 | +7.2% | +12.1% | +4.38 | +0.09 |
|  | **1.3 (base)** | +8.7% | +11.9% | +2.98 | +0.04 |
|  | 1.5 | +9.7% | +11.9% | +2.04 | +0.04 |
|  | 1.8 | +10.6% | +11.8% | +1.21 | +0.01 |
| ETA sensitivity of demand (logit / 10 min) | 0 | +11.7% | +11.8% | +12.94 | +0.06 |
|  | 0.06 | +9.4% | +11.9% | +4.51 | +0.05 |
|  | **0.12 (base)** | +8.7% | +11.9% | +2.98 | +0.04 |
|  | 0.24 | +8.0% | +12.0% | +1.87 | +0.05 |

The A/B test's number barely moves (about +12%) while the truth moves with the market; the
delivery-time miss is near-total in every setting.

### CUPED

![CUPED: spread of the orders-lift estimate across runs](../results/cuped.png)

Adjusting each unit's outcome with its own pre-period orders; the chart and the MDE column use
the spread of the estimates across runs, the same basis as the variance reduction ([`results/cuped.json`](../results/cuped.json)):

| Design (fee cut) | Variance reduction (95% CI) | Equivalent sample-size saving | MDE at 80% power, without → with |
|---|---|---|---|
| Customer A/B | 42% (35–48%) | 42% fewer customers | 6.5% → 5.0% |
| Zone randomization | 74% (71–77%) | 74% fewer zones (or weeks) | 13.8% → 7.0% |

CUPED changes precision, not bias: on the customer A/B it tightens the CI around the wrong number
(coverage falls from 71.6% to 50.6%). The size of the gain is a property of the synthetic
data (how much customers' propensities drift between the pre-period and the test).

### Peeking

![False-positive rate of daily peeking](../results/peeking.png)

2,000 simulated customer-level A/A tests read once a day for 14 days ([`results/peeking.json`](../results/peeking.json)):

| Rule | A/A false-positive rate (± MC SE) | Fee cut (customer A/B): power, mean day of stopping |
|---|---|---|
| Fixed horizon, one look at day 14 | 5.6% ± 0.5 | 100%, day 14.0 |
| Stop at the first daily p < 0.05 | 16.9% ± 0.8 | 100%, day 1.3 |
| O'Brien-Fleming, 14 planned looks | 4.4% ± 0.5 | 100%, day 4.2 |
| mSPRT (always valid) | 1.4% ± 0.3 | 99.8%, day 2.2 |

Daily peeking triples the false-positive rate; both sequential methods hold it at or below 5%.
**Caveat:** the power and stopping-day column is for the customer A/B test, whose estimand is
biased (it sees the inflated order lift), so it shows how fast a sequential test stops, not that
stopping early gives the right answer.
