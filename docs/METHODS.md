# Methods, glossary and files

Companion to the [README](../README.md). Everything here describes code in
[`src/deliveryexp`](../src/deliveryexp); every number quoted in the README comes from a file in
[`results/`](../results).

## Designs ([`designs.py`](../src/deliveryexp/designs.py))

- **Customer A/B:** half of every zone's customers (a fresh random half in each replication).
- **Zone randomization:** exactly 8 of the 16 zones, completely at random.
- **Zone matched pairs:** zones sorted by their expected pre-period orders (zone size times the
  sum of its customers' pre-period propensities, known before the test), paired with their
  neighbour in that order, one zone per pair treated by a coin flip.
- **Zone × time switchback:** each zone-window independently 50/50.
- **City-wide switchback, Bernoulli:** each window 50/50 for the whole city.
- **City-wide switchback, balanced:** exactly half the windows of every day are treated, for the
  whole city. With two 7-hour windows a day, one window is treated each day and the first window is
  treated on exactly 7 of the 14 days (uniform over all C(14, 7) = 3,432 such assignments). This
  makes every day informative under day fixed effects (under Bernoulli windows, the days whose two
  windows got the same arm carry no information) and rules out the degenerate draw where the arm is
  collinear with the window of the day. For W windows a day the scheme is a cyclic base (day i
  treats windows i … i + W/2 − 1 mod W) with randomly permuted days and window labels;
  `switchback_assignment` documents it and the tests check it.
  Caveats of the balanced design: (1) every day switches arms at 17:00, so it has the most
  carryover exposure possible for two windows a day (the bias stays small here, partly because the
  simulator resets overnight; see the README); (2) it does not stratify on weekday, so weekends can
  fall unevenly on the two window positions; (3) the analysis uses t(13) like the Bernoulli design,
  although with window-of-day effects also estimated from 14 day-clusters t(12) would be a little
  more conservative.
- **City-wide day-level switchback** (used only for the off-peak fee cut): the whole city is
  treated on exactly 7 of the 14 days, all day. It has no day fixed effects (they would absorb the
  arm), clusters by day, t(13).
- A/A versions of each. Switchbacks drop the first minutes of every window (burn-in), so leftover
  backlog and quoted ETAs from the previous window are not scored; they are compared with the
  true effect on the minutes they measure.

## Estimators ([`stats.py`](../src/deliveryexp/stats.py), [`analysis.py`](../src/deliveryexp/analysis.py), [`sequential.py`](../src/deliveryexp/sequential.py))

- Difference in means and relative lift with delta-method SEs; **ratio metrics** (ETA per order,
  late rate, contribution per order) with unit-level delta-method variance (tested against a
  bootstrap, and shown to be wider than a naive per-order SE).
- **Zone design:** zones are the units, Student t with 14 df (13 with CUPED).
- **Matched pairs:** regression of each zone total on treatment, pair fixed effects and the zone's
  pre-period orders (regression adjustment); cluster-robust SEs by pair with small-sample factor
  G / (G − 2) (two parameters not nested in the pairs), t with 6 df (8 pairs, one df for the
  covariate). The usual CR1 factor would also count the 8 pair effects, which are absorbed within
  clusters, and inflate the SE about 1.5×; a test checks ~95% coverage under an iid null.
- **Switchbacks:** two-way fixed-effects regression (zone × window-of-day, day) solved once per
  layout by Frisch–Waugh–Lovell; CR1 cluster-robust SEs by zone-day (by day for the city-wide
  designs) with t(G − 1); CR2 bias-reduced SEs; ratio metrics via the joint covariance of numerator
  and denominator effects. Matches statsmodels' dummy-variable regression to 1e-8; CR2 matches
  statsmodels' HC2 with singleton clusters and a dense Bell-McCaffrey implementation with
  multi-observation clusters.
- **Randomization inference** for the city-wide switchbacks: 1,000 re-draws of the window
  assignment per replication **under the design's own scheme** (Bernoulli or balanced), each one
  matrix product through the fixed projector; tested for exactness by full enumeration on a toy
  design. The RI p-value is exact under the sharp null; the RI interval (estimate ± RI critical
  value × SE) is an approximation, not a test inversion.
- **Known limitation, lift SEs:** lifts are b / (control mean) with the control mean treated as
  fixed. When the effect is large and scales with the day's demand (the fee cut's −50% total
  contribution), coefficient and control mean co-move and the SE is too wide: for the balanced
  switchback, the contribution-lift SE is about 2.4× the spread across runs. A cluster-level delta
  method with the raw control mean made it wider still, so it was not adopted.
- **CUPED**, **SRM** chi-square check on assignment units, **power / MDE** with the design's own
  t degrees of freedom, **O'Brien–Fleming** boundaries by exact recursive numerical integration
  (reproduces the published K = 5 constant 2.040) and **mSPRT** with a normal mixture.
- **Decision readout** ([`decision.py`](../src/deliveryexp/decision.py)): primary metric plus
  non-inferiority guardrails, SRM gate, SHIP / DON'T SHIP / NO DECISION / INVALID. Calls use the
  CR1 intervals with t(G − 1); `decisions_randomization_inference` in `design_comparison.json`
  repeats them with RI intervals for the city-wide switchbacks. The margins
  were fixed after a pilot (not a formal pre-registration); the README reports the calls under
  other late-delivery margins and with a total-contribution guardrail added.

**Scoring.** `summarize` in [`experiments.py`](../src/deliveryexp/experiments.py) reports per
design and metric: bias against the design's own estimand, SD across replications, mean SE, RMSE,
CI coverage, the two-sided rejection rate, the one-directional shares of CIs entirely above or
below zero, the SD of (estimate − truth) / SE, the MDE and the test length for 80% power (from
the mean SE and, more honestly when SEs are too small, from the SD across replications). For the
switchbacks it also counts the informative clusters per run and recomputes coverage with
t(informative clusters − 1) critical values, as a diagnostic.

## Glossary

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

## Provenance and reproduction

[`results/run_info.json`](../results/run_info.json) records the command, seeds, replication
counts, every simulator parameter, the Python and library versions and the run time of the run
that produced `results/`. Seeds are derived from `--seed 2026` and each task's name through
`numpy.random.SeedSequence`, so the worker count does not matter and two clean runs produce
byte-identical JSON/CSV files (apart from the run time in `run_info.json`). Exact reproduction
needs the same numpy version as in `run_info.json`, because numpy does not guarantee identical
random streams across versions; other versions give statistically equivalent, not identical,
numbers.

## Files in `results/`

| File | Contents |
|---|---|
| `ground_truth.json` | true effects for each treatment, full day and per switchback layout, with control-world levels, absolute changes, Monte Carlo SEs and the per-window-of-day profile |
| `design_comparison.json` / `.csv` | bias, SD, mean SE, RMSE, CI coverage, rejection rate, one-directional CI shares, MDE and weeks for 80% power per design × metric (CR1, CR2, RI); A/A rates; decision shares under the plan, with a contribution guardrail and under other late-delivery margins |
| `replications.csv` | every estimate, SE, CI and p-value from every replication |
| `switchback_windows.csv` | the window × burn-in × scope grid |
| `switchback_window_diagnostic.json` | SD of the city-wide estimate with and without day-level demand shocks, and the per-window-of-day order shares and true effects |
| `sensitivity.csv` | customer A/B bias vs. courier headroom and ETA sensitivity |
| `cuped.json`, `peeking.json` | CUPED and peeking studies |
| `memo_fee_cut.md`, `memo_replication0.json` | the stakeholder memo and the single runs it quotes |
| `headline.json` | every number and table the README quotes, as generated strings (a test checks the README against it) |
| `run_info.json` | provenance (see above) |

## Code layout

```
src/deliveryexp/
  config.py       market and treatment parameters
  simulator.py    the marketplace (vectorized over replications)
  designs.py      assignment layouts, incl. balanced switchback and matched pairs
  stats.py        estimators: delta method, CUPED, cluster-robust / FWL, SRM, power
  sequential.py   O'Brien-Fleming and mSPRT
  analysis.py     per-design readouts, CR2, randomization inference
  decision.py     primary metric + guardrails -> ship / don't ship
  experiments.py  the studies, as independent seeded tasks
  report.py       charts and memo
  tables.py       README numbers and tables (results/headline.json)
  run.py          entry point
tests/            known-answer estimators, bootstrap and statsmodels cross-checks, RI exactness,
                  balanced-assignment checks, sequential alpha control, simulator invariants,
                  and a check that this README matches results/headline.json
```
