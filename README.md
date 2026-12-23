# TrustDial

Open-source Python library and benchmark of learning-augmented online trading rules: selling rules that use an ML price forecast when it is right, and keep a proven worst-case guarantee when it is wrong. Implements El-Yaniv, Sun et al. (NeurIPS 2021) and PROFILE/ADA-PO (NeurIPS 2024), with adversarial tests that check the bounds.

## The problem in one paragraph

You must sell 1 unit of an asset (say 1 BTC) within a window, and prices are known to stay in a range `[L, U]`, with `θ = U / L`. Prices arrive one at a time, every sale is final, and anything left at the end is sold at the last price. An algorithm is scored by its **competitive ratio**: the best price in hindsight divided by its own revenue (≥ 1, lower is better). An ML model may give a **prediction** `P` of the window's maximum price. A good rule should be near 1 when `P` is right (**consistency**) and still bounded when `P` is wrong (**robustness**).

## Install (development)

```bash
git clone https://github.com/Andisha2004/TrustDial.git
cd TrustDial
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest -q
```

## Quick example

```python
import numpy as np
from trustdial import gbm_path, rolling_windows, inject_crash, max_search_ratio, one_way_trading_ratio

rng = np.random.default_rng(0)
prices = gbm_path(n=2016 * 10, s0=100_000, sigma=0.002, rng=rng)  # ten weeks of synthetic 5-minute prices
weeks = [inject_crash(w, prob=0.2, rng=rng) for w in rolling_windows(prices, window=2016)]

print(len(weeks), weeks[0].theta)
print(max_search_ratio(4.0))       # 2.0   : best possible when you must sell all at once
print(one_way_trading_ratio(4.0))  # ~1.60 : best possible when you can sell gradually
```

### See the problem in numbers

`python examples/week3_demo.py` reproduces the paper's ±10% profile set-up and compares PROFILE, Sun et al. and ADA-PO.

`python examples/week2_demo.py` shows the trust dial: how consistency and robustness move with `λ`, and the brittleness that motivates Week 3.


`python examples/week1_demo.py` runs every rule on a rise-to-$200k-then-crash week. Follow-the-forecast scores 1.000 with an exact forecast but 4.000 (the worst possible, `θ`) when the forecast is 0.1% too high. The `√(LU)` rule stays under its bound of 2, and the one-way threshold rule stays under `α* ≈ 1.604`.

## What the tests verify

Property-based tests ([Hypothesis](https://hypothesis.readthedocs.io)) generate thousands of random and adversarial price paths (rise then crash, shuffles, repeats) and check that:
- `√(LU)` never exceeds `√θ`, and the bound is reached on the known worst-case paths (so it is tight, not loose);
- the one-way threshold never exceeds `α*`, and a fine rise-then-crash comes within 0.1% of it;
- follow-the-forecast is exactly 1 with a perfect forecast, never worse than `θ`, and hits `θ` with a 0.1% over-forecast;
- the linear blend meets Sun et al.'s robustness `λ√θ + (1−λ)θ` exactly and gains no consistency for any `λ > 0`;
- Sun et al.'s rules are `γ(λ)`-robust for every forecast and `η(λ)`-consistent when the forecast is exact, with `η·γ = θ` for 1-max-search (the Pareto lower bound, met with equality), and come within 1% of both bounds on adversarial grids;
- at `λ = 1` and `λ = 0` they reduce exactly to the Week 1 rules (`√(LU)` / one-way threshold, and follow-the-forecast);
- brittleness (Elenter et al. 2024): forecast the top of the range (`P = U`) and the one-way rule scores `≤ η` when the peak hits it; miss it by 0.01% and it drops to about `γ`. At forecasts inside the range our rule is not brittle (see `docs/WRITEUP.md`, Section 4);
- PROFILE respects every feasible random profile on every path; a flat profile is feasible exactly from `α*` (El-Yaniv et al.'s optimal ratio); shrinking the smallest feasible profile by 0.1% makes it infeasible;
- ADA-PO is `r`-robust, meets the Pareto consistency bound, comes within 2% of both, and earns at least as much as Sun et al. at the first price above the forecast (dominance, Theorem 5.1);
- our `√(LU)` and `α*` match El-Yaniv et al.'s Table 1 and Eq. 29, and a reference copy of their own threat-based one-way rule (written in the tests from their Eqs. 8 and 10) spends `1/k` a day on their worst-case sequence (Lemma 7) and shares the `α*` bound with ours;
- no algorithm looks ahead, and each one always sells exactly one unit;
- portfolio rule RAM (Zhang, Zhao & Zomaya 2025): with **any** ranking forecast, random, backwards or perfect, its wealth never falls below the geometric mean of the assets' own growth; with the perfect ranking it earns at least `1/m` of the best possible wealth (`m` assets), with the paper's exact formula for that wealth; both floors are reached on hand-built worst cases, and a brute force over every ranking of a small market agrees; our trust dial is exactly the mix of its two parts and keeps both floors, scaled; the forecasters never look ahead, and the ML ranking finds a planted signal;
- the 2026 rules (Zhang, Zhao & Zomaya 2026), one test per result: the safe set is exactly the one-period floor (Lemma 3.1) and forces equal weights at σ = 1 (Corollary 3.2); `safe_argmax` is optimal, matches the paper's closed form and ignores scale and shift of the forecast (Lemmas A.5, A.6); MOP never ends a day below the geometric mean for any forecast, meets the consistency bound, and with a perfect forecast beats RAM, buy-and-hold, rebalancing, our dial and random safe policies (Theorem 3.4, Remark 3.5); the smoothness bound (Lemma 3.6); POP stays above the geometric mean after fees on every day (Lemma A.13), equals MOP with no fees, and each day takes the best safe trade (checked against a brute-force grid and, when installed, an independent conic solver); the paper's own worked example, the split-trade lemma (A.15) and the impossibility construction (Theorem 4.2). We also found that with two assets MOP and RAM always coincide, which the paper's tables show but do not state.

Run a heavier search with `pytest --hypothesis-profile=ci-heavy`.

## Package layout

| Module | What it does |
|---|---|
| `trustdial.instances` | `Instance` (prices + `[L, U]`), `rolling_windows` (cut a series into instances; bounds from the window itself or from trailing history), `inject_crash` (end-of-window crash stress test), synthetic `gbm_path` and adversarial `rise_then_crash` paths |
| `trustdial.core` | `OnlineAlgorithm` interface (`reset`, then `step(price)` one price at a time) and `run`, which enforces the online model: no overselling, forced sale of leftovers at the last price |
| `trustdial.algorithms` | `ReservationPrice` (El-Yaniv `√(LU)`, ratio ≤ `√θ`), `OneWayThreshold` (sell gradually along `φ(w) = L + (α*−1)L·e^{α* w}`, ratio ≤ `α*`), `FollowForecast` (sell at the predicted max: 1-consistent but `θ`-robust and brittle), `LinearBlendReservation` (`λ√(LU) + (1−λ)P`, Sun et al. Prop. 3.1), `TWAP` |
| `trustdial.sun2021` | `SunMaxSearch(lam)` (reservation price of Eq. 6) and `SunOneWay(lam)` (threshold of Eqs. 8–10). `lam = 0` trusts the forecast fully, `lam = 1` ignores it; both are `η(λ)`-consistent and `γ(λ)`-robust, on the Pareto frontier |
| `trustdial.thresholds` | Piecewise threshold functions `φ(w)` (exponential and flat pieces, jumps allowed) and the generic threshold algorithm (OTA, Sun et al. Algorithm 1) |
| `trustdial.angelopoulos2024` | `Profile` (a step function "if the peak lands here, my ratio must be ≤ t"), `profile_threshold` / `is_feasible` (Algorithm 1, PROFILE: decides feasibility in O(l) and builds the selling curve), `tolerance_profile` (the paper's ±10% profile), `ProfileAlgorithm`, and `AdaPO(r)` (Algorithm 2: adaptive Pareto-optimal) |
| `trustdial.bounds` | Closed-form ratios from the papers: `√θ` (1-max-search), `α* = 1 + W((θ−1)/e)` (one-way trading), the naive linear-blend robustness, and the Pareto lower bound `θ/γ` |
| `trustdial.data` | Binance public data: `download_klines` (monthly zips with SHA-256 checksum checks, into a local git-ignored folder), `load_klines` (handles millisecond and post-2025 microsecond timestamps, headers, duplicates), and the `trustdial-fetch` command |
| `trustdial.benchmark` | `run_benchmark` (every rule × forecaster × crash level on the same weeks, ratio = best price / revenue, checks each proven bound on weeks inside `[L, U]`), `default_rules` (all rules, with PROFILE and ADA-PO matched to Sun et al.'s robustness at the same λ), `summarize` (mean ratio, mean share of the best price, 95th percentile, worst) |
| `trustdial.lambda_selection` | Ways to set the trust dial λ week by week from past weeks only: `fixed`, `follow_the_leader`, `hedge` (multiplicative weights; the coin is split across λ settings, which `Split` runs exactly), and `best_in_hindsight` as the yardstick, with `regret` and the Hedge regret bound |
| `docs/demo/` | The interactive demo: `index.html` (page), `demo.py` (Python side, tested in `tests/test_demo.py`) and a copy of the package made by `examples/build_demo.py` |
| `site/` | The website: static pages, shared style and charts in `site/assets/`, and data in `site/data/` written by `examples/build_site.py` and tested in `tests/test_site.py` |
| `trustdial.portfolio` | Online portfolio selection with ranking forecasts: `ram` (Zhang, Zhao & Zomaya 2025, Algorithm 1), comparison rules `buy_and_hold`, `constant_rebalanced`, best asset and best switching in hindsight, the two proven floors, and forecasters `perfect_rankings`, `adversarial_rankings`, `noisy_rankings` (the paper's `D_p`); for real data `relatives_from_closes`, `momentum_rankings`, `gbm_rankings` (walk-forward ML ranking), `ranking_accuracy`; and `trust_split`, our own dial that keeps a share in buy-and-hold (not from the paper) |
| `trustdial.portfolio_frontier` | The 2026 paper's optimal safe rules: `mop_gm` (Algorithm 1: each period the portfolio the forecast likes best among those that keep wealth above the geometric mean for any forecast), `pop_gm` (Algorithm 2: the same, planning for trading fees), the safe set and its closed-form optimiser (`in_safe_set`, `safe_argmax`, Lemma A.5), `consistency_lower_bound` (Theorem 3.4), and `with_costs` (the paper's fee model, charged after the fact on any run) |
| `trustdial.predictors` | Forecasts of the window maximum that only use past prices: `LastWindowMax` (Sun et al.'s prediction), `GBMPeakForecaster` (gradient-boosted trees on volatility, range and momentum features; optional quantile loss), `walk_forward_forecasts` (retrains on finished windows only) and `forecast_errors` |

## Roadmap

| Week | Work |
|---|---|
| 1 ✅ | Instance engine, El-Yaniv reservation price `√(LU)` and one-way threshold, follow-the-forecast, linear-blend and TWAP baselines, adversarial property tests |
| 2 ✅ | Sun et al. (2021) Pareto-optimal λ-threshold rules for 1-max-search and one-way trading |
| 3 ✅ | PROFILE and ADA-PO (Elenter et al. 2024) |
| 4 ✅ | Binance data loader and ML predictors (last-period max, then gradient-boosted models) |
| 5a ✅ | Benchmark on real BTC and ETH weeks (below) |
| 5b ✅ | λ-selection study (below) |
| 5c ✅ | Write-up with figures: [docs/WRITEUP.md](docs/WRITEUP.md) |
| 5d ✅ | Interactive demo in the browser (below) |
| 6 ✅ | 1,000 random seeds and seven markets beyond crypto (below) |
| P-A ✅ | Portfolio stretch, part A: RAM and its two guarantees (`examples/portfolio_a_demo.py`) |
| P-B ✅ | RAM on a daily basket of 8 Binance coins with an ML ranking forecaster, and our trust dial (above) |
| P-C ✅ | The 2026 paper's optimal rules MOP and POP, with and without fees (below) |

## Results: real weeks, 2021–2025 (Week 5a)

Binance BTCUSDT and ETHUSDT, 5-minute closes, January 2021 to November 2025: 243 weekly windows per asset. `[L, U]` comes from the previous 4 weeks, widened by 10%, so it is known in advance but can be broken. The table uses only weeks that stayed inside their range (221 BTC and 201 ETH weeks with no crash), because the proven bounds only hold there. The forecast is the GBM quantile model (q = 0.3) from Week 4. "30% crash" means each week, with probability 0.3, its last 10% of prices drop to `L`. This is our harsher version of the stress test of Sun et al. (2021), who drop only the last price; their exact version gives nearly the same table (see below). Each cell is mean / 95th percentile / worst competitive ratio (1.000 = sold at the week's best price; lower is better).

| Rule | BTC no crash | BTC 30% crash | ETH no crash | ETH 30% crash |
|---|---|---|---|---|
| twap | 1.049 / 1.091 / 1.163 | 1.054 / 1.102 / 1.163 | 1.062 / 1.120 / 1.245 | 1.069 / 1.137 / 1.245 |
| one-way-threshold | 1.048 / 1.102 / 1.134 | 1.077 / 1.179 / 1.357 | 1.059 / 1.121 / 1.195 | 1.097 / 1.233 / 1.456 |
| reservation-sqrt(LU) | 1.048 / 1.127 / 1.198 | 1.064 / 1.192 / 1.440 | 1.056 / 1.146 / 1.304 | 1.077 / 1.268 / 1.576 |
| follow-forecast | 1.047 / 1.122 / 1.288 | 1.070 / 1.281 / 1.614 | 1.058 / 1.155 / 1.514 | 1.090 / 1.375 / 1.898 |
| sun-one-way(lam=0.25) | 1.048 / 1.123 / 1.289 | 1.070 / 1.281 / 1.614 | 1.056 / 1.155 / 1.514 | 1.083 / 1.316 / 1.898 |
| sun-one-way(lam=0.75) | 1.050 / 1.120 / 1.232 | 1.055 / 1.122 / 1.232 | 1.062 / 1.139 / 1.255 | 1.075 / 1.185 / 1.391 |
| sun-max-search(lam=0.5) | 1.046 / 1.122 / 1.289 | 1.048 / 1.124 / 1.289 | 1.062 / 1.152 / 1.225 | 1.067 / 1.187 / 1.363 |
| profile(lam=0.5) | 1.049 / 1.100 / 1.273 | 1.064 / 1.114 / 1.273 | 1.060 / 1.117 / 1.229 | 1.075 / 1.142 / 1.229 |
| ada-po(lam=0.5) | 1.047 / 1.122 / 1.283 | 1.068 / 1.276 / 1.515 | 1.057 / 1.155 / 1.441 | 1.086 / 1.339 / 1.702 |

What it shows:

- **No proven bound was broken** on any in-range week (0 violations across all 252 summary rows).
- **Without crashes, every rule averages 4–6% below the week's best price, and the rules differ from each other by under 2%.** The trailing range is narrow (median θ = U/L of 1.51 for BTC and 1.62 for ETH), so a forecast has little room to help.
- **Crashes separate the rules.** Rules that trust the forecast most (follow-forecast, Sun et al. with λ = 0.25, ADA-PO) have the worst tails: up to 1.61 on BTC and 1.90 on ETH. PROFILE keeps the smallest worst case of the forecast-using rules (1.27 BTC, 1.23 ETH), as Elenter et al. (2024) predict.
- **TWAP (sell evenly) is a strong simple baseline** on these mild weeks: under crashes it has the lowest worst case on BTC (1.16) and is close to PROFILE on ETH (1.25 vs 1.23). This is reported as measured.

Full numbers for every rule, forecaster (last-week max, GBM, GBM q0.3) and crash level (0, 10%, 30%) are in [`results/benchmark_summary.csv`](results/benchmark_summary.csv). With Sun et al.'s exact test (only the last price drops, crash chance 0, 15%, 30% or 45%), the 30% column changes by at most 0.007 in any mean and 0.005 in any worst case (TWAP on ETH, 1.306 against 1.301), and there are still no bound violations. At 45%, follow-the-forecast's worst week reaches 2.13 on ETH, while PROFILE stays at 1.40 on BTC and 1.56 on ETH. Those numbers are in [`results/benchmark_summary_sun_crash.csv`](results/benchmark_summary_sun_crash.csv) (`--crash-tail 0 --crash 0 0.15 0.3 0.45`). To reproduce them (about 10 minutes):

```bash
pip install -e ".[ml]"
python examples/week5_benchmark.py --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11 --out results
```

## Results: choosing λ (Week 5b)

Every forecast-using rule has a trust dial λ (0 = trust the forecast, 1 = ignore it). The best setting depends on how good the forecasts turn out to be, which is only known afterwards. We ran Sun et al.'s one-way rule, PROFILE and ADA-PO at λ = 0, 0.1, …, 1 on the same 243 weeks per asset as Week 5a (now all weeks, including those that broke their trailing range), in time order, and compared ways of setting λ each week using past weeks only:

- **fixed**: one λ for every week.
- **follow-the-leader**: use the λ with the best mean share of the best price so far.
- **hedge**: multiplicative weights over the 11 settings. The coin is *split* across the settings by their weights. Because revenue is linear in the amount sold, this split is itself a valid selling rule, and its ratio is never worse than the weighted average of its parts' ratios (so it keeps their worst-case guarantees). It uses the standard rate η = √(8 ln K / T).
- **best in hindsight**: the single λ with the best mean share of the best price over all weeks. Not usable in practice, it is the yardstick. **Regret** is how far a method falls behind it: divided by the number of weeks, it is the gap between their mean shares.

Sun et al. one-way rule with the GBM q0.3 forecast; each cell is mean / worst ratio:

| How λ is chosen | BTC no crash | BTC 30% crash | ETH no crash | ETH 30% crash |
|---|---|---|---|---|
| fixed lam=0 | 1.056 / 1.421 | 1.078 / 1.614 | 1.076 / 1.561 | 1.102 / 1.898 |
| fixed lam=0.5 | 1.059 / 1.421 | 1.070 / 1.440 | 1.078 / 1.561 | 1.096 / 1.695 |
| fixed lam=1 | 1.056 / 1.342 | 1.083 / 1.357 | 1.078 / 1.561 | 1.109 / 1.561 |
| follow-the-leader | 1.060 / 1.421 | 1.060 / 1.278 | 1.079 / 1.561 | 1.091 / 1.561 |
| hedge | 1.057 / 1.304 | 1.070 / 1.331 | 1.077 / 1.561 | 1.093 / 1.561 |
| best-in-hindsight | 1.056 / 1.421 | 1.060 / 1.256 | 1.075 / 1.561 | 1.088 / 1.561 |

What it shows:

- **No single λ is right.** The best λ in hindsight ranges from 0 to 1 across assets, forecasters, crash levels and rules.
- **Trusting the forecast fully (λ = 0) is the risky choice** for Sun et al.'s rule and ADA-PO: it has their worst tail whenever crashes happen (up to 1.90 on ETH). PROFILE barely depends on λ.
- **Hedge is the safest learned choice.** It stays close to a balanced λ (average weighted λ between 0.47 and 0.56 in every setting), and its worst week was never worse than the worst of the three fixed settings in any of the 36 settings, and is often among the best (1.30 on BTC with no crash vs 1.42 for λ = 0 and 0.5). Its regret stayed far inside its bound: at most 2.06 against 17.07 in total over the 243 weeks, which is 0.85% against 7.0% of the best price per week. The bound is loose because weekly differences between λ settings are tiny.
- **Follow-the-leader chases noise.** It can match the yardstick under crashes, but on BTC with no crash it has the worst mean of all methods in 5 of the 6 rule and forecaster pairs.
- **PROFILE barely depends on λ:** λ = 0, 0.5 and the best λ give the same mean to three decimals in most settings. Its ±10% profile shape matters more than the robustness level.
- The ETH worst case of 1.561 for every method comes from a week that broke its trailing `[L, U]` range, where no guarantee applies.

All settings (3 rules × 2 forecasters × 3 crash levels × 2 assets) are in [`results/lambda_study.csv`](results/lambda_study.csv). To reproduce them (about 10 minutes):

```bash
python examples/week5b_lambda.py --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11 --out results
```

## Results: 1,000 random seeds and markets beyond crypto (Week 6)

The benchmark's one random choice is which weeks crash. We redrew it with 1,000 seeds, and ran the same rules, untouched, on seven more markets: gold, the euro and seven large US companies (one-week sales, 5-minute prices, Binance Vision), and crude oil, natural gas, the British pound and the Japanese yen (one-month sales, daily prices, US government data). Each cell is the share of the best price in a bad 1-in-20 sale / on average, with a 30% chance of a crash, the GBM q0.3 forecast, λ = 0.5 and windows inside their range; it is the median over the seeds.

| Market | Windows | follow-forecast | PROFILE | TWAP |
|---|---|---|---|---|
| Bitcoin | 221 | 77.2% / 93.5% | 89.5% / 94.0% | 90.7% / 94.9% |
| Ethereum | 201 | 71.7% / 92.4% | 87.5% / 93.1% | 88.2% / 93.7% |
| Gold | 242 | 88.0% / 97.2% | 92.5% / 96.7% | 95.9% / 98.0% |
| Euro | 243 | 89.0% / 97.9% | 93.0% / 97.3% | 97.4% / 98.7% |
| US companies | 157 | 81.5% / 94.5% | 90.6% / 95.2% | 92.5% / 96.0% |
| Crude oil | 380 | 74.7% / 92.8% | 87.6% / 93.5% | 88.5% / 93.8% |
| Natural gas | 259 | 65.8% / 89.4% | 75.0% / 90.8% | 79.8% / 90.1% |
| British pound | 653 | 88.1% / 97.2% | 92.6% / 96.8% | 96.2% / 98.1% |
| Japanese yen | 649 | 87.7% / 97.0% | 92.6% / 96.7% | 95.7% / 97.9% |
| Bitcoin (daily) | 98 | 62.0% / 90.2% | 85.4% / 92.1% | 87.2% / 92.7% |

- **No proven bound was broken** in any market, crashed or not.
- **The tail result is not luck.** With a 30% crash chance PROFILE's bad 1-in-20 sale beat follow-the-forecast's in all 1,000 seeds, in every market, with both forecasts tested. With a 10% chance it did not: for gold, the euro and the pound it won in only about a third of the seeds with this forecast.
- **On average the safety net can cost a little.** For gold, the euro, the pound and the yen, follow-the-forecast had the higher average.
- **Selling evenly is still hard to beat.** TWAP's bad 1-in-20 sale beat PROFILE's in every market, and its average did everywhere but natural gas.
- The forecaster's own seed changes nothing (`--check-forecast-seed`): this model has no random step at this data size.

Limits: the US companies are futures that follow the share price and only began in 2026 (157 weeks, which often move together); gold is a gold-backed token; the monthly windows have 21 prices, so their crash is the last 2 days. Every line, with 95% ranges over the seeds: [`results/markets_seeds_summary.csv`](results/markets_seeds_summary.csv). To reproduce (about 5 minutes):

```bash
python examples/week6_markets_seeds.py
```

## Results: portfolios on real coins (portfolio part B)

RAM (Zhang, Zhao & Zomaya 2025) on a daily basket of 8 Binance coins, 2021–2025, one calendar year at a time, with an ML ranking (gradient-boosted trees, past days only) and a 7-day momentum ranking. Full table: [results/portfolio_b_table.md](results/portfolio_b_table.md).

- The proven safety floor held in every year (0 violations).
- Neither forecast ranked the coins better than chance (rank correlation between −0.04 and +0.05), so RAM stayed close to its floor and beat simply rebalancing to equal weights in only 2 of 5 years (1 after fees). The one strong year (2024: 2.76 against 2.22) came with almost no measured skill.
- With the ML ranking RAM trades 11–18% of wealth a day; a 0.1% fee on each sale and each purchase cost 7–13% of wealth per year (corrected in part C: the first version charged one side of each trade only and said 3.5–6.5%).
- Our trust dial (part of the money in buy-and-hold) moves smoothly between the two, as its tests prove; it can't add skill the forecast doesn't have.

The authors' code gives the same RAM wealth as ours on this coin data too (checked outside the repo).

## Results: the 2026 paper's optimal rules (portfolio part C)

MOP (the best safe use of a forecast) and POP (the same, planning for fees) from Zhang, Zhao & Zomaya 2026, on the same 8 coins and days as part B. Full table: [results/portfolio_c_table.md](results/portfolio_c_table.md).

- Every guarantee held on real data (0 violations): no rule ended a day below the geometric mean (POP after fees), and MOP with a perfect forecast was above the paper's consistency bound every year.
- We reproduce the paper's NYSE numbers for RAM and MOP exactly, with and without fees. Our POP earns more than the paper's in all four checks (3.6 to 40 times); it takes the best safe trade exactly each day, checked against an independent solver. The paper doesn't say how it solved this step.
- With a perfect forecast MOP beats RAM every year, as proven. With fees, planning for them was not always better: perfect-forecast POP ended below MOP with fees charged afterwards, which Theorem 4.2 allows.
- With the ML forecast, POP traded less than MOP (5–13% of wealth a day against 10–19%) and beat it after fees every year, but still lost to equal-weight rebalancing every year: the forecasts have no skill (part B).

To reproduce (each script takes about 30 minutes; the NYSE check needs `NYSE(O).txt` from the authors' repository):

```bash
python examples/portfolio_c_benchmark.py --out results
python examples/portfolio_c_nyse_check.py --nyse "path/to/NYSE(O).txt"
```

## Interactive demo (Week 5d)

![The demo](docs/demo/screenshot.png)

`docs/demo/` is a single web page: drag the forecast, the true peak and the trust dial λ, and see each rule's selling curve, what it sells along the price path, its ratio, and its worst-case ratio for every possible peak. It runs the library's real Python code in the browser with [Pyodide](https://pyodide.org), so the demo cannot drift from the library. `examples/build_demo.py` copies the package next to the page, and `tests/test_demo.py` fails if the copy differs from `src/trustdial/`.

To run it locally:

```bash
python examples/build_demo.py        # after changing the library
cd docs/demo && python -m http.server 8000
# open http://localhost:8000
```

It loads Pyodide and numpy (about 25 MB, once) from the jsDelivr CDN. To host it, turn on GitHub Pages for the `docs/` folder; the page is then at `/demo/`. GitHub Pages for a private repository needs a paid GitHub plan.

## Website

`site/` is a small static website that explains the project to non-specialists: a Home page with an interactive example, a Playground that runs every selling rule in the browser (with Pyodide) on worst-case, random, simulated and real Bitcoin and Ethereum weeks, a Results page with interactive charts of the BTC/ETH benchmark, the λ study and the portfolio rules on eight coins (with a small portfolio playground that runs RAM and MOP in the browser on simulated years), a Papers page with a card per paper: what it proved, what TrustDial built from it, and what our checks against the full paper found, and a Glossary page that explains every hard word in plain English (underlined words on every page show their meaning when pointed at or tapped, read from the glossary by `site/assets/terms.js`). It needs no server: every number it shows is either computed in the browser by the real package (the Playground) or stored in `site/data/`, which `examples/build_site.py`, `examples/calibrate_site_weeks.py`, `examples/extract_site_weeks.py`, `examples/build_results_data.py` and `examples/calibrate_site_portfolio.py` write. `tests/test_site.py`, `tests/test_site_playground.py`, `tests/test_site_results.py`, `tests/test_site_portfolio.py`, `tests/test_site_papers.py` and `tests/test_site_glossary.py` fail if those files are stale, a page links to a missing file, a claim on a page no longer matches the saved results, or the Playground breaks a proven bound.

```bash
python examples/build_site.py        # after changing the library or results/
cd site && python -m http.server 8000
# then open http://localhost:8000
```

To put it online, publish the `site/` folder as it is (for example with GitHub Pages through a GitHub Actions workflow, since Pages can serve a branch's root or `docs/` folder directly but not `site/`). The two playgrounds load Python (Pyodide 0.27.2 and numpy, about 30 MB, once) from the jsDelivr CDN. Pages for a private repository needs a paid GitHub plan.

## Data policy

Raw market data is **never committed** to this repository. Each user downloads it locally from [Binance public data](https://github.com/binance/binance-public-data) into `data/`, which is git-ignored:

```bash
pip install -e ".[ml]"
trustdial-fetch BTCUSDT 5m 2021-01 2025-12          # ~60 monthly zips, checksums verified
python examples/week4_forecasts.py --start 2021-01 --end 2025-12
```

Binance Vision provides this data under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) licence ([Binance Vision Dataset Terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf)): non-commercial use and sharing are allowed, with credit to Binance Vision, and shared derived work keeps the same licence. So the files here that are derived from it, the benchmark statistics in `results/` and the website's small extract of 20 real weeks per coin in `site/data/real_weeks/` and its coin statistics, credit Binance Vision and are shared under CC BY-NC-SA 4.0, not MIT. [`results/DATA_LICENSE.md`](results/DATA_LICENSE.md) lists them. TrustDial is not affiliated with Binance.

`examples/week6_markets_seeds.py` also downloads daily oil and natural gas prices (U.S. Energy Information Administration) and exchange rates (Federal Reserve H.10). These are US government data in the public domain, read from the copies at [github.com/datasets](https://github.com/datasets).

Prices use each 5-minute candle's close. Intrabar highs are not assumed reachable.

## Model limits (honest scope)

The model is stylised: no market impact or fees, any fraction can be sold instantly at the observed price, and `L`, `U` are assumed known. The guarantees are about a prediction of the **maximum price**, not general forecasts. When `[L, U]` is estimated from past data it can be violated; `Instance.range_violations()` reports this, and results are reported both ways.

## References

- R. El-Yaniv, A. Fiat, R. M. Karp, G. Turpin. *Optimal search and one-way trading online algorithms.* Algorithmica 30(1):101–139, 2001.
- B. Sun, R. Lee, M. Hajiesmaili, A. Wierman, D. H. K. Tsang. *Pareto-Optimal Learning-Augmented Algorithms for Online Conversion Problems.* NeurIPS 2021. [arXiv:2109.01556](https://arxiv.org/abs/2109.01556)
- A. Elenter, S. Angelopoulos, C. Dürr, Y. Lefki. *Overcoming Brittleness in Pareto-Optimal Learning Augmented Algorithms.* NeurIPS 2024. [arXiv:2408.04122](https://arxiv.org/abs/2408.04122)
- M. Mitzenmacher, S. Vassilvitskii. *Algorithms with Predictions.* 2020. [arXiv:2006.09123](https://arxiv.org/abs/2006.09123)
- Z. Zhang, T. Zhao, A. Y. Zomaya. *Online Portfolio Selection with ML Predictions.* NeurIPS 2025. [Proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/76981cb7a06b5ad53639f5bbe9924388-Abstract-Conference.html)
- Z. Zhang, T. Zhao, A. Y. Zomaya. *Learning-Augmented Online Portfolio Selection: Optimal Robustness-Consistency Tradeoffs.* NeurIPS 2026. [OpenReview](https://openreview.net/forum?id=fRxSvIiNAR)

This project **implements and benchmarks** these published algorithms; it does not claim to have invented them. As of December 2026 we found no code linked from either conversion paper's arXiv or NeurIPS page. The 2025 portfolio paper links its authors' code ([mroymd/OPML](https://github.com/mroymd/OPML), no licence, so nothing was copied); our `ram` was written from the paper and gives the same final wealth as theirs, to every printed digit, on the paper's six NYSE asset groups. It also reproduces the paper's Table 2 on all 12 stock groups: the floor GM and RAM with a perfect forecast match the printed values to their last digit (the paper cuts GM to two decimals and rounds RAM to two figures), and the Monte Carlo means and medians with noisy forecasts agree within Monte Carlo noise (`examples/portfolio_a_nyse_table2_check.py`, `results/ram2025_table2_check.csv`). Reading the paper in full also turned up one slip outside RAM itself: in its Lemma A.1 (a motivating example of partly trusting a forecast), the error rate at which growth stops is at least 1/2, not below 1/2 as stated; a test records this.

## Citing

If you use TrustDial, please cite it with the details in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button reads it), and cite the papers whose algorithms you use. Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## License

MIT
