# TrustDial: learning-augmented selling rules, tested against their proofs and on real crypto weeks

*A write-up of the TrustDial library and benchmark (December 2026). This project implements and benchmarks published algorithms; it does not claim to have invented them.*

## 1. The question

You must sell one unit of an asset within a fixed window (here: one week). Prices arrive one at a time, every sale is final, and whatever is left at the end is sold at the last price. Prices are assumed to stay in a known range `[L, U]`, and `θ = U / L` measures how wide that range is. A rule is scored by its **competitive ratio**: the best price of the window divided by the rule's revenue. 1 is perfect; lower is better. For one week, 1 divided by the ratio is the **share of the best price** the rule got.

Two averages appear below. The tables give the *mean ratio*: the average of the weekly ratios. Percentages "of the best price" give the *mean share*: the average of the weekly shares. They are close but not the same: 1 / (mean ratio) is never above the mean share (Jensen's inequality), because the mean ratio gives bad weeks more weight. The results files hold both (`mean` and `mean_share`).

A machine-learning model can forecast the window's highest price `P`. If the forecast is right, a rule that trusts it can sell near the top. If it is wrong, trusting it can be very costly. *Learning-augmented* rules try to have both:

- **consistency**: a ratio close to 1 when the forecast is right, and
- **robustness**: a proven worst-case ratio whatever the forecast says.

Most of these rules have a dial, which we call λ: at λ = 0 the rule trusts the forecast fully, at λ = 1 it ignores it.

We asked three questions:

1. Do implementations of the published rules actually meet their proven bounds, including on adversarial price paths?
2. On real Bitcoin and Ethereum weeks with real ML forecasts, how much do the forecasts help, and which rules hold up when the market crashes?
3. How should λ be set when the forecast's quality is only known afterwards?

## 2. What is implemented

| Rule | Source | What it does | Proven guarantee |
|---|---|---|---|
| Reservation price `√(LU)` | El-Yaniv et al. 2001 | Sell everything at the first price ≥ `√(LU)` | ratio ≤ `√θ` |
| One-way threshold | ratio: El-Yaniv et al. 2001; threshold form: Sun et al. 2020, 2021 | Sell gradually as the price sets new highs | ratio ≤ `α* = 1 + W((θ−1)/e)` |
| Follow the forecast | baseline | Sell everything when the price reaches `P` | 1 if `P` is exact, up to `θ` otherwise |
| TWAP | baseline | Sell the same amount every step | none |
| Sun et al. 1-max-search and one-way rules | Sun et al. 2021 | Thresholds that lean on `P` by an amount set by λ | `η(λ)`-consistent, `γ(λ)`-robust, on the Pareto frontier |
| PROFILE | Elenter et al. 2024, Alg. 1 | Builds a selling curve that keeps a chosen ratio for every possible peak (e.g. "≤ 2.42 if the peak is within ±10% of `P`, ≤ 4 otherwise"), or proves no such curve exists | the chosen profile |
| ADA-PO | Elenter et al. 2024, Alg. 2 | Pareto-optimal, and adapts once prices pass `P` | `r`-robust, Pareto-consistent |
| λ selection: fixed, follow-the-leader, Hedge | this project, using Freund & Schapire 1997 | Sets λ each week from past weeks only | Hedge: regret ≤ `√(T ln K / 2)` |

Neither core paper links public code (checked December 2026), so everything was implemented from the papers' equations. Two details that are not obvious from the papers:

- Sun et al.'s one-way threshold (their Eqs. 8–10) needs two equations solved numerically. We use bisection, with care where the paper's pieces meet: a rounding error there first made the rule fail to sell at `P = U`, which our heavy random tests caught.
- ADA-PO's second phase (Elenter et al., Alg. 2) solves a constraint `F(x) ≥ 0` that rises and then falls, not one that only rises. Solving it as if it only rose broke the robustness bound (ratio 7.25 against a promised 6.05); our tests caught this, and we search on the falling side.

## 3. Checking the proofs

Every guarantee in the table is tested with property-based tests (Hypothesis). These generate thousands of random and adversarial price paths and check, among other things, that:

- every rule stays within its proven worst case, and comes within 0.1–2% of it on the known worst-case paths (so the bounds are tight);
- at λ = 1 and λ = 0, Sun et al.'s rules reduce exactly to the classical rules and to follow-the-forecast;
- the "brittleness" that Elenter et al. describe is real when the forecast is the top of the range (`P = U`): with the peak exactly at the forecast, Sun et al.'s one-way rule scores at most `η`, and missing the peak by 0.01% drops it to about `γ`. At forecasts inside the range it is not brittle (Section 4);
- PROFILE meets every feasible profile on every path, and shrinking the smallest feasible profile by 0.1% makes it infeasible;
- Hedge's regret stays within its bound, splitting the coin across λ settings never does worse than the weighted average of its parts, and no rule ever looks ahead.

The full suite has over 350 tests, and it passes on Python 3.10, 3.12 and 3.13 in CI.

## 4. Revisiting the 2024 paper's comparison

Elenter et al. (2024, Section 6) compare PROFILE with a Pareto-optimal rule ("PO", which they cite as Sun et al.'s) on rates in [1, 100], with robustness 4 and a ±10% tolerance. Their worst-case paths rise from 1 to the peak in steps of 0.01 and then crash to 1. They report three things. At a forecast of 67.8 (their Figure 2b), PO's ratio equals the robustness level 4 when the peak is just below the forecast. Over 100 random forecasts and peaks within ±10% (Figure 2c), PROFILE is 20–50% better than PO when the peak is below the forecast, and 10–20% worse when it is above. And on average PROFILE is 22% better.

We reran both set-ups with our implementations, on the same paths, giving Sun et al.'s one-way rule the λ (0.996) that makes its robustness exactly 4. Its Pareto consistency is then c(4) = 2.669.

![Ratio vs where the peak lands](figures/fig1_profile_vs_pareto.png)

**Figure 1.** Competitive ratio (lower is better) against where the week's highest price lands, for PROFILE, Sun et al.'s Pareto-optimal one-way rule and ADA-PO. The set-up is Elenter et al. (2024), Section 6: rates in [1, 100], robustness 4, forecast 67.8 (vertical line). The grey band is ±10% around the forecast; the dotted step is PROFILE's promised profile (2.416 inside the band, 4 elsewhere). Each point is one worst-case path of 5,000 steps that rises to the peak and crashes to 1. Made by `examples/week5c_figures.py`.

What we measure:

- **PROFILE keeps its promise:** its worst ratio inside the band is 2.415.
- **Sun et al.'s rule is not brittle below the forecast.** For every peak from 0.9 to 1 times the forecast it scores 2.669, exactly c(4), not 4 (2.668 on Figure 1's coarser 5,000-step paths). Its worst ratio inside the band is 2.936, at the band's upper edge. This is no accident of our code: Sun et al.'s own proof (their Theorem 3.4, Case II) shows the rule's ratio is at most η for *every* path whose peak lies between a level M₁ and the forecast. So no peak just below the forecast can push it to the robustness level.
- **PROFILE's advantage is real but smaller than the paper reports:** 9.5% lower ratio just below the forecast (2.415 vs 2.669) and 17.7% lower at the band's upper edge (2.416 vs 2.936).
- **The paper's Figure 2c, rerun:** over 100 random forecasts and peaks (seed 0), PROFILE's relative improvement over Sun et al.'s rule, (PO − PROFILE) / PO, averages 14.0%, against 22% in the paper. With the peak below the forecast it ranges from −5.4% to +43.1% (43 cases), and above it from −3.9% to +30.4% (57 cases). So we do not see PROFILE losing 10–20% above the forecast. The paper does not define "relative improvement", so we used this definition. `examples/elenter2024_section6_check.py` reruns both checks.
- **ADA-PO is the rule that hits the robustness level (4.00) just below the forecast,** and it does best above it.
- Sun et al.'s rule *is* brittle at the edge of the range (forecast `P = U`), which our tests confirm. Theorem 3.1 of the 2024 paper says every Pareto-optimal rule is brittle; for Sun et al.'s rule we can confirm this only at that forecast.

So the paper's PO behaves differently from Sun et al.'s rule as published and as we implement it: Sun et al.'s rule is one of many Pareto-optimal rules, and the paper may have used another, or a different implementation. We report what we measure and have not been able to confirm this with the authors.

## 5. Real weeks: Bitcoin and Ethereum, 2021–2025

**Data.** Binance spot 5-minute candles for BTCUSDT and ETHUSDT, January 2021 to November 2025 (for BTC: 516,747 candles, 213 missing), from Binance's public data with SHA-256 checks. We use each candle's close. The raw data is never stored in the repository.

**Weeks and ranges.** The series is cut into consecutive weeks; the 243 per asset that have all three forecasts are used. `[L, U]` comes from the previous 4 weeks, widened by 10%. That is realistic, since it is known in advance, but it can be broken: 90% of BTC weeks and 83% of ETH weeks stayed inside their range. The guarantees only hold inside the range, so the tables use those weeks unless stated otherwise.

**Forecasts.** Three forecasts of each week's highest price, all made using past data only:

| Forecaster (BTC) | Mean abs. error | Median | Bias | Over-predicts |
|---|---|---|---|---|
| Last week's max (Sun et al.'s choice) | 4.80% | 3.50% | +0.05% | 49.8% of weeks |
| Gradient-boosted trees | 4.44% | 3.28% | +0.56% | 57.6% |
| Gradient-boosted trees, 0.3 quantile | 3.73% | 2.52% | −1.73% | 40.3% |

The gradient-boosted models use volatility, range and momentum features and are retrained every 4 weeks on finished weeks only. The 0.3-quantile model deliberately leans low, since over-predicting the peak is the costly mistake for a seller.

**Crash test.** Each week, with probability 0.3, its last 10% of prices drop to `L`. Every rule sees the same crashed weeks. This is a harsher version of Sun et al.'s test, in which only the last price drops to `L` (their Section 5, with crash chances 0, 0.15, 0.3 and 0.45). We reran the benchmark with their exact test as a check: at a 30% chance every mean moves by at most 0.007 and every worst case by at most 0.005 (TWAP on ETH, 1.306 against 1.301), with no bound violations. At 45%, the forecast-trusting rules' worst weeks grow (follow-the-forecast 1.66 on BTC and 2.13 on ETH) while PROFILE stays at 1.40 and 1.56. Results: `results/benchmark_summary_sun_crash.csv`.

![Mean vs worst ratio](figures/fig2_mean_vs_worst.png)

**Figure 2.** Mean against worst competitive ratio of each rule with 30% crashes, on the weeks that stayed inside their trailing range (221 BTC, 202 ETH). For Sun et al., PROFILE and ADA-PO, the line joins λ = 0.25 (open marker), 0.5 and 0.75. The forecast is the gradient-boosted 0.3-quantile model. On BTC, Sun et al. and ADA-PO at λ = 0.25 coincide with follow-the-forecast (1.070, 1.614). Made by `examples/week5c_figures.py`.

Mean / 95th percentile / worst ratio on in-range weeks (from `results/week5a_table.md`):

| Rule | BTC no crash | BTC 30% crash | ETH no crash | ETH 30% crash |
|---|---|---|---|---|
| TWAP | 1.049 / 1.091 / 1.163 | 1.054 / 1.102 / 1.163 | 1.062 / 1.120 / 1.245 | 1.069 / 1.137 / 1.245 |
| One-way threshold | 1.048 / 1.102 / 1.134 | 1.077 / 1.179 / 1.357 | 1.059 / 1.121 / 1.195 | 1.097 / 1.233 / 1.456 |
| Reservation price √(LU) | 1.048 / 1.127 / 1.198 | 1.064 / 1.192 / 1.440 | 1.056 / 1.146 / 1.304 | 1.077 / 1.268 / 1.576 |
| Follow the forecast | 1.047 / 1.122 / 1.288 | 1.070 / 1.281 / 1.614 | 1.058 / 1.155 / 1.514 | 1.090 / 1.375 / 1.898 |
| Sun et al. one-way, λ = 0.25 | 1.048 / 1.123 / 1.289 | 1.070 / 1.281 / 1.614 | 1.056 / 1.155 / 1.514 | 1.083 / 1.316 / 1.898 |
| Sun et al. one-way, λ = 0.75 | 1.050 / 1.120 / 1.232 | 1.055 / 1.122 / 1.232 | 1.062 / 1.139 / 1.255 | 1.075 / 1.185 / 1.391 |
| Sun et al. 1-max-search, λ = 0.5 | 1.046 / 1.122 / 1.289 | 1.048 / 1.124 / 1.289 | 1.062 / 1.152 / 1.225 | 1.067 / 1.187 / 1.363 |
| PROFILE, λ = 0.5 | 1.049 / 1.100 / 1.273 | 1.064 / 1.114 / 1.273 | 1.060 / 1.117 / 1.229 | 1.075 / 1.142 / 1.229 |
| ADA-PO, λ = 0.5 | 1.047 / 1.122 / 1.283 | 1.068 / 1.276 / 1.515 | 1.057 / 1.155 / 1.441 | 1.086 / 1.339 / 1.702 |

Findings:

1. **No proven bound was broken** on any in-range week.
2. **Without crashes, the forecasts barely matter.** Every rule averages 4–6% below the week's best price, and the rules are within 2% of each other. Real trailing ranges are narrow (median `θ` of 1.51 for BTC and 1.62 for ETH), while the theory's worst cases need wide ranges.
3. **Crashes separate the rules.** The rules that trust the forecast most have the worst bad weeks: up to 1.61 on BTC and 1.90 on ETH. Among forecast-using rules, PROFILE has the smallest worst case (1.27 on BTC, 1.23 on ETH), as Elenter et al. predict.
4. **Selling evenly (TWAP) is a strong baseline on mild weeks.** Under crashes it has the lowest worst case on BTC (1.16) and is close to PROFILE on ETH (1.25 vs 1.23). It has no guarantee, however, and its strength depends on weeks being mild.

## 6. Choosing λ

Sun et al.'s one-way rule, PROFILE and ADA-PO were run at λ = 0, 0.1, …, 1 on the same weeks, in time order and now including weeks that broke their range. We then compared ways of setting λ each week:

- **fixed:** one λ for every week;
- **follow-the-leader:** the λ with the best mean share of the best price so far;
- **Hedge:** multiplicative weights over the 11 settings, with the standard rate `η = √(8 ln K / T)`. The coin is *split* across the settings by their weights. Revenue is linear in the amount sold, so the split is itself a valid selling rule, and by Jensen's inequality its ratio is never worse than the weighted average of its parts' ratios. It therefore keeps their worst-case guarantees.
- **best in hindsight:** the single λ with the best mean share of the best price over all weeks, as a yardstick.

A method's **regret** is its total loss minus the total loss of the best single λ in hindsight. The loss of a week is the share of the best price that was missed (1 − revenue / best price). So regret divided by the number of weeks is exactly how far the method's mean share is below the best λ's. This is the usual definition for Hedge. Sun et al. (2021, Figure 3c–d) also judge their learned λ by average normalised profit and by regret against the best static λ.

Sun et al. (2021) also learn λ online in their experiment, but with a different method: the adversarial Lipschitz algorithm of Maillard & Munos (2010). The three methods above are our own choice and are not a rerun of theirs.

Sun et al.'s one-way rule with the gradient-boosted 0.3-quantile forecast, mean / worst ratio over all 243 weeks (from `results/week5b_table.md`):

| How λ is chosen | BTC no crash | BTC 30% crash | ETH no crash | ETH 30% crash |
|---|---|---|---|---|
| Fixed λ = 0 | 1.056 / 1.421 | 1.078 / 1.614 | 1.076 / 1.561 | 1.102 / 1.898 |
| Fixed λ = 0.5 | 1.059 / 1.421 | 1.070 / 1.440 | 1.078 / 1.561 | 1.096 / 1.695 |
| Fixed λ = 1 | 1.056 / 1.342 | 1.083 / 1.357 | 1.078 / 1.561 | 1.109 / 1.561 |
| Follow-the-leader | 1.060 / 1.421 | 1.060 / 1.278 | 1.079 / 1.561 | 1.091 / 1.561 |
| Hedge | 1.057 / 1.304 | 1.070 / 1.331 | 1.077 / 1.561 | 1.093 / 1.561 |
| Best in hindsight | 1.056 / 1.421 | 1.060 / 1.256 | 1.075 / 1.561 | 1.088 / 1.561 |

The yardstick is chosen by mean share, so another row can have a slightly lower mean *ratio*. This happens in 8 of the 36 settings, by at most 0.0011.

Findings:

1. **No single λ is right.** Across 36 settings (3 rules × 2 forecasters × 3 crash levels × 2 assets), the best λ in hindsight ranges from 0 to 1.
2. **Full trust (λ = 0) is the risky choice** for Sun et al.'s rule and ADA-PO: whenever crashes happen, it has their worst tail. PROFILE is the exception: on BTC its worst week is slightly worse at λ = 1 (1.342 to 1.357) than at λ = 0 (1.246 to 1.314).
3. **Hedge is the safest learned choice.** Its weighted λ stays between 0.47 and 0.56 on average in every setting, and its worst week was never worse than the worst of the three fixed settings in any of the 36. Its regret stayed far inside its bound: at most 2.06 against 17.07 in total over the 243 weeks, which is 0.85% against 7.0% of the best price per week. The bound is loose because the weekly differences between λ settings are tiny.
4. **Follow-the-leader chases noise.** Under crashes it can match the yardstick, but on BTC with no crash it has the worst mean of all methods in 5 of the 6 rule and forecaster pairs.
5. **PROFILE barely depends on λ.** Its ±10% profile shape matters more than its robustness level.
6. The ETH worst case of 1.561 for every method comes from a week that broke its trailing range, where no guarantee applies.

## 7. Limits

- **A stylised model.** No fees, market impact or slippage. Any fraction can be sold instantly at the 5-minute close, and intrabar highs are not assumed reachable.
- **Estimated ranges.** `[L, U]` is estimated from past weeks and was broken in 10% (BTC) and 17% (ETH) of weeks. The proven guarantees say nothing about those weeks.
- **Mild weeks.** With `θ` usually below 2, real weeks give the forecast little room to help. The theory's advantages show most in wide ranges and crashes, which we simulate rather than observe.
- **Two crash models and one seed.** Our main test drops the last 10% of a week's prices to `L`; Sun et al.'s drops only the last price. Both give nearly the same results here. Other crash shapes and seeds could change the ordering of close rules.
- **Two assets, one period.** BTC and ETH from 2021 to 2025, both spot markets on one exchange.
- **The Section 4 comparison** depends on which Pareto-optimal rule is compared. We used Sun et al.'s, which may not be the one the 2024 paper used.

## 8. Reproducing everything

```bash
pip install -e ".[test,ml]"
pytest -q                                              # over 350 tests
python examples/week4_forecasts.py --start 2021-01 --end 2025-11
python examples/week5_benchmark.py --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11 --out results
python examples/week5b_lambda.py   --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11 --out results
python examples/week5c_figures.py                      # Figures 1 and 2 (needs results/benchmark_rows.csv)
```

Data downloads go to `data/`, which git ignores. The benchmark and λ study take about 10 minutes each on a laptop-class CPU.

## References

- R. El-Yaniv, A. Fiat, R. M. Karp, G. Turpin. *Optimal search and one-way trading online algorithms.* Algorithmica 30(1):101–139, 2001.
- B. Sun, A. Zeynali, T. Li, M. Hajiesmaili, A. Wierman, D. H. K. Tsang. *Competitive algorithms for the online multiple knapsack problem with application to electric vehicle charging.* Proc. ACM Meas. Anal. Comput. Syst. 4(3), 2020.
- B. Sun, R. Lee, M. Hajiesmaili, A. Wierman, D. H. K. Tsang. *Pareto-Optimal Learning-Augmented Algorithms for Online Conversion Problems.* NeurIPS 2021. [arXiv:2109.01556](https://arxiv.org/abs/2109.01556)
- A. Elenter, S. Angelopoulos, C. Dürr, Y. Lefki. *Overcoming Brittleness in Pareto-Optimal Learning Augmented Algorithms.* NeurIPS 2024. [arXiv:2408.04122](https://arxiv.org/abs/2408.04122)
- Y. Freund, R. E. Schapire. *A decision-theoretic generalization of on-line learning and an application to boosting.* Journal of Computer and System Sciences, 1997.
- N. Cesa-Bianchi, G. Lugosi. *Prediction, Learning, and Games.* Cambridge University Press, 2006.
- M. Mitzenmacher, S. Vassilvitskii. *Algorithms with Predictions.* 2020. [arXiv:2006.09123](https://arxiv.org/abs/2006.09123)
