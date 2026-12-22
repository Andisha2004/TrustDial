# Portfolio part B: RAM on 8 Binance coins, daily, 2021–2025

Wealth at the end of each calendar year, starting from 1 (2021 starts on 2 May, after the ML model's 120-day warm-up; 2025 ends on 30 Nov). Coins: BTC, ETH, BNB, XRP, ADA, DOGE, LTC, LINK (USDT pairs). Made by `examples/portfolio_b_benchmark.py`; full numbers in `portfolio_b.csv`.

## Without fees (as in the paper)

| Rule | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| geometric-mean floor | 0.676 | 0.353 | 1.77 | 1.98 | 0.775 |
| buy-and-hold | 0.723 | 0.367 | 1.87 | 2.13 | 0.817 |
| rebalance-equal | 0.755 | 0.387 | 1.91 | 2.22 | 0.84 |
| best coin (hindsight) | 1.25 | 0.482 | 2.68 | 3.53 | 1.25 |
| RAM + random ranking (median) | 0.743 | 0.381 | 1.89 | 2.19 | 0.835 |
| RAM + momentum-7 | 0.702 | 0.439 | 1.99 | 2.32 | 0.82 |
| RAM + ML ranking | 0.779 | 0.386 | 1.84 | 2.76 | 0.8 |
| dial lam=0.25: BAH + RAM(ML) | 0.765 | 0.381 | 1.85 | 2.6 | 0.805 |
| dial lam=0.5: BAH + RAM(ML) | 0.751 | 0.377 | 1.86 | 2.44 | 0.809 |
| dial lam=0.75: BAH + RAM(ML) | 0.737 | 0.372 | 1.86 | 2.29 | 0.813 |
| RAM + perfect ranking (oracle) | 8.70e+03 | 2.34e+04 | 9.63e+03 | 3.71e+05 | 4.02e+03 |
| OPT: best coin each day | 6.95e+04 | 1.87e+05 | 7.69e+04 | 2.96e+06 | 3.20e+04 |

## After a 0.1% fee on each sale and each purchase

Corrected in part C. The first version of this table charged the fee on one side of each trade only, which halved the fee cost; it now uses the 2026 paper's cost model (`trustdial.portfolio_frontier.with_costs`), where moving a share `t` of wealth from one coin to another costs `0.2% × t`. The first purchase is free, as in the paper.

| Rule | turnover/day (2021–25) | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| buy-and-hold | 0%–0% | 0.723 | 0.367 | 1.87 | 2.13 | 0.817 |
| rebalance-equal | 1%–1% | 0.752 | 0.385 | 1.9 | 2.21 | 0.836 |
| RAM + momentum-7 | 4%–6% | 0.687 | 0.42 | 1.93 | 2.23 | 0.8 |
| RAM + ML ranking | 11%–18% | 0.717 | 0.352 | 1.71 | 2.41 | 0.745 |
| dial lam=0.25: BAH + RAM(ML) | 8%–14% | 0.719 | 0.355 | 1.75 | 2.34 | 0.762 |
| dial lam=0.5: BAH + RAM(ML) | 5%–10% | 0.72 | 0.359 | 1.79 | 2.28 | 0.78 |
| dial lam=0.75: BAH + RAM(ML) | 3%–5% | 0.721 | 0.363 | 1.83 | 2.2 | 0.798 |
| RAM + perfect ranking (oracle) | 69%–77% | 6.00e+03 | 1.37e+04 | 5.84e+03 | 2.18e+05 | 2.46e+03 |

## How good were the rankings?

Chance level for the top pick is 1 in 8 (12.5%); a rank correlation of 0 means no skill.

| Forecaster | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| ML (gradient-boosted trees): top pick right | 11.9% | 13.7% | 13.4% | 16.9% | 11.1% |
| ML (gradient-boosted trees): rank correlation | +0.040 | +0.022 | -0.013 | +0.045 | -0.033 |
| 7-day momentum: top pick right | 15.2% | 20.8% | 20.3% | 19.7% | 15.9% |
| 7-day momentum: rank correlation | -0.021 | +0.018 | -0.023 | -0.025 | -0.037 |

## What this shows

- **The safety floor held on real data:** 0 violations, in all 5 years, for every rule that has a floor, including the worst of 200 random rankings per year.
- **The forecasts had almost no skill.** Neither forecaster ordered the coins better than chance: rank correlations stayed between −0.04 and +0.05. The ML model's top pick was right 11–17% of the time, against 12.5% by chance. Momentum's top pick was right more often (15–21%), but its overall order was slightly *backwards*, likely because it favours the most volatile coins, which land at either end of the ranking.
- **So RAM mostly behaved like it does with a random forecast:** close to the floor. Without fees it beat simply rebalancing to equal weights in only 2 of 5 years (2021 narrowly, 2024), and after fees only in 2024. Rebalancing to equal weights beat buy-and-hold in every year.
- **2024 is the exception.** RAM with the ML ranking ended at 2.76 against 2.22 for equal rebalancing, but the model's ranking skill that year was barely above zero (+0.045), so one good year is not evidence of a working forecaster.
- **Fees matter.** The ML ranking makes RAM trade 11–18% of wealth per day. At 0.1% on each sale and each purchase this cost 7–13% of wealth per year (2021 is May–Dec only). After fees, RAM with the ML ranking is below buy-and-hold in 4 of 5 years. (The first version of this table said 3.5–6.5%, because it charged only one side of each trade.)
- **The trust dial does what the maths says, and no more.** It moves wealth, turnover and the floor smoothly between RAM and buy-and-hold. It cannot create skill the forecast doesn't have.
- **The gap a perfect forecast would open is huge** (thousands of times the starting money), which is why the paper's consistency result is about ranking quality: the value is all in the forecast.
