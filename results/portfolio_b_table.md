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

## After a 0.1% fee on every amount traded (rough)

| Rule | turnover/day (2021–25) | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| buy-and-hold | 0%–0% | 0.723 | 0.367 | 1.87 | 2.13 | 0.817 |
| rebalance-equal | 1%–1% | 0.753 | 0.386 | 1.9 | 2.22 | 0.838 |
| RAM + momentum-7 | 4%–6% | 0.694 | 0.43 | 1.96 | 2.28 | 0.81 |
| RAM + ML ranking | 11%–18% | 0.748 | 0.369 | 1.77 | 2.58 | 0.772 |
| dial lam=0.25: BAH + RAM(ML) | 8%–14% | 0.742 | 0.368 | 1.8 | 2.47 | 0.783 |
| dial lam=0.5: BAH + RAM(ML) | 5%–10% | 0.735 | 0.368 | 1.82 | 2.36 | 0.794 |
| dial lam=0.75: BAH + RAM(ML) | 3%–5% | 0.729 | 0.368 | 1.84 | 2.24 | 0.806 |
| RAM + perfect ranking (oracle) | 69%–77% | 7.22e+03 | 1.79e+04 | 7.50e+03 | 2.85e+05 | 3.14e+03 |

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
- **Fees matter.** The ML ranking makes RAM trade 11–18% of wealth per day. At 0.1% per trade this cost 3.5–6.5% of wealth per year (2021 is May–Dec only).
- **The trust dial does what the maths says, and no more.** It moves wealth, turnover and the floor smoothly between RAM and buy-and-hold. It cannot create skill the forecast doesn't have.
- **The gap a perfect forecast would open is huge** (thousands of times the starting money), which is why the paper's consistency result is about ranking quality: the value is all in the forecast.
