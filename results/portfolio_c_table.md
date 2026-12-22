# Portfolio part C: the 2026 paper's optimal rules on 8 Binance coins, daily, 2021–2025

Rules from Zhang, Zhao & Zomaya, *Learning-Augmented Online Portfolio Selection: Optimal Robustness-Consistency Tradeoffs* (NeurIPS 2026), implemented in `trustdial.portfolio_frontier`:

- **MOP** (Algorithm 1): each day, the portfolio the forecast likes best among those that keep wealth at or above the geometric mean of the coins (GM) whatever happens. The paper proves no safe rule can beat it on every path.
- **POP** (Algorithm 2): the same, but it plans for trading fees: it only trades when the forecast gain is worth the fee, and stays above GM *after* fees.

Same coins, days and forecasts as part B (BTC, ETH, BNB, XRP, ADA, DOGE, LTC, LINK; USDT pairs). Wealth at the end of each calendar year, starting from 1 (2021 starts on 2 May after the ML model's 120-day warm-up; 2025 ends on 30 Nov). The forecast given to MOP and POP is the predicted price ratio for the next day: exp of the ML model's (gradient-boosted trees) predicted log return, or of the mean log return of the past 7 days (momentum-7). "Perfect" uses the true next-day ratios (an oracle, to show the ceiling). Made by `examples/portfolio_c_benchmark.py`; full numbers in `portfolio_c.csv`.

## Without fees (as in the paper's Tables 4 and 5)

| Rule | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| geometric-mean floor (GM) | 0.676 | 0.353 | 1.77 | 1.98 | 0.775 |
| buy-and-hold | 0.723 | 0.367 | 1.87 | 2.13 | 0.817 |
| rebalance-equal | 0.755 | 0.387 | 1.91 | 2.22 | 0.84 |
| RAM + ML | 0.779 | 0.386 | 1.84 | 2.76 | 0.8 |
| MOP + ML | 0.77 | 0.398 | 1.83 | 2.39 | 0.788 |
| MOP + momentum-7 | 0.692 | 0.443 | 2.02 | 2.28 | 0.82 |
| MOP + random forecast (median) | 0.741 | 0.384 | 1.9 | 2.16 | 0.824 |
| MOP + random forecast (worst of 50) | 0.687 | 0.358 | 1.81 | 2.01 | 0.79 |
| RAM + perfect (oracle) | 8.70e+03 | 2.34e+04 | 9.63e+03 | 3.71e+05 | 4.02e+03 |
| MOP + perfect (oracle) | 1.29e+04 | 3.18e+04 | 1.46e+04 | 5.45e+05 | 6.22e+03 |
| bound for MOP + perfect (Theorem 3.4) | 8.69e+03 | 2.34e+04 | 9.62e+03 | 3.70e+05 | 4.00e+03 |
| OPT: best coin each day | 6.95e+04 | 1.87e+05 | 7.69e+04 | 2.96e+06 | 3.20e+04 |

## After a 0.1% fee on each sale and each purchase

For RAM, MOP, buy-and-hold and rebalancing the fee is charged after the fact on what they traded (the paper does the same for rules that ignore fees). POP's numbers are already after fees, since it plans for them.

| Rule | turnover/day | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| buy-and-hold | 0%–0% | 0.723 | 0.367 | 1.87 | 2.13 | 0.817 |
| rebalance-equal | 1%–1% | 0.752 | 0.385 | 1.9 | 2.21 | 0.836 |
| RAM + ML | 11%–18% | 0.717 | 0.352 | 1.71 | 2.41 | 0.745 |
| MOP + ML | 10%–19% | 0.703 | 0.359 | 1.7 | 2.12 | 0.738 |
| MOP + momentum-7 | 3%–6% | 0.678 | 0.425 | 1.97 | 2.19 | 0.801 |
| POP + ML (plans for fees) | 5%–13% | 0.725 | 0.37 | 1.79 | 2.13 | 0.779 |
| RAM + perfect (oracle) | 69%–77% | 6.00e+03 | 1.37e+04 | 5.84e+03 | 2.18e+05 | 2.46e+03 |
| MOP + perfect (oracle) | 70%–78% | 8.81e+03 | 1.84e+04 | 8.77e+03 | 3.19e+05 | 3.76e+03 |
| POP + perfect (oracle, plans for fees) | 68%–77% | 8.55e+03 | 1.72e+04 | 7.89e+03 | 2.95e+05 | 3.53e+03 |

## Check against the paper's own table with fees (NYSE, Table 6)

The paper's NYSE data (36 US stocks, 5,651 trading days, 1962–1984), perfect forecasts, two of its stock groups and both of its fee levels. Made by `examples/portfolio_c_nyse_check.py`; numbers in `nyse_table6_check.csv`.

| Stock group | Fee per side | Rule | Ours | Paper |
|---|---|---|---|---|
| 1 (stocks 20 23) | 0.3% | RAM | 2.83e+45 | 2.83e+45 |
| 1 (stocks 20 23) | 0.3% | MOP | 2.71e+45 | 2.71e+45 |
| 1 (stocks 20 23) | 0.3% | POP | 8.44e+45 | 1.15e+45 |
| 1 (stocks 20 23) | 1% | RAM | 2.52e+26 | 2.52e+26 |
| 1 (stocks 20 23) | 1% | MOP | 2.26e+26 | 2.26e+26 |
| 1 (stocks 20 23) | 1% | POP | 9.31e+29 | 2.56e+29 |
| 4 (stocks 25 23 4) | 0.3% | RAM | 2.49e+48 | 2.49e+48 |
| 4 (stocks 25 23 4) | 0.3% | MOP | 3.14e+48 | 3.14e+48 |
| 4 (stocks 25 23 4) | 0.3% | POP | 1.27e+49 | 3.14e+47 |
| 4 (stocks 25 23 4) | 1% | RAM | 1.15e+24 | 1.15e+24 |
| 4 (stocks 25 23 4) | 1% | MOP | 1.58e+24 | 1.58e+24 |
| 4 (stocks 25 23 4) | 1% | POP | 5.64e+30 | 1.79e+29 |

## What this shows

- **Every guarantee held on real data.** 0 violations in all 5 years: RAM, MOP and POP never ended a day below GM (POP after fees), including the worst of 50 random forecasts per year; MOP with the perfect forecast was above the paper's consistency bound (Theorem 3.4) every year.
- **We reproduce the paper's NYSE numbers for RAM and MOP exactly**, with and without fees (fees charged after the fact). This confirms the fee model: a fee of `k` on each sale and each purchase, so moving a share `t` of wealth costs `2k × t`, with the first purchase free.
- **Our POP earns more than the paper reports**, in all four NYSE checks (3.6 to 40 times as much). Each day our POP takes the best safe trade exactly: it matches an independent solver (cvxpy with Clarabel) on every day of the coin data and on 1,800 random cases, and a brute-force grid in tests. The paper does not say how it solved this step, so we cannot tell where its lower numbers come from. Our first solver (SciPy's SLSQP) also stopped short of the best trade, by up to 13% on a day, and we replaced it; a weak solver is the most likely explanation.
- **With a perfect forecast and no fees, MOP beats RAM every year** (for example 2024: 5.45e+05 against 3.71e+05), as the paper proves it must. With 2 assets the two rules are the same (we prove this in the tests; the paper's tables show it without saying so).
- **With fees, planning for them is not always better.** With the perfect forecast POP ended below MOP-with-fees-charged-afterwards in every year at this low fee (2024: 2.95e+05 against 3.19e+05). This matches the paper: POP takes the best trade for today only, and Theorem 4.2 proves that no rule can be best on every path once there are fees. In the paper's own NYSE table POP is also below MOP in 17 of its 18 stock groups at a 0.3% fee (and in 10 of 18 at 1%), though, as above, its POP numbers look lower than the rule can reach.
- **With the ML forecast, planning for fees helped.** After fees POP beat MOP in every year and RAM in 4 of 5 (not 2024), because it trades less (5–13% of wealth a day instead of 10–19% for MOP). But it still lost to simple equal-weight rebalancing in every year, and beat buy-and-hold in only 3 of 5 years. As in part B, the forecasts had no measurable skill, so the best a safe rule can do is stay close to its floor.
- **The gap to a perfect forecast is huge** (thousands of times the starting money). All of the value is in the forecast.
