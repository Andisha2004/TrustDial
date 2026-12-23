# Licence of the results derived from Binance data

Some files in this repository are computed from market data published by
**Binance Vision** (https://data.binance.vision/). Binance provides that data under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0), as set out in the
[Binance Vision Dataset Terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf),
which also cover charts and statistics derived from it. So these files credit Binance
Vision and are shared under CC BY-NC-SA 4.0, for non-commercial use only. They are not
covered by the MIT licence of the TrustDial code. TrustDial is not affiliated with or
endorsed by Binance.

Files derived from Binance data (statistics only; no prices):

- `results/benchmark_summary.csv`, `results/benchmark_summary_sun_crash.csv`, `results/week5a_table.md`
- `results/lambda_study.csv`, `results/week5b_table.md`
- `results/portfolio_b.csv`, `results/portfolio_b_table.md`
- `results/portfolio_c.csv`, `results/portfolio_c_table.md` (the coin sections)
- `results/markets_seeds_summary.csv`, `results/markets_data.csv` (the Bitcoin, Ethereum, gold, euro and US company lines)
- `docs/figures/fig2_mean_vs_worst.png`
- the website's `site/data/home_findings.json`, `site/data/crypto_weeks.json`, `site/data/results_conversion.json`, `site/data/results_portfolio.json`, `site/data/results_markets.json` (the same lines) and `site/data/portfolio_market.json` (daily means, spreads and correlations of the eight coins)

Files with Binance prices: only the website's small extract in `site/data/real_weeks/`
(see its own `LICENSE.md`). The raw monthly downloads are never committed.

The oil, natural gas, pound and yen lines of the `markets` files are computed from US government data, which is in
the public domain: spot prices from the U.S. Energy Information Administration (December 2026) and exchange rates
from the Federal Reserve Board's H.10 release, read from the copies at
[github.com/datasets](https://github.com/datasets) (oil-prices, natural-gas, exchange-rates).

Files not derived from Binance data: `results/nyse_table6_check.csv` and
`results/ram2025_table2_check.csv` (NYSE stock data from the RAM paper's authors).
