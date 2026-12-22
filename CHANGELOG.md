# Changelog

## Unreleased

- **Re-check of Elenter et al. (2024), read in full:** PROFILE and ADA-PO match Algorithms 1 and 2 and Appendices B and C (the paper's line 6 of ADA-PO is garbled in print; ours follows the derivation in Appendix A, eq. A.2). Docs corrected: Sun et al.'s rule is brittle only at the forecast `P = U`, not at forecasts inside the range, as their own Theorem 3.4 implies. New `examples/elenter2024_section6_check.py` reruns the paper's Figures 2b and 2c; `docs/WRITEUP.md` Section 4 reports the differences (14.0% average improvement for PROFILE, against the paper's 22%).
- **Portfolio stretch, part A:** `trustdial.portfolio` with RAM (Zhang, Zhao & Zomaya, NeurIPS 2025, Algorithm 1), buy-and-hold and constant-rebalanced comparison rules, the two proven floors, and the paper's synthetic ranking forecaster `D_p`. Property tests check both parts of Theorem 2.1; `examples/portfolio_a_demo.py` (PR #11).
- **Portfolio stretch, part B:** real-data helpers (`relatives_from_closes`), ranking forecasters (`momentum_rankings`, walk-forward `gbm_rankings`, `ranking_accuracy`), and `trust_split`, our own dial between buy-and-hold and RAM. `examples/portfolio_b_benchmark.py` runs 8 Binance coins, 2021–2025; results in `results/portfolio_b_table.md`.
- **Portfolio stretch, part C:** `trustdial.portfolio_frontier` with the 2026 paper's rules (Zhang, Zhao & Zomaya, NeurIPS 2026): `mop_gm` (Algorithm 1), `pop_gm` (Algorithm 2, fee-aware, solved exactly by an interior-point method), the safe set and its closed-form optimiser, the consistency bound and the paper's fee model `with_costs`. Tests for each result in the paper, its worked example, and cross-checks of the POP solver against brute force and an independent conic solver. `examples/portfolio_c_benchmark.py`; results in `results/portfolio_c_table.md`. `gbm_rankings` now builds on new `momentum_forecasts` and `gbm_forecasts` (same rankings as before).
- **Re-check against Sun et al. (2021), read in full:** every formula, rule and bound in `sun2021`, `bounds` and `thresholds` matches the paper. Doc fix: our crash test (last 10% of a week drops to `L`) was called Sun et al.'s, but theirs drops only the last price. `inject_crash(tail_frac=0)` now runs their exact test, and `examples/week5_benchmark.py --crash-tail 0` reruns the benchmark with it (`results/benchmark_summary_sun_crash.csv`; nearly the same results). The write-up also notes that Sun et al. learn λ with a different method (Maillard & Munos) from ours.
- **Re-check against El-Yaniv, Fiat, Karp & Turpin (2001), read in full:** `√(LU)` and `α*` match the paper's Section 3, Eq. 29 and Table 1. New `tests/test_elyaniv2001.py` checks them, and checks a reference copy of the paper's own threat-based one-way rule (Eqs. 8 and 10, Lemma 7) against the same bound. Doc fix: the exponential threshold form of `OneWayThreshold` is Sun et al.'s, not El-Yaniv et al.'s; El-Yaniv et al. give its optimal ratio and a different, threat-based rule.
- **Re-check against the RAM paper (Zhang, Zhao & Zomaya 2025), read in full:** `ram`, the floors and `noisy_rankings` match Algorithm 1, Theorem 2.1 and Eq. 10. New `examples/portfolio_a_nyse_table2_check.py` reruns the paper's Table 2 on all 12 stock groups (exact values match the printed ones to their last digit; Monte Carlo values agree within noise); results in `results/ram2025_table2_check.csv`. A new test records a slip in the paper's Lemma A.1, part 3 (the zero-growth error rate is in [1/2, 1), not (0, 1/2)). The `portfolio` docstring now explains that Eq. 5 and Algorithm 1 give the same wealth.
- **Fix (part B fees):** `examples/portfolio_b_benchmark.py` charged the 0.1% fee on one side of each trade only, which halved the fee cost. It now uses the paper's cost model (fee on each sale and each purchase); `results/portfolio_b_table.md` and the README are corrected (fees cost RAM with the ML ranking 7–13% of wealth a year, not 3.5–6.5%).

- **Website, step 1:** new static site in `site/` with a shared layout (menu, light and dark mode) and a Home page: the problem in plain words, an interactive example (follow the forecast, ignore it, or use the trust dial) and headline findings from the benchmark. Its data is written by new `examples/build_site.py` and checked by new `tests/test_site.py`.
- **Website design:** a new look for every page: sky blue with deep navy and a coral accent, Times New Roman type, a hero picture on the Home page, softer cards and shadows, styled sliders, gridlines and shaded areas in the charts, bars for comparisons, and styled tables ready for the next pages. On the Home page you can also point at the chart to move the peak.

## 0.1.0 (2026-12-22)

First release.

- **Citation fix:** the 2024 brittleness paper is by Elenter, Angelopoulos, Dürr and Lefki (first author Elenter, per the NeurIPS proceedings); earlier docs listed Angelopoulos first. The module keeps its name, `trustdial.angelopoulos2024`, so existing code still works.
- **Edge-case fix:** on a nearly flat price range (U/L = 1.000001), a rounding error could crash the threshold rules (`Segment.sup_le` took the log of a negative number). Found by a random test; fixed, with regression tests.

- **Instance engine:** rolling weekly windows with `[L, U]` taken from the window itself or from trailing weeks, crash injection, synthetic and adversarial paths (PR #1, #2).
- **Classical rules:** El-Yaniv et al.'s reservation price `√(LU)` and one-way threshold, plus follow-the-forecast, linear-blend and TWAP baselines (PR #2).
- **Sun et al. (2021):** Pareto-optimal λ rules for 1-max-search and one-way trading, and a generic piecewise threshold algorithm (PR #3).
- **Elenter et al. (2024):** PROFILE (feasibility check and selling curve for a performance profile) and ADA-PO (PR #4).
- **Data and forecasts:** Binance public-data loader with checksum checks and the `trustdial-fetch` command; last-week-max and gradient-boosted peak forecasters trained walk-forward (PR #5).
- **Benchmark:** every rule × forecaster × crash level on real BTC and ETH weeks, 2021–2025 (PR #6).
- **λ selection:** fixed, follow-the-leader and Hedge (split) methods, with a study on real weeks (PR #7).
- **Write-up:** `docs/WRITEUP.md` with two figures (PR #8).
- **Interactive demo:** `docs/demo/`, which runs the library in the browser with Pyodide (PR #9).
- **Tests:** property-based tests of every proven bound; 234 tests in total, run in CI on Python 3.10, 3.12 and 3.13.
