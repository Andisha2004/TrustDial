"""Rerun Table 2 of the RAM paper (Zhang, Zhao & Zomaya, NeurIPS 2025) with our `ram`.

The NYSE data are not in this repo. Download them from the authors' code
repository (https://github.com/mroymd/OPML): ``NYSE(O).txt``, and
``NYSE(N).zip`` unzipped into a folder ``NYSE(N)``. Then run

    python examples/portfolio_a_nyse_table2_check.py --nyse-o "path/NYSE(O).txt" --nyse-n "path/NYSE(N)"

What it checks, for the paper's 12 stock groups (its Table 1):

* the geometric-mean floor GM, and RAM with a perfect forecast (groups 7-12):
  both are exact, so ours must match the paper's printed digits;
* RAM with the paper's synthetic forecaster D_p (its Eq. 10) at p = 50%
  (groups 1-6, "RAM-R") and at p = 53% and 60% (groups 7-12): mean, standard
  deviation and median over Monte Carlo runs (1,000, as in the paper). These are
  random, so they agree only up to Monte Carlo noise, which is large because
  wealth is heavy-tailed.

NYSE(N) is cut to 1985-2006 the same way as the authors' code (rows 5651 to
11177 of each file, 5,527 days; the paper says 5,526). The Monte Carlo runs use a
vectorised copy of RAM, which the script first checks against `trustdial.ram`
on the same rankings. Writes ``results/ram2025_table2_check.csv``.
"""
import argparse
import os

import numpy as np
import pandas as pd

from trustdial.portfolio import perfect_rankings, ram

TICKERS = dict(Cok="coke", Ahp="ahp", Gm="gm", Ge="ge", Sc="schlum", Dow="dow", Mmm="mmm", Ame="amerb",
               Mer="merck", Jnj="jnj", Kim="kimbc", Alc="alcoa", Mor="morris", Pan="pandg", Ibm="ibm",
               Ing="inger", Hp="hp", For="ford", Dup="dupont")
# Table 1. Groups 1-6 are NYSE(O) column numbers (as in the authors' code), 7-12 NYSE(N) tickers.
GROUPS_O = {1: ["20", "23"], 2: ["6", "23"], 3: ["6", "26"], 4: ["25", "23", "4"],
            5: ["35", "13", "23"], 6: ["16", "9", "32"]}
GROUPS_N = {7: "Cok Ahp Gm Ge Sc", 8: "Dow Mmm Ame Mer Jnj", 9: "Ame Kim Alc Ahp Mor Cok Pan Gm",
            10: "Mmm Dow Mer Ge Ibm Ing Hp Jnj", 11: "Ge Mer Gm Ahp Jnj Pan Ame Ing For Dup Dow",
            12: "Alc Cok Hp Ibm Kim Mmm Mor Sc Gm Ahp Pan"}
# Table 2 of the paper, as printed: GM; RAM at p = 100%; (mean, sd, median) at the random levels.
PAPER_GM = {1: 6.06, 2: 14.65, 3: 34.52, 4: 6.69, 5: 5.96, 6: 19.35,
            7: 12.88, 8: 22.85, 9: 17.61, 10: 18.43, 11: 16.59, 12: 14.67}
PAPER_P100 = {7: 1.1e41, 8: 1.5e35, 9: 1.3e49, 10: 3.4e48, 11: 2.5e53, 12: 2.3e59}
PAPER_MC = {
    0.50: {1: (57.78, 215.75, 13.28), 2: (136.39, 551.33, 32.15), 3: (101.03, 185.44, 53.84),
           4: (45.66, 107.83, 17.81), 5: (35.49, 96.26, 15.14), 6: (56.97, 73.23, 36.53)},
    0.53: {7: (1.5e3, 1.9e3, 9.3e2), 8: (1.0e3, 9.3e2, 7.2e2), 9: (4.5e3, 6.3e3, 2.6e3),
           10: (4.6e3, 6.5e3, 2.6e3), 11: (6.1e3, 8.2e3, 3.5e3), 12: (1.5e4, 2.3e4, 7.3e3)},
    0.60: {7: (6.3e8, 8.6e8, 3.4e8), 8: (5.8e7, 7.0e7, 3.8e7), 9: (2.8e10, 4.6e10, 1.3e10),
           10: (2.0e10, 3.4e10, 1.0e10), 11: (1.5e11, 2.3e11, 7.3e10), 12: (2.5e12, 5.0e12, 1.1e12)},
}


def ram_monte_carlo(x, p, runs, rng, keep=0):
    """RAM under D_p for `runs` independent forecast streams at once.

    Returns final wealth per run, and the rankings of the first `keep` runs.
    """
    n, m = x.shape
    b, wealth = np.full((runs, m), 1.0 / m), np.ones(runs)
    rows = np.arange(runs)[:, None]
    kept = np.empty((keep, n, m), dtype=int)
    for i in range(n):
        asc = np.argsort(x[i], kind="stable")
        perm = np.argsort(rng.random((runs, m)), axis=1)        # uniform permutations
        u = rng.random(runs)
        if p <= 0.5:
            perm[u < 1 - 2 * p] = asc                           # Dirac on the worst order
        else:
            perm[u >= 2 * (1 - p)] = asc[::-1]                  # Dirac on the best order
        kept[:, i] = perm[:keep]
        new = np.empty_like(b)
        new[rows, perm] = -np.sort(-b, axis=1)                  # k-th largest weight -> k-th ranked
        growth = new @ x[i]
        wealth *= growth
        b = new * x[i] / growth[:, None]
    return wealth, kept


ap = argparse.ArgumentParser()
ap.add_argument("--nyse-o", required=True, help="path to NYSE(O).txt")
ap.add_argument("--nyse-n", required=True, help="path to the unzipped NYSE(N) folder")
ap.add_argument("--runs", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results")
args = ap.parse_args()

df_o = pd.read_csv(args.nyse_o, sep=r"\s+", header=None, names=[str(i) for i in range(1, 37)])
files = sorted(f for f in os.listdir(args.nyse_n) if f.endswith(".csv"))
df_n = pd.DataFrame({f[:-4]: pd.read_csv(os.path.join(args.nyse_n, f), header=None).iloc[:, 1].astype(float)
                     for f in files}).iloc[5651:11178].reset_index(drop=True)
groups = {k: df_o[c].values for k, c in GROUPS_O.items()}
groups.update({k: df_n[[TICKERS[t] for t in v.split()]].values for k, v in GROUPS_N.items()})

rng = np.random.default_rng(args.seed)
rows = []
for k, x in groups.items():
    gm = float(np.prod(x.prod(axis=0)) ** (1.0 / x.shape[1]))
    rows.append(dict(group=k, quantity="GM", p=np.nan, ours=gm, paper=PAPER_GM[k]))
    if k in PAPER_P100:
        rows.append(dict(group=k, quantity="RAM", p=1.0, ours=ram(x, perfect_rankings(x)).final,
                         paper=PAPER_P100[k]))
    for p, table in PAPER_MC.items():
        if k not in table:
            continue
        w, kept = ram_monte_carlo(x, p, args.runs, rng, keep=2)
        for j in range(2):                                      # the fast copy is exactly ours
            assert np.isclose(w[j], ram(x, kept[j]).final, rtol=1e-9)
        assert w.min() >= gm * (1 - 1e-9)                       # Theorem 2.1, part 1, on every run
        for q, v, pv in zip(("RAM mean", "RAM sd", "RAM median"),
                            (w.mean(), w.std(ddof=1), np.median(w)), table[k]):
            rows.append(dict(group=k, quantity=q, p=p, ours=v, paper=pv))

out = pd.DataFrame(rows)
with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 120):
    print(out.to_string(index=False))
os.makedirs(args.out, exist_ok=True)
out.to_csv(os.path.join(args.out, "ram2025_table2_check.csv"), index=False)
