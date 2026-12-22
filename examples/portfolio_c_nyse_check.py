"""Check our 2026-paper rules against the paper's own NYSE table with fees (Table 6).

The NYSE(O) data set (36 stocks, 5,651 trading days, 1962-1984) is not in this
repo. Download ``NYSE(O).txt`` from the authors' code repository
(https://github.com/mroymd/OPML) and pass its path:

    python examples/portfolio_c_nyse_check.py --nyse "path/to/NYSE(O).txt"

For two of the paper's stock groups and two fee levels (charged on each sale and
each purchase), this prints final wealth for RAM and MOP (fees charged after the
fact) and POP (plans for fees), next to the numbers printed in the paper, and
writes ``results/nyse_table6_check.csv``. All three use perfect predictions, as
in the paper.
"""
import argparse
import os

import numpy as np
import pandas as pd

from trustdial.portfolio import perfect_rankings, ram
from trustdial.portfolio_frontier import gm_path, mop_gm, pop_gm, with_costs

# Table 6 of the paper (combination id: stock columns, then wealth by fee level)
PAPER = {
    1: {0.003: dict(RAM=2.83e45, MOP=2.71e45, POP=1.15e45), 0.01: dict(RAM=2.52e26, MOP=2.26e26, POP=2.56e29)},
    4: {0.003: dict(RAM=2.49e48, MOP=3.14e48, POP=3.14e47), 0.01: dict(RAM=1.15e24, MOP=1.58e24, POP=1.79e29)},
}
COMBOS = {1: [20, 23], 4: [25, 23, 4]}

ap = argparse.ArgumentParser()
ap.add_argument("--nyse", required=True, help="path to NYSE(O).txt")
ap.add_argument("--out", default="results")
args = ap.parse_args()

df = pd.read_csv(args.nyse, sep=r"\s+", header=None, names=[str(i) for i in range(1, 37)])
rows = []
for cid, cols in COMBOS.items():
    x = df[[str(c) for c in cols]].values
    r, m = ram(x, perfect_rankings(x)), mop_gm(x, x)
    for k in (0.003, 0.01):
        p = pop_gm(x, x, k, k)
        ours = dict(RAM=with_costs(r, x, k, k)[-1], MOP=with_costs(m, x, k, k)[-1], POP=p.final)
        floor_ok = bool(np.all(p.wealth >= gm_path(x) * (1 - 1e-9)))
        for name, v in ours.items():
            rows.append(dict(combo=cid, stocks=" ".join(map(str, cols)), fee_per_side=k, rule=name,
                             ours=v, paper=PAPER[cid][k][name], pop_floor_ok=floor_ok))
        print(f"group {cid} {cols}, fee {k}: "
              + "  ".join(f"{n} {ours[n]:.3g} (paper {PAPER[cid][k][n]:.3g})" for n in ours)
              + f"  POP above GM every day: {floor_ok}")
os.makedirs(args.out, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(args.out, "nyse_table6_check.csv"), index=False)
