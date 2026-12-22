"""Write the small, credited extract of real weeks that the website's Playground uses.

    python examples/extract_site_weeks.py --dest data/binance

Source and licence: the prices are 5-minute closes from Binance Vision
(https://data.binance.vision/), provided under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 licence (CC BY-NC-SA 4.0) by the Binance
Vision Dataset Terms. This extract is a derivative of that data, so it carries the
same licence and credit (site/data/real_weeks/LICENSE.md). The raw monthly downloads
are never committed.

Twenty weeks per coin are chosen evenly across the benchmark's weeks (2021 to 2025),
and each is set up exactly as in examples/week5_benchmark.py: the range [L, U] is the
past four weeks' lowest and highest price, widened by 10%, and the forecast is last
week's high.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from trustdial import LastWindowMax, download_klines, load_klines, rolling_windows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data" / "real_weeks"
W, LOOKBACK, MARGIN, COUNT = 288 * 7, 4, 0.10, 20

ap = argparse.ArgumentParser()
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)

for sym, name in (("BTCUSDT", "Bitcoin"), ("ETHUSDT", "Ethereum")):
    k = load_klines(download_klines(sym, "5m", args.start, args.end, args.dest))
    weeks = list(rolling_windows(k.close, W, bounds="trailing", lookback=LOOKBACK, margin=MARGIN))
    pick = np.unique(np.linspace(0, len(weeks) - 1, COUNT).round().astype(int))
    out = {"asset": sym, "name": name, "interval": "5m", "source": "Binance Vision, https://data.binance.vision/",
           "license": "CC BY-NC-SA 4.0", "setup": "range = past 4 weeks' low and high widened by 10%; forecast = last week's high",
           "weeks": []}
    for i in pick:
        w = weeks[int(i)]
        start = str(k.open_time[w.start].astype("datetime64[D]"))
        out["weeks"].append({"start": start, "L": round(float(w.L), 2), "U": round(float(w.U), 2),
                             "forecast": round(float(LastWindowMax().predict(k.close, w.start, W)), 2),
                             "close": [round(float(x), 2) for x in w.prices]})
    path = OUT / f"{sym}.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(out['weeks'])} weeks, {path.stat().st_size / 1024:.0f} KB")

(OUT / "LICENSE.md").write_text("""# Licence of the real-week extract

The files in this folder (`BTCUSDT.json`, `ETHUSDT.json`) hold 5-minute closing prices
of 20 weeks per coin, taken from **Binance Vision** (https://data.binance.vision/).

Binance provides that data under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0), as set out in the
[Binance Vision Dataset Terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf).
This extract is a derivative of that data, so these files are shared under the same
CC BY-NC-SA 4.0 licence, for non-commercial use only, with credit to Binance Vision.
They are **not** covered by the MIT licence of the TrustDial code.

Changes made: weekly windows were cut from the monthly 5-minute files, prices were
rounded to cents, and each week's range and forecast were computed by
`examples/extract_site_weeks.py`. TrustDial is not affiliated with or endorsed by Binance.
""")
print("wrote site/data/real_weeks/LICENSE.md")
