"""Binance public market data: download to a local folder, verify, and load.

Raw data is never committed to the repository: Binance's terms restrict
redistribution, so each user downloads it from https://data.binance.vision
into ``data/`` (git-ignored). See https://github.com/binance/binance-public-data.

File format (spot klines, one CSV per month inside a zip, no header):
    open_time, open, high, low, close, volume, close_time, quote_volume,
    trades, taker_buy_base, taker_buy_quote, ignore
Spot timestamps are in **milliseconds** up to 2024 and **microseconds** from
2025-01-01 onward; ``load_klines`` detects and normalises both. Futures files
may start with a header row, which is skipped.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np

BASE_URL = "https://data.binance.vision"
_MARKETS = {"spot": "spot", "um": "futures/um", "cm": "futures/cm"}


@dataclass(frozen=True)
class Klines:
    """Candles as parallel numpy arrays, sorted by time and de-duplicated."""

    open_time: np.ndarray  # datetime64[ms]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.close)

    def gaps(self, expected: np.timedelta64) -> int:
        """Number of missing candles, given the bar interval."""
        if len(self) < 2:
            return 0
        d = np.diff(self.open_time)
        return int(np.sum(d // expected - 1))


def _months(start: str, end: str) -> List[str]:
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    if (y1, m1) < (y0, m0):
        raise ValueError("end month is before start month")
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def kline_urls(symbol: str, interval: str, start: str, end: str, market: str = "spot") -> List[str]:
    """Monthly kline zip URLs for months ``start``..``end`` (``"YYYY-MM"``)."""
    if market not in _MARKETS:
        raise ValueError(f"market must be one of {sorted(_MARKETS)}")
    sym = symbol.upper()
    return [
        f"{BASE_URL}/data/{_MARKETS[market]}/monthly/klines/{sym}/{interval}/{sym}-{interval}-{mo}.zip"
        for mo in _months(start, end)
    ]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(zip_path: Union[str, Path], checksum_path: Union[str, Path]) -> bool:
    """Compare a zip's SHA-256 with Binance's ``.CHECKSUM`` file (``<hex>  <name>``)."""
    expected = Path(checksum_path).read_text().split()[0].strip().lower()
    return _sha256(Path(zip_path)) == expected


def download_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str,
    dest: Union[str, Path] = "data/binance",
    market: str = "spot",
    verify: bool = True,
    overwrite: bool = False,
    opener=urllib.request.urlopen,
) -> List[Path]:
    """Download monthly kline zips (and checksums) into ``dest``.

    Existing verified files are skipped. Months not yet published (HTTP 404)
    are skipped with a message. Returns the paths of the zips on disk.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for url in kline_urls(symbol, interval, start, end, market):
        zp = dest / url.rsplit("/", 1)[1]
        cp = zp.with_name(zp.name + ".CHECKSUM")
        if zp.exists() and not overwrite and (not verify or (cp.exists() and verify_checksum(zp, cp))):
            paths.append(zp)
            continue
        try:
            for u, p in ((url, zp), (url + ".CHECKSUM", cp)) if verify else ((url, zp),):
                with opener(u) as r, open(p.with_suffix(p.suffix + ".part"), "wb") as f:
                    f.write(r.read())
                os.replace(p.with_suffix(p.suffix + ".part"), p)
        except Exception as e:  # noqa: BLE001 - report and continue with the other months
            code = getattr(e, "code", None)
            print(f"skip {url}: {'not published' if code == 404 else e}")
            continue
        if verify and not verify_checksum(zp, cp):
            zp.unlink(missing_ok=True)
            raise IOError(f"checksum mismatch for {zp.name}; file deleted")
        paths.append(zp)
    return paths


def _to_ms(t: np.ndarray) -> np.ndarray:
    """Normalise Binance timestamps to milliseconds (microseconds from 2025)."""
    t = t.astype(np.int64)
    return np.where(t > 10**14, t // 1000, t)  # ms timestamps stay below 1e14 until year 5138


def _read_zip(path: Path) -> np.ndarray:
    rows = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".csv"):
                continue
            with zf.open(name) as f:
                for row in csv.reader(io.TextIOWrapper(f, encoding="utf-8")):
                    if not row or not row[0].strip().lstrip("-").isdigit():
                        continue  # header row (futures files) or blank line
                    rows.append([float(x) for x in row[:6]])
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def load_klines(paths: Union[str, Path, Iterable[Union[str, Path]]]) -> Klines:
    """Load kline zips (a folder, one file, or a list) into one sorted series."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        paths = sorted(p.glob("*.zip")) if p.is_dir() else [p]
    arrays = [_read_zip(Path(p)) for p in paths]
    if not arrays or sum(len(a) for a in arrays) == 0:
        raise ValueError("no kline rows found")
    a = np.concatenate(arrays)
    ms = _to_ms(a[:, 0])
    order = np.argsort(ms, kind="stable")
    ms, a = ms[order], a[order]
    keep = np.concatenate([[True], np.diff(ms) > 0])  # drop duplicate candles
    ms, a = ms[keep], a[keep]
    return Klines(ms.astype("datetime64[ms]"), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])


def main(argv: Optional[Sequence[str]] = None) -> None:
    """``trustdial-fetch BTCUSDT 5m 2021-01 2025-12 [--dest data/binance]``"""
    import argparse

    ap = argparse.ArgumentParser(description="Download Binance kline archives into a local folder.")
    ap.add_argument("symbol")
    ap.add_argument("interval", help="e.g. 1m, 5m, 1h")
    ap.add_argument("start", help="first month, YYYY-MM")
    ap.add_argument("end", help="last month, YYYY-MM")
    ap.add_argument("--dest", default="data/binance")
    ap.add_argument("--market", default="spot", choices=sorted(_MARKETS))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    paths = download_klines(args.symbol, args.interval, args.start, args.end, args.dest, args.market, not args.no_verify)
    print(f"{len(paths)} monthly files in {args.dest}")
    if paths:
        k = load_klines(paths)
        print(f"{len(k)} candles from {k.open_time[0]} to {k.open_time[-1]}")


if __name__ == "__main__":  # pragma: no cover
    main()
