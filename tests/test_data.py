"""Binance loader: offline tests with synthetic archives (no network)."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from trustdial.data import download_klines, kline_urls, load_klines, verify_checksum


def make_zip(path: Path, rows, header=False):
    buf = io.StringIO()
    if header:
        buf.write("open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n")
    for r in rows:
        buf.write(",".join(str(x) for x in r) + "\n")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(path.stem + ".csv", buf.getvalue())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".CHECKSUM").write_text(f"{digest}  {path.name}\n")
    return path


def rows(t0, n, step, scale=1, price=100.0):
    return [[(t0 + i * step) * scale, price + i, price + i + 1, price + i - 1, price + i + 0.5, 10, (t0 + (i + 1) * step) * scale - 1, 0, 0, 0, 0, 0]
            for i in range(n)]


def test_urls():
    urls = kline_urls("btcusdt", "5m", "2024-11", "2025-02")
    assert len(urls) == 4
    assert urls[0] == "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-11.zip"
    assert urls[-1].endswith("BTCUSDT-5m-2025-02.zip")
    assert "futures/um" in kline_urls("BTCUSDT", "1h", "2024-01", "2024-01", market="um")[0]
    with pytest.raises(ValueError):
        kline_urls("BTCUSDT", "5m", "2024-05", "2024-01")


def test_loads_milliseconds_and_microseconds_seamlessly(tmp_path):
    """2024 files use ms, 2025 files use µs: the merged series must be continuous."""
    step = 300_000  # 5 minutes in ms
    dec_end = 1735689600000  # 2025-01-01T00:00:00Z in ms
    a = make_zip(tmp_path / "BTCUSDT-5m-2024-12.zip", rows(dec_end - 3 * step, 3, step))
    b = make_zip(tmp_path / "BTCUSDT-5m-2025-01.zip", rows(dec_end, 3, step, scale=1000, price=103.0))
    k = load_klines(tmp_path)
    assert len(k) == 6
    assert str(k.open_time[3]) == "2025-01-01T00:00:00.000"
    assert np.all(np.diff(k.open_time) == np.timedelta64(5, "m"))
    assert k.gaps(np.timedelta64(5, "m")) == 0
    np.testing.assert_allclose(k.close, [100.5, 101.5, 102.5, 103.5, 104.5, 105.5])


def test_header_rows_duplicates_and_gaps(tmp_path):
    step = 60_000
    r = rows(1_600_000_000_000, 5, step)
    del r[2]  # one missing candle
    make_zip(tmp_path / "X-1m-2020-09.zip", r + r[:1], header=True)  # duplicate first row, header
    k = load_klines(tmp_path / "X-1m-2020-09.zip")
    assert len(k) == 4 and k.gaps(np.timedelta64(1, "m")) == 1


def test_checksum_verification(tmp_path):
    z = make_zip(tmp_path / "A-5m-2024-01.zip", rows(0, 2, 300_000))
    assert verify_checksum(z, z.with_name(z.name + ".CHECKSUM"))
    z.with_name(z.name + ".CHECKSUM").write_text("0" * 64 + "  A-5m-2024-01.zip\n")
    assert not verify_checksum(z, z.with_name(z.name + ".CHECKSUM"))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_with_fake_server(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    make_zip(src / "BTCUSDT-5m-2024-01.zip", rows(1704067200000, 4, 300_000))
    calls = []

    def opener(url):
        calls.append(url)
        name = url.rsplit("/", 1)[1]
        p = src / name
        if not p.exists():
            err = OSError("404")
            err.code = 404
            raise err
        return FakeResponse(p.read_bytes())

    dest = tmp_path / "data"
    got = download_klines("BTCUSDT", "5m", "2024-01", "2024-02", dest, opener=opener)
    assert [p.name for p in got] == ["BTCUSDT-5m-2024-01.zip"]  # February "not published"
    assert len(load_klines(got)) == 4
    n = len(calls)
    download_klines("BTCUSDT", "5m", "2024-01", "2024-01", dest, opener=opener)
    assert len(calls) == n  # verified file is not downloaded again


def test_download_rejects_corrupt_file(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    z = make_zip(src / "BTCUSDT-5m-2024-01.zip", rows(0, 2, 300_000))
    z.with_name(z.name + ".CHECKSUM").write_text("f" * 64 + "  x\n")
    opener = lambda url: FakeResponse((src / url.rsplit("/", 1)[1]).read_bytes())
    with pytest.raises(IOError):
        download_klines("BTCUSDT", "5m", "2024-01", "2024-01", tmp_path / "d", opener=opener)
    assert not (tmp_path / "d" / "BTCUSDT-5m-2024-01.zip").exists()
