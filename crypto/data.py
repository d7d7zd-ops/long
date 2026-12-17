"""币安 / OKX 资金费与日线数据下载。

- 币安：data.binance.vision 官方历史数据（API 对部分地区封锁，历史数据仓库可访问）
    * U本位永续资金费：data/futures/um/monthly/fundingRate/{SYM}/
    * 永续日线：data/futures/um/monthly/klines/{SYM}/1d/
    * 现货日线：data/spot/monthly/klines/{SYM}/1d/
- OKX：static.okx.com 每日全市场资金费文件（约 2022 年中开始）
"""
from __future__ import annotations

import io
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent.parent / "data" / "crypto"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BV = "https://data.binance.vision/"
OKX_DAILY = "https://static.okx.com/cdn/okex/traderecords/swaprates/daily/{d}/allswap-fundingrates-{dd}.zip"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _get(url: str, retries: int = 4) -> bytes | None:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1.5 ** k)
        except Exception:  # noqa: BLE001
            time.sleep(1.5 ** k)
    return None


def s3_list(prefix: str, delimiter: str | None = None) -> list[str]:
    """列出 data.binance.vision 桶里的 key（或公共前缀）。"""
    out, marker = [], ""
    while True:
        url = f"{S3}?prefix={prefix}&marker={marker}" + (f"&delimiter={delimiter}" if delimiter else "")
        root = ET.fromstring(_get(url))
        if delimiter:
            items = [p.find("s:Prefix", NS).text for p in root.findall("s:CommonPrefixes", NS)]
        else:
            items = [c.find("s:Key", NS).text for c in root.findall("s:Contents", NS)]
        out += items
        if root.find("s:IsTruncated", NS).text != "true":
            return out
        nm = root.find("s:NextMarker", NS)
        marker = nm.text if nm is not None else items[-1]


def _read_zip_csv(b: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(b))
    raw = z.read(z.namelist()[0]).decode("utf-8", "replace")
    first = raw.split("\n", 1)[0]
    header = 0 if re.search(r"[a-zA-Z]", first) else None
    return pd.read_csv(io.StringIO(raw), header=header)


def _pmap(fn, items, workers=32):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# ---------------- 币安 ----------------
def binance_funding(start="2020-01") -> pd.DataFrame:
    """所有 U本位 USDT 永续的资金费结算记录：time, sym, rate"""
    path = DIR / "binance_funding.parquet"
    if path.exists():
        return pd.read_parquet(path)
    keys = [k for k in s3_list("data/futures/um/monthly/fundingRate/")
            if k.endswith(".zip") and "USDT/" in k and k.rsplit("-", 2)[-2] + "-" + k[-6:-4] >= start]
    print(f"binance funding files: {len(keys)}")

    def job(k):
        b = _get(BV + k)
        if b is None:
            return None
        df = _read_zip_csv(b)
        df.columns = ["time", "interval_h", "rate"][: df.shape[1]] if df.shape[1] == 3 else df.columns
        sym = k.split("/")[-2]
        return pd.DataFrame({"time": pd.to_datetime(df.iloc[:, 0], unit="ms"), "sym": sym,
                             "rate": df.iloc[:, -1].astype(float)})

    out = pd.concat([d for d in _pmap(job, keys) if d is not None], ignore_index=True)
    DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


def binance_klines(market: str, syms: list[str], start="2020-01") -> pd.DataFrame:
    """日线：market='um'（永续）或 'spot'。返回 date, sym, close, quote_vol"""
    path = DIR / f"binance_klines_{market}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    base = "data/futures/um/monthly/klines" if market == "um" else "data/spot/monthly/klines"
    lists = _pmap(lambda s: s3_list(f"{base}/{s}/1d/"), syms, workers=16)
    keys = [k for ks in lists for k in ks if k.endswith(".zip") and k[-11:-4] >= start]
    print(f"binance {market} kline files: {len(keys)}")

    def job(k):
        b = _get(BV + k)
        if b is None:
            return None
        df = _read_zip_csv(b)
        t = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        t = np.where(t > 1e14, t / 1000, t)             # 2025 年后现货时间戳改为微秒
        return pd.DataFrame({"date": pd.to_datetime(t, unit="ms").normalize(), "sym": k.split("/")[-3],
                             "close": df.iloc[:, 4].astype(float), "quote_vol": df.iloc[:, 7].astype(float)})

    out = pd.concat([d for d in _pmap(job, keys) if d is not None], ignore_index=True)
    out = out.drop_duplicates(["date", "sym"])
    out.to_parquet(path)
    return out


# ---------------- OKX ----------------
def okx_funding(start="2022-01-01", end=None) -> pd.DataFrame:
    """OKX 全部 USDT 本位永续的资金费结算记录：time, sym(如 BTC-USDT-SWAP), rate"""
    path = DIR / "okx_funding.parquet"
    if path.exists():
        return pd.read_parquet(path)
    days = pd.date_range(start, end or pd.Timestamp.today().normalize() - pd.Timedelta(days=2))

    def job(d):
        b = _get(OKX_DAILY.format(d=d.strftime("%Y%m%d"), dd=d.strftime("%Y-%m-%d")))
        if b is None:
            return None
        df = _read_zip_csv(b)
        df = df[df["instrument_name"].str.endswith("-USDT-SWAP")]
        return pd.DataFrame({"time": pd.to_datetime(df["funding_time"], unit="ms"),
                             "sym": df["instrument_name"], "rate": df["funding_rate"].astype(float)})

    res = _pmap(job, list(days), workers=16)
    got = [d for d in res if d is not None]
    print(f"okx days with data: {len(got)}/{len(days)}")
    out = pd.concat(got, ignore_index=True).drop_duplicates(["time", "sym"])
    DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


def coin_of_binance(sym: str) -> tuple[str, float]:
    """1000PEPEUSDT -> ('PEPE', 1000)"""
    s = sym[:-4]
    for p, m in (("1000000", 1e6), ("1MBABY", None), ("1M", 1e6), ("1000", 1e3)):
        if s.startswith(p) and m and len(s) > len(p):
            return s[len(p):], m
    return s, 1.0


def download_all():
    f = binance_funding()
    syms = sorted(f["sym"].unique())
    print(f"binance perps: {len(syms)}")
    binance_klines("um", syms)
    spot_syms = sorted({coin_of_binance(s)[0] + "USDT" for s in syms})
    binance_klines("spot", spot_syms)
    okx_funding()


if __name__ == "__main__":
    download_all()
