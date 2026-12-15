"""免费数据下载：Yahoo Finance 日线（原型用途）。

注意：股票池使用【当前】标普500成分股，存在幸存者偏差，
回测结果会偏乐观。正式研究需换成含退市股票的 point-in-time 数据。
"""
from __future__ import annotations

import io
import time
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
UA = {"User-Agent": "Mozilla/5.0"}

# 市场与行业 ETF（行业ETF用于残差动量）
ETFS = ["SPY", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]
SECTOR_ETF = {
    "Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Energy": "XLE",
    "Industrials": "XLI", "Materials": "XLB", "Utilities": "XLU",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}


def _get(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)
    raise RuntimeError("unreachable")


def load_constituents() -> pd.DataFrame:
    path = DATA_DIR / "constituents.csv"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(CONSTITUENTS_URL))
    df = pd.read_csv(path)
    df["yahoo"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df


def fetch_yahoo(sym: str, start: str = "1998-01-01", end: str | None = None) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end or pd.Timestamp.today()).timestamp())
    js = json.loads(_get(YAHOO_URL.format(sym=sym, p1=p1, p2=p2)))
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    df = pd.DataFrame(
        {k: q[k] for k in ["open", "high", "low", "close", "volume"]}, index=idx, dtype="float64"
    )
    df["adjclose"] = np.array(adj, dtype="float64") if adj is not None else df["close"]
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    # 用复权因子把 OHLC 统一复权（拆股/分红）
    f = df["adjclose"] / df["close"]
    for c in ["open", "high", "low"]:
        df[c] = df[c] * f
    df["close"] = df["adjclose"]
    df["dollar_vol"] = df["volume"] * df["adjclose"] / f  # 用原始价计算成交额
    return df.drop(columns="adjclose")


def download_all(start: str = "1998-01-01", workers: int = 8) -> dict[str, pd.DataFrame]:
    cons = load_constituents()
    syms = list(cons["yahoo"]) + ETFS
    out_dir = DATA_DIR / "daily"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in syms if not (out_dir / f"{s}.parquet").exists()]
    failed = []

    def job(s):
        df = fetch_yahoo(s, start)
        df.to_parquet(out_dir / f"{s}.parquet")
        return s

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, s): s for s in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                failed.append((futs[fu], repr(e)[:80]))
            if i % 100 == 0:
                print(f"  downloaded {i}/{len(todo)}")
    if failed:
        print(f"  failed: {len(failed)} -> {failed[:5]}")
    return load_panel()


def load_panel(symbols=None) -> dict[str, pd.DataFrame]:
    """返回 {字段: DataFrame(日期 x 代码)}，float32，1998 年起。symbols=None 时加载全部。"""
    files = sorted((DATA_DIR / "daily").glob("*.parquet"))
    if symbols is not None:
        want = set(symbols)
        files = [f for f in files if f.stem in want]
    frames = {f.stem: pd.read_parquet(f).loc["1998-01-01":].astype("float32") for f in files}
    fields = ["open", "high", "low", "close", "volume", "dollar_vol"]
    panel = {k: pd.DataFrame({s: d[k] for s, d in frames.items()}).sort_index() for k in fields}
    return panel


if __name__ == "__main__":
    download_all()


MEMBERSHIP_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"


def download_history_members(workers: int = 8) -> None:
    """补充下载历史成分股（已移出指数的公司）。很多已退市股票 Yahoo 上没有数据。"""
    path = DATA_DIR / "sp500_ticker_start_end.csv"
    if not path.exists():
        path.write_bytes(_get(MEMBERSHIP_URL))
    m = pd.read_csv(path)
    out_dir = DATA_DIR / "daily"
    have = {p.stem for p in out_dir.glob("*.parquet")}
    todo = sorted(set(m["ticker"].str.replace(".", "-", regex=False)) - have)

    def job(s):
        try:
            fetch_yahoo(s, "1995-01-01").to_parquet(out_dir / f"{s}.parquet")
        except Exception:  # noqa: BLE001
            pass

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, todo))


def membership_mask(index: pd.DatetimeIndex, columns, close: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """时点正确的标普500成分股掩码。

    代码可能被不同公司重复使用，因此只保留 Yahoo 数据能覆盖成员区间的片段：
    数据起点不晚于(区间起点+30天)，且数据终点不早于(区间终点-30天)。
    """
    m = pd.read_csv(DATA_DIR / "sp500_ticker_start_end.csv", parse_dates=["start_date", "end_date"])
    m["y"] = m["ticker"].str.replace(".", "-", regex=False)
    mask = pd.DataFrame(False, index=index, columns=columns)
    info = {"segments": len(m), "kept": 0, "no_data": 0, "bad_cover": 0}
    first = close.apply(lambda s: s.first_valid_index())
    last = close.apply(lambda s: s.last_valid_index())
    for _, r in m.iterrows():
        s = r["y"]
        if s not in mask.columns:
            info["no_data"] += 1
            continue
        a = max(r["start_date"], pd.Timestamp("1998-01-02"), index[0])
        b = r["end_date"] if pd.notna(r["end_date"]) else index[-1]
        if first[s] is None or first[s] > a + pd.Timedelta(days=30) or last[s] < b - pd.Timedelta(days=30):
            info["bad_cover"] += 1
            continue
        mask.loc[a:b, s] = True
        info["kept"] += 1
    return mask, info


# ---------------- 全市场（用于中小盘研究） ----------------
TICKER_URL = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/{ex}/{ex}_full_tickers.json"
SMID_ETFS = ["IWM", "IJR", "IJH", "MDY"]
_EXCLUDE = (r"Unit|Warrant|Right|Preferred|Depositary|Notes|Debenture|Acquisition Corp|Trust|Fund|ETF|"
            r"Partners L\.?P|Limited Partnership|%|Subordinated")


def load_all_listed() -> pd.DataFrame:
    """当前在 NASDAQ/NYSE/AMEX 上市的美国普通股（剔除 SPAC、权证、优先股、ADR、信托/基金、MLP）。

    注意：只包含【今天仍上市】的公司，已退市的中小盘公司全部缺失。
    """
    rows = []
    for ex in ["nasdaq", "nyse", "amex"]:
        path = DATA_DIR / f"{ex}_full_tickers.json"
        if not path.exists():
            path.write_bytes(_get(TICKER_URL.format(ex=ex)))
        for d in json.loads(path.read_text()):
            d["exchange"] = ex
            rows.append(d)
    df = pd.DataFrame(rows)
    keep = (~df["name"].str.contains(_EXCLUDE, case=False, regex=True)
            & ~df["symbol"].str.contains(r"[\^/ ]", regex=True)
            & df["country"].isin(["United States", ""])
            & (pd.to_numeric(df["marketCap"], errors="coerce") > 0))
    df = df[keep].drop_duplicates("symbol").copy()
    df["yahoo"] = df["symbol"].str.replace(".", "-", regex=False)
    return df.reset_index(drop=True)


def download_all_listed(workers: int = 8) -> None:
    syms = list(load_all_listed()["yahoo"]) + SMID_ETFS
    out_dir = DATA_DIR / "daily"
    have = {p.stem for p in out_dir.glob("*.parquet")}
    todo = [s for s in syms if s not in have]
    print(f"to download: {len(todo)}")
    n_ok = 0

    def job(s):
        try:
            df = fetch_yahoo(s, "1998-01-01").astype("float32")
            df.to_parquet(out_dir / f"{s}.parquet")
            return True
        except Exception:  # noqa: BLE001
            return False

    with ThreadPoolExecutor(workers) as ex:
        for i, ok in enumerate(ex.map(job, todo), 1):
            n_ok += ok
            if i % 500 == 0:
                print(f"  {i}/{len(todo)} ok={n_ok}")
    print(f"done ok={n_ok}/{len(todo)}")
