"""事件研究：创52周新高之后 N 日的胜率与收益。

入场：事件日(t) 次日开盘价；出场：t+h 日收盘价。
胜率(绝对)：收益>0 的比例；胜率(超额)：跑赢同期基准（SPY 或 IWM）的比例。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = [5, 20, 60, 120, 250]
EVENT_COLS = ["prox", "fip", "resmom", "max21", "vol_ratio", "days_since_high", "sector_mom6",
              "above200", "ath", "vol60", "mom12_1"]


def _fwd(C: np.ndarray, O: np.ndarray, h: int) -> np.ndarray:
    """t 日信号 → t+1 开盘买入 → t+h 收盘卖出（numpy，行=日期）"""
    out = np.full(C.shape, np.nan, dtype="float64")
    if len(C) > h:
        out[:-h] = C[h:] / O[1:len(C) - h + 1] - 1
    return out


def build_events(f: dict, fresh_gap: int = 20, start: str = "2001-01-01") -> pd.DataFrame:
    stocks, bench = f["stocks"], f["bench"]
    dates = f["close"].index
    s0 = dates.searchsorted(pd.Timestamp(start))
    nh_all = f["new_high"].fillna(False).to_numpy(bool)
    recent = pd.DataFrame(nh_all.astype("int8")).shift(1).rolling(fresh_gap, min_periods=1).sum().to_numpy()
    ev = (nh_all & f["liquid"].fillna(False).to_numpy(bool) & (recent == 0)).copy()
    ev[:s0] = False
    ri, ci = np.nonzero(ev)

    df = pd.DataFrame({"date": dates[ri], "sym": np.array(stocks)[ci]})
    for c in EVENT_COLS:
        df[c] = f[c].to_numpy()[ri, ci]
    df["regime"] = f["regime"].to_numpy()[ri]
    C = f["close"][stocks].to_numpy("float64")
    O = f["open"][stocks].to_numpy("float64")
    Cb = f["close"][[bench]].to_numpy("float64")
    Ob = f["open"][[bench]].to_numpy("float64")
    for h in HORIZONS:
        r = _fwd(C, O, h)[ri, ci]
        b = _fwd(Cb, Ob, h)[ri, 0]
        df[f"r{h}"] = r
        df[f"x{h}"] = r - b
    return df.set_index(["date", "sym"])


def baseline(f: dict, start: str = "2001-01-01") -> dict:
    """无条件基准：所有满足流动性条件的 股票-日 随机入场。"""
    stocks, bench = f["stocks"], f["bench"]
    s0 = f["close"].index.searchsorted(pd.Timestamp(start))
    C = f["close"][stocks].to_numpy("float64")
    O = f["open"][stocks].to_numpy("float64")
    Cb = f["close"][[bench]].to_numpy("float64")
    Ob = f["open"][[bench]].to_numpy("float64")
    liq = f["liquid"].fillna(False).to_numpy(bool).copy()
    liq[:s0] = False
    out = {}
    for h in HORIZONS:
        r = _fwd(C, O, h)
        x = r - _fwd(Cb, Ob, h)
        m = liq & np.isfinite(r) & np.isfinite(x)
        rv, xv = r[m], x[m]
        out[h] = dict(win=(rv > 0).mean(), xwin=(xv > 0).mean(), mean=rv.mean(), xmean=xv.mean(), n=int(m.sum()))
    return out


def summarize(ev: pd.DataFrame, label: str) -> dict:
    row = {"组别": label, "事件数": len(ev)}
    for h in HORIZONS:
        r, x = ev[f"r{h}"].dropna(), ev[f"x{h}"].dropna()
        row[f"{h}日胜率"] = (r > 0).mean()
        row[f"{h}日超额胜率"] = (x > 0).mean()
        row[f"{h}日均超额"] = x.mean()
    return row


def subgroups(ev: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """各种"新高质量"条件下的分组。分位数按年内横截面计算。"""
    e = ev.copy()
    year = e.index.get_level_values("date").year
    for c in ["fip", "resmom", "sector_mom6"]:
        e[c + "_q"] = e.groupby(year)[c].transform(lambda s: s.rank(pct=True))
    g = [
        ("全部新鲜52周新高", e),
        ("大盘多头 (SPY>200MA)", e[e.regime == True]),  # noqa: E712
        ("大盘空头 (SPY<200MA)", e[e.regime == False]),  # noqa: E712
        ("路径平滑 FIP 最好1/3", e[e.fip_q <= 1 / 3]),
        ("路径平滑 FIP 最差1/3", e[e.fip_q > 2 / 3]),
        ("残差动量 最高1/3", e[e.resmom_q > 2 / 3]),
        ("残差动量 最低1/3", e[e.resmom_q <= 1 / 3]),
        ("行业动量 最强1/3", e[e.sector_mom6_q > 2 / 3]),
        ("彩票型 MAX21>10%", e[e.max21 > 0.10]),
        ("非彩票 MAX21<=10%", e[e.max21 <= 0.10]),
        ("放量 量比>1.5", e[e.vol_ratio > 1.5]),
        ("长盘整后 (距上次新高>120天)", e[e.days_since_high > 120]),
        ("历史新高 (数据期内)", e[e.ath == True]),  # noqa: E712
    ]
    q = e[(e.regime == True) & (e.fip_q <= 0.5) & (e.resmom_q > 0.5) & (e.max21 <= 0.10)]  # noqa: E712
    g.append(("组合: 多头+平滑+残差强+非彩票", q))
    return g
