"""事件研究：创52周新高之后 N 日的胜率与收益。

入场：事件日(t) 次日开盘价；出场：t+h 日收盘价。
胜率(绝对)：收益>0 的比例；胜率(超额)：跑赢同期 SPY 的比例。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = [5, 20, 60, 120, 250]


def forward_returns(C: pd.DataFrame, O: pd.DataFrame, h: int) -> pd.DataFrame:
    """t 日信号 → t+1 开盘买入 → t+h 收盘卖出"""
    return C.shift(-h) / O.shift(-1) - 1


def build_events(f: dict, fresh_gap: int = 20, start: str = "2000-01-01") -> pd.DataFrame:
    stocks = f["stocks"]
    C, O = f["close"], f["open"]
    nh = f["new_high"].fillna(False) & f["liquid"].fillna(False)
    # "新鲜"新高：之前 fresh_gap 天内没有出现过新高，避免同一段上涨重复计数
    recent = f["new_high"].fillna(False).astype(int).shift(1).rolling(fresh_gap, min_periods=1).sum()
    ev = nh & (recent == 0)
    ev = ev.loc[start:]

    cols = ["prox", "fip", "resmom", "max21", "vol_ratio", "days_since_high", "sector_mom6",
            "above200", "ath", "vol60", "mom12_1"]
    stacked = ev.stack()
    idx = stacked[stacked].index
    df = pd.DataFrame(index=idx)
    for c in cols:
        df[c] = f[c].stack(future_stack=True).reindex(idx).values
    df["regime"] = f["regime"].reindex(idx.get_level_values(0)).values
    for h in HORIZONS:
        fr = forward_returns(C[stocks], O[stocks], h)
        spy = forward_returns(C[["SPY"]], O[["SPY"]], h)["SPY"]
        df[f"r{h}"] = fr.stack(future_stack=True).reindex(idx).values
        df[f"x{h}"] = df[f"r{h}"] - spy.reindex(idx.get_level_values(0)).values
    df.index.names = ["date", "sym"]
    return df


def baseline(f: dict, start: str = "2000-01-01") -> dict:
    """无条件基准：所有满足流动性条件的 股票-日 随机入场。"""
    stocks = f["stocks"]
    C, O = f["close"], f["open"]
    liq = f["liquid"].loc[start:].fillna(False)
    out = {}
    for h in HORIZONS:
        fr = forward_returns(C[stocks], O[stocks], h).loc[start:]
        spy = forward_returns(C[["SPY"]], O[["SPY"]], h)["SPY"].loc[start:]
        r = fr.where(liq).stack().dropna()
        x = (fr.sub(spy, axis=0)).where(liq).stack().dropna()
        out[h] = dict(win=(r > 0).mean(), xwin=(x > 0).mean(), mean=r.mean(), xmean=x.mean(), n=len(r))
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
    """各种"新高质量"条件下的分组。分位数按年内横截面计算，避免用到未来分布。"""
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
