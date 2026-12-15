"""月度调仓组合回测：按"新高质量"综合得分选股。

时序：月末收盘计算信号 → 隔一个交易日开始持有（保守，避免前视）。
成本：单边 cost × 换手。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def scores(f: dict, variant: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (得分, 可选池掩码)"""
    base = f["liquid"].fillna(False) & (f["prox"] >= 0.90) & f["above200"].fillna(False)
    # 很多股票接近度都等于1（正好在新高），用 12-1 动量做微小的平局打破
    prox = _rank(f["prox"].where(base) + 1e-4 * _rank(f["mom12_1"].where(base)).fillna(0))
    liq = f["liquid"].fillna(False)
    if variant == "M_12-1动量(对照)":
        return _rank(f["mom12_1"].where(liq)), liq
    if variant == "R_残差动量(全池)":
        return _rank(f["resmom"].where(liq)), liq
    if variant == "H_新高池内按残差动量":
        return _rank(f["resmom"].where(base)), base
    if variant == "A_仅接近度":
        return prox, base
    s = prox + _rank((-f["fip"]).where(base))
    if variant == "B_+路径平滑":
        return s, base
    s = s + _rank(f["resmom"].where(base))
    if variant == "C_+残差动量":
        return s, base
    pool = base & (f["max21"] <= 0.10)
    s = s.where(pool) + _rank(f["sector_mom6"].where(pool))
    return s, pool  # D/E 共用


def backtest(f: dict, variant: str, top: int = 25, cost: float = 0.001,
             regime: bool = False, vol_target: float | None = None,
             start: str = "2001-01-01") -> pd.Series:
    stocks = f["stocks"]
    ret = f["ret"][stocks].loc[start:].fillna(0.0)
    sc, pool = scores(f, variant)
    sc = sc.loc[start:]
    month_end = sc.index.to_series().groupby(sc.index.to_period("M")).max().values
    w = pd.DataFrame(np.nan, index=sc.index, columns=stocks)
    for d in month_end:
        row = sc.loc[d].dropna()
        if len(row) == 0:
            w.loc[d] = 0.0
            continue
        pick = row.nlargest(top).index
        inv = 1 / f["vol60"].loc[d, pick].clip(lower=0.1)        # 波动率倒数加权
        ww = (inv / inv.sum()).clip(upper=0.08)
        ww = ww / ww.sum()
        w.loc[d] = 0.0
        w.loc[d, pick] = ww
    w = w.ffill().fillna(0.0)
    # 原型简化：月内保持目标权重（忽略价格漂移）
    held = w.shift(2).fillna(0.0)                       # 信号日后隔1个交易日开始持有
    gross = (held * ret).sum(axis=1)
    scale = pd.Series(1.0, index=w.index)
    if regime:                                          # 大盘空头时仓位降到 30%
        reg = f["regime"].reindex(w.index).shift(2).fillna(True).astype(bool)
        scale = scale.where(reg, 0.3)
    if vol_target:                                      # 用昨天为止的已实现波动率缩放
        rv = gross.rolling(63, min_periods=20).std().shift(1) * np.sqrt(252)
        scale = scale * (vol_target / rv).clip(upper=1.0).fillna(1.0)
    eff = held.mul(scale, axis=0)
    turnover = eff.diff().abs().sum(axis=1).fillna(0.0)
    return gross * scale - turnover * cost


def benchmark_ew(f: dict, start: str = "2001-01-01") -> pd.Series:
    stocks = f["stocks"]
    r = f["ret"][stocks].loc[start:]
    return r.where(f["liquid"][stocks].shift(1).loc[start:].fillna(False)).mean(axis=1).fillna(0)


def perf(r: pd.Series, spy: pd.Series, label: str) -> dict:
    """spy: 基准日收益（SPY 或 IWM）"""
    r = r.dropna()
    spy = spy.reindex(r.index).fillna(0)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    m = (1 + r).resample("ME").prod() - 1
    ms = (1 + spy).resample("ME").prod() - 1
    y = (1 + r).resample("YE").prod() - 1
    ys = (1 + spy).resample("YE").prod() - 1
    return {
        "策略": label,
        "年化收益": eq.iloc[-1] ** (1 / yrs) - 1,
        "年化波动": r.std() * np.sqrt(252),
        "Sharpe": r.mean() / r.std() * np.sqrt(252),
        "最大回撤": (eq / eq.cummax() - 1).min(),
        "月度胜率(>0)": (m > 0).mean(),
        "月度跑赢基准": (m > ms).mean(),
        "年度跑赢基准": (y > ys).mean(),
    }
