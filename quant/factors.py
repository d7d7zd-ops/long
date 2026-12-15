"""创新高相关因子（全部只用 t 日及以前的数据）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ETFS, load_constituents, membership_mask

Y = 252  # 一年交易日


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    pc = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - pc).abs(), (low - pc).abs()))
    return tr.rolling(n, min_periods=n).mean()


def sector_returns(ret: pd.DataFrame, stocks: list[str]) -> pd.DataFrame:
    """每只股票所在 GICS 行业的等权日收益（与 ret[stocks] 同形状）。
    已移出指数的公司没有行业信息，用 SPY 收益代替。"""
    cons = load_constituents().set_index("yahoo")["GICS Sector"]
    known = [s for s in stocks if s in cons.index]
    out = pd.DataFrame({s: ret["SPY"] for s in stocks}, index=ret.index)
    for sec, members in cons.loc[known].groupby(cons.loc[known]).groups.items():
        sr = ret[list(members)].mean(axis=1)
        for m in members:
            out[m] = sr
    return out


def residual_momentum(ret: pd.DataFrame, sret: pd.DataFrame, win: int = Y) -> pd.DataFrame:
    """对行业收益滚动回归后的残差动量 = 残差均值 / 残差标准差（类 t 值）。"""
    x, m = ret[sret.columns], sret
    mx, mm = x.rolling(win, min_periods=win // 2).mean(), m.rolling(win, min_periods=win // 2).mean()
    cov = (x * m).rolling(win, min_periods=win // 2).mean() - mx * mm
    var = (m * m).rolling(win, min_periods=win // 2).mean() - mm * mm
    beta = (cov / var).shift(1)            # 用昨天为止的 beta，避免前视
    resid = x - beta * m
    return resid.rolling(win, min_periods=win // 2).mean() / resid.rolling(win, min_periods=win // 2).std()


def build(panel: dict[str, pd.DataFrame], universe: str = "pit") -> dict[str, pd.DataFrame]:
    """universe: "current" = 当前成分股（幸存者偏差严重）；"pit" = 时点正确的历史成分股。"""
    C, H, L, O, V, DV = (panel[k].loc["1998-01-01":] for k in ["close", "high", "low", "open", "volume", "dollar_vol"])
    cur = set(load_constituents()["yahoo"])
    stocks = [s for s in C.columns if s not in ETFS and (universe == "pit" or s in cur)]
    ret = C.pct_change(fill_method=None)
    f: dict[str, pd.DataFrame] = {"close": C, "open": O, "ret": ret}

    prior_hi = C.shift(1).rolling(Y - 1, min_periods=Y - 1).max()
    f["prox"] = C / C.rolling(Y, min_periods=Y).max()                     # 52周高点接近度
    f["new_high"] = C > prior_hi                                           # 收盘创52周新高
    f["ath"] = C >= C.cummax() * 0.9999                                    # 数据期内历史新高
    # 距上一次52周新高的天数（衡量"盘整时长"）
    nh = f["new_high"].fillna(False)
    day_idx = pd.DataFrame(np.arange(len(C))[:, None].repeat(C.shape[1], 1), index=C.index, columns=C.columns)
    last_nh = day_idx.where(nh).shift(1).ffill()
    f["days_since_high"] = day_idx - last_nh

    # Frog-in-the-Pan 路径平滑度：越负越平滑
    pos = (ret > 0).astype(float).where(ret.notna()).rolling(Y, min_periods=Y // 2).mean()
    neg = (ret < 0).astype(float).where(ret.notna()).rolling(Y, min_periods=Y // 2).mean()
    pret = C / C.shift(Y) - 1
    f["fip"] = np.sign(pret) * (neg - pos)

    f["mom12_1"] = C.shift(21) / C.shift(Y) - 1
    f["max21"] = ret.rolling(21, min_periods=15).max()                     # 彩票特征
    f["vol_ratio"] = V / V.rolling(50, min_periods=40).mean().shift(1)
    f["ma200"] = C.rolling(200, min_periods=200).mean()
    f["above200"] = C > f["ma200"]
    f["vol60"] = ret.rolling(60, min_periods=40).std() * np.sqrt(Y)
    f["atr14"] = atr(H, L, C)
    f["adv20"] = DV.rolling(20, min_periods=15).mean()
    f["liquid"] = (C > 5) & (f["adv20"] > 1e7) & C.shift(Y).notna()
    if universe == "pit":
        mask, f["membership_info"] = membership_mask(C.index, stocks, C[stocks])
        f["liquid"] = f["liquid"][stocks] & mask

    sret = sector_returns(ret, stocks)
    f["resmom"] = residual_momentum(ret, sret)
    sec_cum = (1 + sret.fillna(0)).cumprod()
    f["sector_mom6"] = sec_cum / sec_cum.shift(126) - 1

    spy = C["SPY"]
    f["regime"] = spy > spy.rolling(200).mean()                          # 大盘多头
    # 只保留个股列（ETF 不参与选股）
    for k, v in f.items():
        if isinstance(v, pd.DataFrame) and k not in ("close", "open", "ret"):
            f[k] = v.reindex(columns=stocks)
    f["stocks"] = stocks
    return f
