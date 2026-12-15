"""创新高相关因子（全部只用 t 日及以前的数据）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ETFS, SMID_ETFS, load_all_listed, load_constituents, membership_mask

Y = 252  # 一年交易日


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    pc = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - pc).abs(), (low - pc).abs()))
    return tr.rolling(n, min_periods=n).mean()


def sector_returns(ret: pd.DataFrame, stocks: list[str], sectors: pd.Series,
                   fallback: str = "SPY", valid: pd.DataFrame | None = None) -> pd.DataFrame:
    """每只股票所在行业的等权日收益（与 ret[stocks] 同形状）。
    没有行业信息的股票用 fallback（指数ETF）收益代替。valid: 只用这些 股票-日 计算行业均值。"""
    known = [s for s in stocks if s in sectors.index and isinstance(sectors[s], str) and sectors[s]]
    cols = {s: ret[fallback] for s in stocks}
    r = ret if valid is None else ret.where(valid.reindex(columns=ret.columns, fill_value=False))
    for sec, members in sectors.loc[known].groupby(sectors.loc[known]).groups.items():
        sr = r[list(members)].mean(axis=1).fillna(ret[fallback])
        for m in members:
            cols[m] = sr
    return pd.DataFrame(cols, index=ret.index)


def residual_momentum(ret: pd.DataFrame, sret: pd.DataFrame, win: int = Y) -> pd.DataFrame:
    """对行业收益滚动回归后的残差动量 = 残差均值 / 残差标准差（类 t 值）。"""
    x, m = ret[sret.columns], sret
    mx, mm = x.rolling(win, min_periods=win // 2).mean(), m.rolling(win, min_periods=win // 2).mean()
    cov = (x * m).rolling(win, min_periods=win // 2).mean() - mx * mm
    var = (m * m).rolling(win, min_periods=win // 2).mean() - mm * mm
    beta = (cov / var).shift(1)            # 用昨天为止的 beta，避免前视
    resid = x - beta * m
    return resid.rolling(win, min_periods=win // 2).mean() / resid.rolling(win, min_periods=win // 2).std()


def _despike(C, H, L, O):
    """清洗 Yahoo 小盘股常见的单日错误报价：暴涨(跌)>50% 且次日几乎完全回吐。"""
    r = C.pct_change(fill_method=None)
    rn = r.shift(-1)
    spike = ((r > 0.5) & (rn < -0.33)) | ((r < -0.33) & (rn > 0.5))
    O = O.mask(O <= 0)   # Yahoo 偶尔给出 0 开盘价
    return C.mask(spike), H.mask(spike), L.mask(spike), O.mask(spike), int(spike.sum().sum())


SMID_RANK = (500, 3000)   # 按20日成交额排名：剔除前500（大盘股），保留第501-3000名


def build(panel: dict[str, pd.DataFrame], universe: str = "pit") -> dict[str, pd.DataFrame]:
    """universe:
    "current" = 当前标普500成分股（幸存者偏差严重）
    "pit"     = 时点正确的标普500历史成分股
    "smid"    = 中小盘：当前上市的美国普通股中，每天按20日成交额排名第501-3000名（时点正确的规模代理）
    """
    C, H, L, O, V, DV = (panel[k].loc["1998-01-01":] for k in ["close", "high", "low", "open", "volume", "dollar_vol"])
    etfs = [e for e in ETFS + SMID_ETFS if e in C.columns]
    if universe == "smid":
        listed = load_all_listed()
        sectors = listed.set_index("yahoo")["sector"]
        stocks = [s for s in listed["yahoo"] if s in C.columns]
        bench = "IWM"
    else:
        cur = set(load_constituents()["yahoo"])
        sectors = load_constituents().set_index("yahoo")["GICS Sector"]
        stocks = [s for s in C.columns if s not in etfs and (universe == "pit" or s in cur)]
        bench = "SPY"
    # 规模排名要用全部股票（含大盘股）计算，之后再收窄列
    all_stocks = [s for s in C.columns if s not in etfs]
    adv_all = DV[all_stocks].rolling(20, min_periods=15).mean()
    adv_rank = adv_all.rank(axis=1, ascending=False)
    del adv_all
    cols = stocks + etfs
    C, H, L, O, V, DV = (x[cols] for x in (C, H, L, O, V, DV))
    C, H, L, O, n_spikes = _despike(C, H, L, O)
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
    hist_ok = C.shift(Y).notna()
    if universe == "smid":
        rk = adv_rank.reindex(columns=C.columns)
        f["liquid"] = (C > 5) & (f["adv20"] > 1e6) & hist_ok & (rk > SMID_RANK[0]) & (rk <= SMID_RANK[1])
    else:
        f["liquid"] = (C > 5) & (f["adv20"] > 1e7) & hist_ok
    del adv_rank
    if universe == "pit":
        mask, f["membership_info"] = membership_mask(C.index, stocks, C[stocks])
        f["liquid"] = f["liquid"][stocks] & mask
    f["n_spikes"] = n_spikes
    f["bench"] = bench

    base_liq = (C > 5) & (f["adv20"] > 1e6)
    sret = sector_returns(ret, stocks, sectors, fallback=bench, valid=base_liq)
    f["resmom"] = residual_momentum(ret, sret)
    sec_cum = (1 + sret.fillna(0)).cumprod()
    f["sector_mom6"] = sec_cum / sec_cum.shift(126) - 1

    spy = C["SPY"]
    f["regime"] = spy > spy.rolling(200).mean()                          # 大盘多头
    # 只保留个股列（ETF 不参与选股）
    for k, v in f.items():
        if isinstance(v, pd.DataFrame) and k not in ("close", "open", "ret"):
            v = v.reindex(columns=stocks)
            f[k] = v.astype("float32") if v.dtypes.iloc[0].kind == "f" else v
    f["stocks"] = stocks
    return f
