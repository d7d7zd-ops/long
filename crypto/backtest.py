"""资金费套利回测（日频）。

收益口径（每单位名义本金，每天）：
  期现套利（做多现货 + 做空永续）：pnl = 资金费 + 现货收益 − 永续收益 − 换手成本
    （现货收益 − 永续收益 = 基差变化带来的盈亏）
  跨所永续对冲（一边做空、一边做多）：pnl = 方向 × (A所资金费 − B所资金费) − 换手成本
    （没有 OKX 历史价格，两所永续之间的价差盈亏视为 0）

时序：第 d-1 日收盘后用截至 d-1 的数据决定仓位，第 d 日持有，赚取第 d 日资金费。
资金效率：
  期现套利：现货 1 + 永续保证金 1/3（3 倍杠杆） = 每 1 单位名义占用 1.33 单位资金
  跨所永续对冲：两边各 2 倍杠杆 = 每 1 单位名义占用 1 单位资金
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import binance_funding, binance_klines, coin_of_binance, okx_funding

CAP_SPOT_PERP = 1 + 1 / 3
CAP_PERP_PERP = 1.0


def _daily_funding(df: pd.DataFrame, coin_fn) -> pd.DataFrame:
    """结算记录 → 日度资金费之和（日期 × 币种）。00:00 结算的那一笔归属前一天。"""
    d = df.copy()
    d["date"] = (d["time"] - pd.Timedelta(minutes=10)).dt.normalize()
    d["coin"] = d["sym"].map(coin_fn)
    g = d.groupby(["date", "coin", "sym"])["rate"].sum().reset_index()
    # 同一币种若有多个合约（如 PEPE 与 1000PEPE），取记录较多的那个
    main = g.groupby(["coin", "sym"]).size().reset_index(name="n").sort_values("n").drop_duplicates("coin", keep="last")
    g = g.merge(main[["coin", "sym"]], on=["coin", "sym"])
    return g.pivot(index="date", columns="coin", values="rate").sort_index()


@dataclass
class Panels:
    fb: pd.DataFrame        # 币安日度资金费
    fo: pd.DataFrame        # OKX 日度资金费
    pr: pd.DataFrame        # 币安永续日收益
    sr: pd.DataFrame        # 币安现货日收益
    vol: pd.DataFrame       # 币安永续 30 日平均成交额（USDT）
    age: pd.DataFrame       # 永续上线天数


def load_panels() -> Panels:
    fb = _daily_funding(binance_funding(), lambda s: coin_of_binance(s)[0])
    fo = _daily_funding(okx_funding(), lambda s: s.split("-")[0])
    um = binance_klines("um", [])
    sp = binance_klines("spot", [])
    um["coin"] = um["sym"].map(lambda s: coin_of_binance(s)[0])
    # 同一币种多个永续合约时，取成交额大的
    main = um.groupby(["coin", "sym"])["quote_vol"].sum().reset_index().sort_values("quote_vol") \
             .drop_duplicates("coin", keep="last")
    um = um.merge(main[["coin", "sym"]], on=["coin", "sym"])
    pc = um.pivot(index="date", columns="coin", values="close").sort_index()
    pv = um.pivot(index="date", columns="coin", values="quote_vol").sort_index()
    sp["coin"] = sp["sym"].str[:-4]
    sc = sp.pivot(index="date", columns="coin", values="close").sort_index()

    idx = pd.date_range(max(fb.index.min(), pc.index.min()), min(fb.index.max(), pc.index.max()))
    coins = sorted(set(pc.columns) & set(sc.columns))
    pc, sc, pv = (x.reindex(index=idx, columns=coins) for x in (pc, sc, pv))
    pr = pc.pct_change(fill_method=None)
    sr = sc.pct_change(fill_method=None)
    # 剔除明显的数据错误（单日涨跌超过 ±80%）
    bad = (pr.abs() > 0.8) | (sr.abs() > 0.8)
    pr, sr = pr.mask(bad), sr.mask(bad)
    vol = pv.rolling(30, min_periods=20).mean()
    age = pc.notna().cumsum()
    fb = fb.reindex(index=idx, columns=coins)
    fo = fo.reindex(index=idx, columns=coins)
    return Panels(fb, fo, pr, sr, vol, age)


@dataclass
class Result:
    name: str
    pnl: pd.Series          # 每日收益（按占用资金）
    comp: pd.DataFrame      # 收益拆分：资金费 / 基差 / 成本
    n_pos: pd.Series        # 每日持仓数量
    turnover: float         # 年化换手（名义/资金）
    vol_held: float         # 持仓币种的 30 日均成交额中位数
    max_up_day: float       # 持仓期间空头腿遇到的最大单日涨幅
    n_up30: int             # 空头腿单日上涨超过 30% 的次数（3 倍杠杆有爆仓风险）


def _rotation(signal: pd.DataFrame, eligible: pd.DataFrame, n: int, enter: float, exit_: float,
              rank_mult: float = 2.0, signed: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每天按信号（signed=True 时按绝对值）排名，选前 n 个且信号 > enter 的币；
    持有到 方向×信号 < exit_ 或排名掉出前 rank_mult×n。方向在进场时确定，持有期间不变。
    返回 (持仓掩码, 方向)；第 d 行 = 第 d 天收盘后决定、第 d+1 天持有。"""
    sig = signal.where(eligible).to_numpy()
    mag = np.abs(sig) if signed else sig
    rank = pd.DataFrame(mag).rank(axis=1, ascending=False).to_numpy()
    H = np.zeros(sig.shape, bool)
    D = np.zeros(sig.shape)
    cur: dict[int, float] = {}
    for i in range(len(sig)):
        s, m, r = sig[i], mag[i], rank[i]
        cur = {j: d for j, d in cur.items() if np.isfinite(s[j]) and d * s[j] > exit_ and r[j] <= rank_mult * n}
        order = np.argsort(-np.nan_to_num(m, nan=-np.inf))
        for j in order:
            if len(cur) >= n or not np.isfinite(m[j]) or m[j] <= enter:
                break
            if j not in cur:
                cur[j] = float(np.sign(s[j])) if signed else 1.0
        for j, d in cur.items():
            H[i, j], D[i, j] = True, d
    return (pd.DataFrame(H, index=signal.index, columns=signal.columns),
            pd.DataFrame(D, index=signal.index, columns=signal.columns))


def simulate(p: Panels, held: pd.DataFrame, kind: str, cost: float, name: str, n: int,
             funding: pd.DataFrame | None = None, direction: pd.DataFrame | None = None,
             start: str | None = None, end: str | None = None) -> Result:
    """held: 持仓掩码（决定日）；每个持仓的名义权重 = 1/n（未用满的仓位放现金）。"""
    w = held.astype(float) / n
    w = w.shift(1).fillna(0.0)                    # 决定日的下一天开始持有
    if kind == "spot_perp":
        fund = (w * funding.fillna(0.0)).sum(axis=1)
        basis = (w * (p.sr.fillna(0.0) - p.pr.fillna(0.0))).sum(axis=1)
        ws = w
        cap = CAP_SPOT_PERP
    else:
        ws = w * direction.shift(1).fillna(0.0)   # 带方向的权重：方向反转 = 平仓再反向开仓
        fund = (ws * (p.fo - p.fb).fillna(0.0)).sum(axis=1)
        basis = fund * 0.0
        cap = CAP_PERP_PERP
    turn = ws.diff().abs().sum(axis=1).fillna(ws.iloc[0].abs().sum())
    comp = pd.DataFrame({"funding": fund, "basis": basis, "cost": -turn * cost}) / cap
    pnl = comp.sum(axis=1)
    sl = slice(start, end)
    pnl, wv, comp = pnl.loc[sl], w.loc[sl], comp.loc[sl]
    ups = p.pr.loc[sl].where(wv > 0) if kind == "spot_perp" else p.pr.loc[sl].abs().where(wv > 0)
    yrs = len(pnl) / 365
    return Result(name, pnl, comp, (wv > 0).sum(axis=1), float(turn.loc[sl].sum() / cap / yrs),
                  float(np.nanmedian(p.vol.loc[sl].where(wv > 0).to_numpy())),
                  float(np.nanmax(ups.to_numpy())) if np.isfinite(ups.to_numpy()).any() else np.nan,
                  int((ups > 0.30).sum().sum()))


def perf(r: Result) -> dict:
    x = r.pnl.dropna()
    eq = (1 + x).cumprod()
    yrs = len(x) / 365
    return {
        "策略": r.name,
        "年化收益": eq.iloc[-1] ** (1 / yrs) - 1,
        "年化波动": x.std() * np.sqrt(365),
        "Sharpe": x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else np.nan,
        "最大回撤": (eq / eq.cummax() - 1).min(),
        "最差单日": x.min(),
        "亏损天数占比": (x < 0).mean(),
        "资金费/年": r.comp["funding"].mean() * 365,
        "基差/年": r.comp["basis"].mean() * 365,
        "成本/年": r.comp["cost"].mean() * 365,
        "平均持仓数": r.n_pos.mean(),
        "年换手(倍)": r.turnover,
        "持仓币成交额中位数(百万U)": r.vol_held / 1e6,
        "空头腿最大单日涨幅": r.max_up_day,
        "单日涨>30%次数": r.n_up30,
    }


def yearly(results: list[Result]) -> pd.DataFrame:
    t = pd.DataFrame({r.name: (1 + r.pnl).resample("YE").prod() - 1 for r in results})
    t.index = t.index.year.astype(str)
    return t
