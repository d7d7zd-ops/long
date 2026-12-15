"""逐笔交易模拟：新高事件次日开盘买入，ATR 追踪止损离场。

- 止损线 = 持仓期间最高收盘价 − k × ATR14（只上移不下移）
- 收盘跌破止损线 → 次日开盘卖出
- 最长持有 max_hold 天
- 同一只股票持仓期间不重复开仓
- 成本：单边 cost（默认 0.1%）
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(ev: pd.DataFrame, f: dict, k_atr: float = 3.0, max_hold: int = 250,
             cost: float = 0.001) -> pd.DataFrame:
    C, O, A = f["close"], f["open"], f["atr14"]
    dates = C.index
    pos_of = {d: i for i, d in enumerate(dates)}
    trades = []
    for sym, g in ev.groupby(level="sym"):
        c, o, a = C[sym].values, O[sym].values, A[sym].values
        busy_until = -1
        for d in g.index.get_level_values("date"):
            t = pos_of[d]
            if t <= busy_until or t + 2 >= len(dates) or np.isnan(o[t + 1]):
                continue
            entry = o[t + 1]
            stop = c[t] - k_atr * a[t]
            peak = c[t]
            exit_i, exit_px, reason = None, None, "open"
            for j in range(t + 1, min(t + 1 + max_hold, len(dates) - 1)):
                if np.isnan(c[j]):
                    continue
                peak = max(peak, c[j])
                if not np.isnan(a[j]):
                    stop = max(stop, peak - k_atr * a[j])
                if c[j] < stop:
                    exit_i, exit_px, reason = j + 1, o[j + 1], "stop"
                    break
            if exit_i is None:  # 到期或数据结束
                exit_i = min(t + max_hold, len(dates) - 1)
                exit_px = c[exit_i]
                reason = "time" if t + max_hold < len(dates) - 1 else "open"
            if np.isnan(exit_px):
                exit_px = c[exit_i - 1] if reason == "stop" else exit_px
            if np.isnan(exit_px):
                continue
            ret = (exit_px * (1 - cost)) / (entry * (1 + cost)) - 1
            r_mult = ret / (k_atr * a[t] / entry)  # 以初始风险(k×ATR)计的 R 倍数
            trades.append(dict(sym=sym, entry_date=dates[t + 1], exit_date=dates[exit_i],
                               entry=entry, exit=exit_px, ret=ret, R=r_mult,
                               days=exit_i - t - 1, reason=reason))
            busy_until = exit_i
    return pd.DataFrame(trades)


def stats(tr: pd.DataFrame, label: str) -> dict:
    tr = tr[tr.reason != "open"]
    w, l = tr[tr.ret > 0], tr[tr.ret <= 0]
    big = tr.ret.nlargest(max(1, len(tr) // 10)).sum() / tr.ret[tr.ret > 0].sum() if len(w) else np.nan
    return {
        "组别": label, "交易数": len(tr), "胜率": len(w) / len(tr),
        "平均盈利": w.ret.mean(), "平均亏损": l.ret.mean(),
        "盈亏比": w.ret.mean() / -l.ret.mean(), "单笔期望": tr.ret.mean(),
        "期望(R)": tr.R.mean(), "平均持有天数": tr.days.mean(),
        "前10%交易贡献盈利占比": big,
    }


def random_entries(f: dict, n: int, start: str = "2001-01-01", seed: int = 0) -> pd.DataFrame:
    """对照组：从满足流动性条件的 股票-日 中随机抽取 n 个入场点。"""
    dates = f["close"].index
    liq = f["liquid"].fillna(False).to_numpy(bool).copy()
    liq[: dates.searchsorted(pd.Timestamp(start))] = False
    liq[-260:] = False
    ri, ci = np.nonzero(liq)
    rng = np.random.default_rng(seed)
    k = np.sort(rng.choice(len(ri), size=min(n, len(ri)), replace=False))
    idx = pd.MultiIndex.from_arrays([dates[ri[k]], np.array(f["stocks"])[ci[k]]], names=["date", "sym"])
    return pd.DataFrame(index=idx)
