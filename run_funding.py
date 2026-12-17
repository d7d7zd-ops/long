"""资金费套利回测：币安 + OKX。

用法：
    python3 -m crypto.data        # 下载数据（首次，约 10-20 分钟）
    python3 run_funding.py        # 生成 reports/funding_report.md
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from crypto import backtest as bt
from run_prototype import fmt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
MAJORS = ["BTC", "ETH"]
# 成本（每单位名义换手，含两条腿的手续费和滑点）
COST_MAJOR = 0.0017     # 现货吃单 0.10% + 永续吃单 0.05% + 滑点 0.02%
COST_ALT = 0.0035       # 同上手续费 + 两条腿各 0.10% 滑点
COST_PP = 0.0020        # 两所永续吃单各 0.05% + 两条腿各 0.05% 滑点


def ann(x: pd.DataFrame, win: int) -> pd.DataFrame:
    """日度资金费 → 滚动均值年化"""
    return x.rolling(win, min_periods=win).mean() * 365


def describe_funding(p: bt.Panels) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for ex, f in [("币安", p.fb), ("OKX", p.fo)]:
        for c in MAJORS:
            s = f[c].dropna()
            for y, g in s.groupby(s.index.year):
                rows.append({"交易所": ex, "币种": c, "年份": str(y), "年化资金费": g.mean() * 365,
                             "资金费为负的天数占比": (g < 0).mean()})
    t1 = pd.DataFrame(rows).pivot_table(index=["年份"], columns=["交易所", "币种"], values="年化资金费")
    t1.columns = [f"{a}{b}" for a, b in t1.columns]
    liq = p.vol > 5e7
    rows = []
    for y in sorted(set(p.fb.index.year)):
        m = p.fb.index.year == y
        f = (p.fb[m] * 365).where(liq[m]).stack()
        rows.append({"年份": str(y), "币安币种数(成交额>5000万)": int(liq[m].any().sum()),
                     "币日中位年化资金费": f.median(), "年化>20%的币日占比": (f > 0.2).mean(),
                     "年化>50%的币日占比": (f > 0.5).mean(), "年化<0的币日占比": (f < 0).mean()})
    return t1.reset_index(), pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    p = bt.load_panels()
    print(f"panels {p.pr.shape} in {time.time() - t0:.0f}s; dates {p.pr.index[0].date()}..{p.pr.index[-1].date()}")
    okx_start = p.fo.dropna(how="all").index[0]
    spot_ok = p.sr.notna() & p.pr.notna()
    age_ok = p.age > 30
    R: dict[str, bt.Result] = {}

    # ---- 1. 主流币常驻 / 择时 ----
    maj = pd.DataFrame(False, index=p.pr.index, columns=p.pr.columns)
    maj[MAJORS] = True
    R["币安 BTC+ETH 常驻"] = bt.simulate(p, maj, "spot_perp", COST_MAJOR, "币安 BTC+ETH 常驻", 2, funding=p.fb)
    R["OKX BTC+ETH 常驻"] = bt.simulate(p, maj & p.fo.notna(), "spot_perp", COST_MAJOR, "OKX BTC+ETH 常驻", 2,
                                       funding=p.fo, start=okx_start)
    on = maj & (ann(p.fb, 7) > 0.05)
    R["币安 BTC+ETH 择时"] = bt.simulate(p, on, "spot_perp", COST_MAJOR, "币安 BTC+ETH 择时(7日年化>5%才持有)", 2,
                                       funding=p.fb)

    # ---- 2. 山寨轮动（期现） ----
    def alt(ex, f, minvol, n=10, enter=0.20, exit_=0.05, cost=COST_ALT, label=None, start=None):
        elig = spot_ok & age_ok & (p.vol > minvol) & f.notna()
        held = bt._rotation(ann(f, 3), elig, n, enter, exit_)
        name = label or f"{ex} 山寨轮动 Top{n} (成交额>{minvol / 1e6:.0f}M)"
        return bt.simulate(p, held, "spot_perp", cost, name, n, funding=f, start=start)

    R["币安 轮动 50M"] = alt("币安", p.fb, 5e7)
    R["币安 轮动 10M"] = alt("币安", p.fb, 1e7)
    R["OKX 轮动 50M"] = alt("OKX", p.fo, 5e7, start=okx_start)
    # 两所择优：每个币选资金费更高的交易所做空永续
    sig_b, sig_o = ann(p.fb, 3), ann(p.fo, 3)
    choose_okx = (sig_o > sig_b.fillna(-np.inf)).fillna(False)
    f_best = p.fo.where(choose_okx.shift(1).fillna(False).astype(bool), p.fb)
    sig_best = sig_b.where(~choose_okx, sig_o)
    elig = spot_ok & age_ok & (p.vol > 5e7)
    held = bt._rotation(sig_best, elig, 10, 0.20, 0.05)
    R["两所择优 轮动"] = bt.simulate(p, held, "spot_perp", COST_ALT, "两所择优 山寨轮动 Top10 (>50M)", 10,
                                   funding=f_best, start=okx_start)

    # ---- 3. 跨所资金费差（永续对冲） ----
    diff = ann(p.fo - p.fb, 3)
    elig_pp = (p.vol > 5e7) & p.fo.notna() & p.fb.notna() & age_ok
    held_pp = bt._rotation(diff.abs(), elig_pp, 10, 0.15, 0.05)
    direction = np.sign(diff).where(held_pp, 0.0)     # +1：做空 OKX、做多币安
    R["跨所资金费差"] = bt.simulate(p, held_pp, "perp_perp", COST_PP, "跨所资金费差 Top10 (币安 vs OKX)", 10,
                                  direction=direction, start=okx_start)

    # ---- 4. 成本敏感性 ----
    R["币安 轮动 50M 低成本"] = alt("币安", p.fb, 5e7, cost=0.0020, label="币安 轮动 50M｜低成本 0.20%")
    R["币安 轮动 50M 高成本"] = alt("币安", p.fb, 5e7, cost=0.0060, label="币安 轮动 50M｜高成本 0.60%")
    R["币安 轮动 50M Top5"] = alt("币安", p.fb, 5e7, n=5, label="币安 轮动 50M｜Top5 集中")
    print(f"sims done {time.time() - t0:.0f}s")

    main_keys = ["币安 BTC+ETH 常驻", "OKX BTC+ETH 常驻", "币安 BTC+ETH 择时", "币安 轮动 50M", "币安 轮动 10M",
                 "OKX 轮动 50M", "两所择优 轮动", "跨所资金费差"]
    sens_keys = ["币安 轮动 50M", "币安 轮动 50M 低成本", "币安 轮动 50M 高成本", "币安 轮动 50M Top5"]
    perf_all = pd.DataFrame([bt.perf(R[k]) for k in main_keys])
    perf_sens = pd.DataFrame([bt.perf(R[k]) for k in sens_keys])
    # 同一窗口（OKX 有数据以后）比较
    common = {k: bt.Result(r.name, r.pnl.loc[okx_start:], r.n_pos.loc[okx_start:], r.turnover, r.vol_held,
                           r.max_up_day, r.n_up30) for k, r in R.items()}
    perf_common = pd.DataFrame([bt.perf(common[k]) for k in main_keys])
    yr = bt.yearly([R[k] for k in main_keys]).reset_index().rename(columns={"index": "年份"})
    t_major, t_xs = describe_funding(p)

    num = ("Sharpe", "平均持仓数", "年换手(倍)", "持仓币成交额中位数(百万U)", "单日涨>30%次数",
           "币安币种数(成交额>5000万)")
    keep = ["策略", "年化收益", "年化波动", "Sharpe", "最大回撤", "最差单日", "亏损天数占比", "平均持仓数", "年换手(倍)"]
    risk = ["策略", "持仓币成交额中位数(百万U)", "空头腿最大单日涨幅", "单日涨>30%次数"]
    end = p.pr.index[-1].date()
    md = [
        "# 资金费套利回测：币安 + OKX\n",
        f"数据：币安官方历史数据（{p.pr.index[0].date()} 至 {end}），OKX 每日资金费文件（{okx_start.date()} 至 {end}）。"
        f"共 {p.pr.shape[1]} 个同时有币安现货和 U本位永续的币种。\n",
        "## 0. 口径与假设（务必先读）\n",
        "- **期现套利**：做多现货 + 做空等量永续。每日收益 = 资金费 + (现货收益 − 永续收益)，后者就是基差变化的盈亏，用币安日线收盘价计算。\n"
        "- **收益按占用资金计算**：期现套利每 1 份名义占用 1.33 份资金（现货 1 + 永续 3 倍杠杆保证金 1/3）；"
        "如果用统一账户（现货可直接当保证金），收益约可**乘以 1.33**。跨所永续对冲两边各 2 倍杠杆，占用 1 份资金。\n"
        "- **轮动规则**：每天收盘后，按过去 3 天的平均资金费（年化）排名，选年化 >20% 的前 N 个币，"
        "持有到年化 <5% 或排名掉出前 2N；每个币固定 1/N 仓位，空位放现金（不计利息）。\n"
        "- **成本**（每单位名义换手）：主流币 0.17%，山寨币 0.35%（手续费按普通用户吃单，加两条腿的滑点），"
        "跨所永续对冲 0.20%。\n"
        "- **OKX 的价格**：没有 OKX 历史价格，OKX 策略的基差盈亏用币安价格代替；跨所对冲两边永续的价差盈亏视为 0。\n"
        "- **没算进去的风险**：交易所倒闭、日内暴涨导致的强平（只能看日线）、自动减仓(ADL)、下架、提币和转账延迟、"
        "资金闲置时的利息（稳定币理财约 3%–5%）。\n"
        "- **幸存者偏差较小**：币安历史数据包含已下架的合约。\n",
        "## 1. 资金费有多少：主流币年化资金费（按年）\n",
        fmt(t_major), "\n",
        "### 全市场（币安，成交额>5000万的币）\n", fmt(t_xs, num), "\n",
        f"## 2. 策略表现：全区间（币安从 {p.pr.index[0].date()}，OKX 相关从 {okx_start.date()}）\n",
        fmt(perf_all[keep], num), "\n",
        f"## 3. 同一区间比较（{okx_start.date()} 至 {end}）\n",
        fmt(perf_common[keep], num), "\n",
        "## 4. 逐年收益\n", fmt(yr), "\n",
        "## 5. 容量与尾部风险\n",
        "成交额中位数：持仓币种的永续 30 日平均成交额。按每个币不超过日成交额 0.2%–0.5% 估算容量。"
        "**单日涨>30%次数**：空头腿单日上涨超过 30% 的次数。3 倍杠杆的空头在不补保证金的情况下会被强平，"
        "机器人必须能自动补保证金。\n",
        fmt(perf_all[risk], num), "\n",
        "## 6. 成本与集中度敏感性（币安山寨轮动，成交额>5000万）\n",
        fmt(perf_sens[keep], num), "\n",
    ]
    (OUT / "funding_report.md").write_text("\n".join(md), encoding="utf-8")
    pd.DataFrame({k: r.pnl for k, r in R.items()}).to_parquet(ROOT / "data" / "crypto" / "funding_pnl.parquet")
    perf_all.to_csv(OUT / "funding_perf.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t_major.to_string()); print(t_xs.to_string())
        print(perf_all.to_string()); print(perf_common[keep].to_string()); print(yr.to_string())
        print(perf_sens[keep].to_string())
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
