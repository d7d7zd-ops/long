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

CONCLUSION = """## 8. 结论

**资金费套利能稳定赚钱、回撤极小，但收益高度依赖牛市，2022 年以来的年化只有 2%–10%，最近两年已经低于稳定币理财利率。**

1. **主流币期现套利（BTC+ETH 常驻）是最好的基础策略**：2020-01 至 2026-11 年化约 9.7%，最大回撤约 -1.3%。
   但逐年看差别很大：2020 年 17%、2021 年 29%，2022 年以后是 2%–10%，2025 年 3.8%，2026 年（到 11 月）只有 1.9%。
   主流币的资金费已经被大规模基差交易资金压缩，2025-2026 年币安 BTC 年化资金费只有 3%–5%。
2. **山寨轮动：成本决定成败**。原始版（3 日信号）资金费收入不少，但平均持有一周左右就换仓，
   成本每年 6%–9%，扣完以后接近 0 或为负。改成低换手版（7 日信号、更高进场门槛、更晚出场）后，成本降到每年约 2%，
   2020-2026 年化约 6.5%。但 2022 年以来只有约 1%，而且 2025 年因为 HIFI 逼空、FTM 换币、BNX 调整等事件出现亏损。
   **成交额门槛降到 1000 万时，收益没有变高，基差亏损和回撤反而明显变大。**
3. **OKX 的主流币资金费略低于币安**（2022 年以来年化约 3.7%，币安约 4.7%）；两所择优没有带来明显增益。
4. **跨所资金费差**：原始版换手接近每年 100 倍，成本吃掉一切；低换手版 2022 年以来年化约 3.9%。
   但这里没有计算两所永续之间的价差盈亏和资金调拨成本，实际会更低。
5. **最实用的组合**：山寨低换手轮动（Top20、成交额 >5000 万）加上空闲仓位做 BTC/ETH 期现，
   2020-2026 年化约 10.5%，最大回撤约 -1.5%；2022 年以来约 4.7%。用统一账户（现货当保证金）大约可以再乘以 1.33。
6. **真实风险没有体现在回撤里**：交易所倒闭、日内暴涨强平（空头腿单日涨超 30% 出现过几十次）、ADL、下架和换币。
   这些是小概率、大损失事件，一次就可能吃掉好几年的收益。

**一句话**：它是一个"牛市年化 20%–35%、平常年份 2%–10%"的票息型策略，不是稳定的高收益来源。
现阶段（2025-2026）扣除风险后吸引力有限，适合作为组合里低相关的一部分，等资金费再次走高时加大仓位。
"""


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
        f = (p.fb[m] * 365).where(liq[m]).stack().dropna()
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
    # 原始版：3 日信号，年化>20% 进、<5% 出，排名掉出前 2N 出
    # 低换手版：7 日信号，年化>30% 进、<0 才出，排名掉出前 3N 出（减少进出次数，降低成本）
    FAST = dict(win=3, enter=0.20, exit_=0.05, rank_mult=2.0)
    SLOW = dict(win=7, enter=0.30, exit_=0.0, rank_mult=3.0)

    def alt(ex, f, minvol, n=10, cost=COST_ALT, label=None, start=None, rule=FAST):
        elig = spot_ok & age_ok & (p.vol > minvol) & f.notna()
        held, _ = bt._rotation(ann(f, rule["win"]), elig, n, rule["enter"], rule["exit_"], rule["rank_mult"])
        name = label or f"{ex} 山寨轮动 Top{n} (成交额>{minvol / 1e6:.0f}M){'｜低换手' if rule is SLOW else ''}"
        return bt.simulate(p, held, "spot_perp", cost, name, n, funding=f, start=start)

    def best_of_two(rule, n=10):
        """两所择优：每个币选资金费更高的交易所做空永续"""
        sig_b, sig_o = ann(p.fb, rule["win"]), ann(p.fo, rule["win"])
        choose_okx = (sig_o > sig_b.fillna(-np.inf)).fillna(False)
        f_best = p.fo.where(choose_okx.shift(1).fillna(False).astype(bool), p.fb)
        sig_best = sig_b.where(~choose_okx, sig_o)
        elig = spot_ok & age_ok & (p.vol > 5e7)
        held, _ = bt._rotation(sig_best, elig, n, rule["enter"], rule["exit_"], rule["rank_mult"])
        tag = "｜低换手" if rule is SLOW else ""
        return bt.simulate(p, held, "spot_perp", COST_ALT, f"两所择优 山寨轮动 Top{n} (>50M){tag}", n,
                           funding=f_best, start=okx_start)

    R["币安 轮动 50M"] = alt("币安", p.fb, 5e7)
    R["币安 轮动 10M"] = alt("币安", p.fb, 1e7)
    R["OKX 轮动 50M"] = alt("OKX", p.fo, 5e7, start=okx_start)
    R["两所择优 轮动"] = best_of_two(FAST)
    R["币安 轮动 50M 低换手"] = alt("币安", p.fb, 5e7, rule=SLOW)
    R["币安 轮动 10M 低换手"] = alt("币安", p.fb, 1e7, rule=SLOW)
    R["OKX 轮动 50M 低换手"] = alt("OKX", p.fo, 5e7, start=okx_start, rule=SLOW)
    R["两所择优 轮动 低换手"] = best_of_two(SLOW)

    # ---- 3. 跨所资金费差（永续对冲，方向在进场时固定） ----
    elig_pp = (p.vol > 5e7) & p.fo.notna() & p.fb.notna() & age_ok

    def xex(win, enter, exit_, rank_mult, tag):
        held, d = bt._rotation(ann(p.fo - p.fb, win), elig_pp, 10, enter, exit_, rank_mult, signed=True)
        return bt.simulate(p, held, "perp_perp", COST_PP, f"跨所资金费差 Top10{tag}", 10, direction=d,
                           start=okx_start)       # 方向 +1：做空 OKX、做多币安

    R["跨所资金费差"] = xex(3, 0.15, 0.05, 2.0, "")
    R["跨所资金费差 低换手"] = xex(7, 0.25, 0.0, 3.0, "｜低换手")

    # ---- 4. 成本敏感性 ----
    R["低换手 低成本"] = alt("币安", p.fb, 5e7, cost=0.0020, rule=SLOW, label="币安 轮动 50M 低换手｜低成本 0.20%")
    R["低换手 高成本"] = alt("币安", p.fb, 5e7, cost=0.0060, rule=SLOW, label="币安 轮动 50M 低换手｜高成本 0.60%")
    R["低换手 Top5"] = alt("币安", p.fb, 5e7, n=5, rule=SLOW, label="币安 轮动 50M 低换手｜Top5 集中")
    R["低换手 Top20"] = alt("币安", p.fb, 5e7, n=20, rule=SLOW, label="币安 轮动 50M 低换手｜Top20 分散")
    # ---- 5. 实用组合：山寨轮动 + 空闲仓位做 BTC/ETH 期现（资金不闲置） ----
    def combo(alt_key, n, label):
        a, m = R[alt_key], R["币安 BTC+ETH 常驻"]
        idle = (1 - a.n_pos / n).reindex(a.pnl.index).fillna(1.0)
        pnl = a.pnl + idle * m.pnl.reindex(a.pnl.index).fillna(0)
        comp = a.comp + m.comp.reindex(a.pnl.index).fillna(0).mul(idle, axis=0)
        return bt.Result(label, pnl, comp, a.n_pos, a.turnover, a.vol_held, a.max_up_day, a.n_up30)

    R["组合 50M"] = combo("币安 轮动 50M 低换手", 10, "组合: 币安山寨轮动(>50M,低换手) + 空位做BTC/ETH")
    R["组合 Top20"] = combo("低换手 Top20", 20, "组合: 币安山寨轮动(Top20,低换手) + 空位做BTC/ETH")
    print(f"sims done {time.time() - t0:.0f}s")

    main_keys = ["币安 BTC+ETH 常驻", "OKX BTC+ETH 常驻", "币安 BTC+ETH 择时",
                 "币安 轮动 50M", "币安 轮动 50M 低换手", "币安 轮动 10M", "币安 轮动 10M 低换手",
                 "OKX 轮动 50M", "OKX 轮动 50M 低换手", "两所择优 轮动", "两所择优 轮动 低换手",
                 "跨所资金费差", "跨所资金费差 低换手", "组合 50M", "组合 Top20"]
    sens_keys = ["币安 轮动 50M 低换手", "低换手 低成本", "低换手 高成本", "低换手 Top5", "低换手 Top20"]
    perf_all = pd.DataFrame([bt.perf(R[k]) for k in main_keys])
    perf_sens = pd.DataFrame([bt.perf(R[k]) for k in sens_keys])
    # 同一窗口（OKX 有数据以后）比较
    common = {k: bt.Result(r.name, r.pnl.loc[okx_start:], r.comp.loc[okx_start:], r.n_pos.loc[okx_start:],
                           r.turnover, r.vol_held, r.max_up_day, r.n_up30) for k, r in R.items()}
    perf_common = pd.DataFrame([bt.perf(common[k]) for k in main_keys])
    yr_keys = ["币安 BTC+ETH 常驻", "OKX BTC+ETH 常驻", "币安 轮动 50M 低换手", "币安 轮动 10M 低换手",
               "两所择优 轮动 低换手", "跨所资金费差 低换手", "组合 Top20"]
    yr = bt.yearly([R[k] for k in yr_keys]).reset_index().rename(columns={"index": "年份"})
    t_major, t_xs = describe_funding(p)

    num = ("Sharpe", "平均持仓数", "年换手(倍)", "持仓币成交额中位数(百万U)", "单日涨>30%次数",
           "币安币种数(成交额>5000万)")
    keep = ["策略", "年化收益", "年化波动", "Sharpe", "最大回撤", "最差单日", "亏损天数占比", "平均持仓数", "年换手(倍)"]
    decomp = ["策略", "资金费/年", "基差/年", "成本/年", "年化收益"]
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
        "- **轮动规则**：每天收盘后按过去几天的平均资金费（年化）排名，选前 N 个币，每个币固定 1/N 仓位，空位放现金（不计利息）。"
        "**原始版**：3 日均值，年化 >20% 进场，<5% 或排名掉出前 2N 出场。"
        "**低换手版**：7 日均值，年化 >30% 进场，<0 或排名掉出前 3N 才出场。\n"
        "- **跨所资金费差**：在资金费高的交易所做空、低的交易所做多，方向在进场时固定；原始版 3 日差 >15% 进场，"
        "低换手版 7 日差 >25% 进场、差值反向才出场。\n"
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
        "## 4. 收益从哪来：资金费 / 基差 / 成本（年化，按占用资金）\n",
        fmt(perf_all[decomp], num), "\n",
        "## 5. 逐年收益（2026 年只到 11 月底）\n", fmt(yr), "\n",
        "## 6. 容量与尾部风险\n",
        "成交额中位数：持仓币种的永续 30 日平均成交额。按每个币不超过日成交额 0.2%–0.5% 估算容量。"
        "**单日涨>30%次数**：空头腿单日上涨超过 30% 的次数。3 倍杠杆的空头在不补保证金的情况下会被强平，"
        "机器人必须能自动补保证金。\n",
        fmt(perf_all[risk], num), "\n",
        "## 7. 成本与集中度敏感性（币安山寨轮动低换手版，成交额>5000万）\n",
        fmt(perf_sens[keep], num), "\n",
        CONCLUSION,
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
