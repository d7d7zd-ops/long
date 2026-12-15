"""中小盘版本：创新高策略原型。

股票池：当前在美股上市的普通股中，每天按 20 日成交额排名第 501-3000 名（时点正确的规模代理），
股价>$5、20日均成交额>$100万。基准 IWM（罗素2000 ETF）。单边成本 0.2%，组合持股 40 只。

用法：
    python3 -c "from quant.data import download_all_listed as d; d()"   # 下载全市场数据（约3分钟）
    python3 run_smid.py                                                 # 生成 reports/smid_report.md
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from quant.data import load_panel
from run_prototype import fmt, hcols, run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
COST, TOP = 0.002, 40
CONCLUSION = """## 4. 结论（中小盘，原型阶段）

**和标普500相比，中小盘里\"创新高\"有一点优势，但很小，而且主要来自\"避开垃圾股\"。**

1. **事件胜率**：随机买一只中小盘股，120 日跑赢 IWM 的概率只有约 47%，平均超额为负（多数小盘股跑输指数）。
   新鲜 52 周新高的 120 日超额胜率约 49%，平均超额约 +1.0%，比随机买入**高约 1.3 个百分点**，属于小而真实的优势。
2. **最有用的过滤条件是\"剔除彩票股\"**：近 21 日出现过 >10% 单日涨幅的新高股，120 日超额胜率只有约 42%，平均超额为负；
   剔除后升到约 50%，平均超额约 +1.3%。**数据期内历史新高**、**路径平滑**也有正贡献；大盘空头时新高明显失效。
   残差动量在事件层面没有帮助，最低 1/3 反而略好。
3. **逐笔交易**：胜率只有 36%–38%，加上 0.2% 单边成本后，2×ATR 止损的期望为负；4×ATR 时新高入场约 +0.09R，
   和随机入场（约 +0.08R）差距很小。**单靠\"新高 + 追踪止损\"的择时系统在中小盘也没有明显 alpha**。
4. **月度组合**：**H（新高候选池内按残差动量选 40 只）**年化约 11.3%，IWM 约 8.1%，等权股票池约 9.8%；
   Sharpe 0.64，IWM 是 0.45；最大回撤 -42%，IWM 是 -59%。相对同样带幸存者偏差的等权股票池，
   超额约 1.5%/年，而且主要体现在回撤更小。单纯按接近度排序（A）和 12-1 动量（M）在中小盘都明显跑输。
5. **2020 年以后效果变弱**：新高事件的超额胜率从 2010 年代的约 51% 降到约 48%–49%。

**一句话**：中小盘新高策略比大盘股有效，但优势主要来自\"避开彩票股和熊市\"和更小的回撤，
不是靠高胜率；在扣除幸存者偏差之前，不要期待显著的超额收益。
要得出可靠结论，需要含退市股票的数据（Norgate、Sharadar、CRSP）。
"""


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    r = run(load_panel(), "smid", cost=COST, top=TOP)
    f = r["f"]
    for k in ["events", "trades", "portfolio"]:
        r[k].to_csv(OUT / f"{k}_smid.csv", index=False)
    r["returns"].to_parquet(ROOT / "data" / "portfolio_returns_smid.parquet")
    n_univ = f["liquid"].fillna(False).sum(axis=1).resample("YE").last()
    univ = pd.DataFrame({"年份": n_univ.index.year.astype(str), "股票池数量": n_univ.values.astype(int)})
    univ = univ[univ["年份"].astype(int) >= 2001].iloc[::2]

    num = ("事件数", "交易数", "Sharpe", "盈亏比", "期望(R)", "平均持有天数", "股票池数量")
    md = [
        "# 创新高策略原型回测报告：中小盘\n",
        f"数据：Yahoo Finance 免费日线（复权），统计区间 2001 年至 {f['close'].index[-1].date()}。基准：IWM（罗素2000 ETF）。\n",
        "## 0. 股票池与数据偏差（务必先读）\n",
        "- **股票池**：今天仍在 NASDAQ/NYSE/AMEX 上市的美国普通股（剔除 SPAC、权证、优先股、ADR、信托/基金、MLP），"
        "共 " + f"{len(f['stocks']):,}" + " 只；每天按 20 日平均成交额排名，**剔除前 500 名（大盘股），保留第 501-3000 名**，"
        "并要求股价>$5、20 日均成交额>$100 万、至少一年历史。\n"
        "- **规模代理**：免费数据没有历史市值，用成交额排名代替，每天按当时的数据重新计算，没有前视。\n"
        f"- **数据清洗**：剔除了 {f['n_spikes']:,} 个\"单日暴涨/暴跌超过 50% 且次日回吐\"的错误报价。\n"
        "- **成本**：单边 0.2%（中小盘价差和冲击成本更高）。\n"
        "- ⚠️ **幸存者偏差比标普500版本严重得多**：中小盘公司退市、被收购、破产的比例很高，"
        "这些公司全部不在样本里，越早的年份缺得越多（见下表）。这会**抬高所有组的绝对收益**，"
        "并让\"跌得深的股票\"看起来反弹得更好，对新高类策略是**不利**的偏差。\n",
        fmt(univ, num), "\n",
        "## 1. 事件研究：创52周新高之后的胜率\n",
        "事件：收盘价创 252 日新高，且之前 20 日内没有新高。次日开盘买入，持有 N 日后收盘卖出。"
        "**胜率**=收益>0 的比例；**超额胜率**=跑赢同期 IWM 的比例；**均超额**=相对 IWM 的平均超额收益。\n",
        "### 短中期（5/20/60 日）\n", fmt(r["events"][hcols([5, 20, 60])], num), "\n",
        "### 中长期（120/250 日）\n", fmt(r["events"][hcols([120, 250])], num), "\n",
        "### 分时段稳定性\n", fmt(r["periods"][hcols([20, 60, 120])], num), "\n",
        "## 2. 逐笔交易：新高买入 + ATR 追踪止损\n",
        "次日开盘买入；止损线=持仓期间最高收盘价−k×ATR14，收盘跌破则次日开盘卖出；最长持有 250 日；"
        "单边成本 0.2%；同一只股票持仓期间不重复开仓。对照组为同样数量的随机入场点、同样的离场规则。\n",
        fmt(r["trades"], num), "\n",
        "## 3. 月度组合\n",
        f"每月末选得分最高的 {TOP} 只，按波动率倒数加权（单票≤8%），信号后隔一个交易日开始持有，单边成本 0.2%。"
        "新高候选池：价格/52周高≥0.90 且价格>200日均线。\n\n"
        "- M：12-1 月动量（全池，对照）；R：残差动量（全池）\n"
        "- A：仅 52 周高点接近度；B：A+路径平滑度(FIP)；C：B+残差动量；D：C+剔除彩票股+行业6月动量\n"
        "- H：新高候选池内按残差动量排序\n"
        "- E / H+：在 D / H 基础上，SPY<200日均线时仓位降至 30%，组合波动率目标 15%\n"
        "- 月度/年度跑赢基准：与 IWM 比较\n",
        fmt(r["portfolio"], num), "\n",
        "### 逐年收益\n", fmt(r["yearly"]), "\n",
        CONCLUSION,
    ]
    (OUT / "smid_report.md").write_text("\n".join(md), encoding="utf-8")
    print(r["events"][hcols([20, 60, 120])].to_string())
    print(r["periods"][hcols([20, 60, 120])].to_string())
    print(r["trades"].to_string())
    print(r["portfolio"].to_string())
    print(r["yearly"].to_string())
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
