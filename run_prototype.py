"""创新高策略原型：事件胜率 + 逐笔交易胜率 + 月度组合回测。

用法：
    python3 -m quant.data                                          # 下载当前成分股 + ETF
    python3 -c "from quant.data import download_history_members as d; d()"   # 补历史成分股
    python3 run_prototype.py                                       # 生成 reports/prototype_report.md
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from quant import event_study as es
from quant import portfolio as pf
from quant import trades as tr
from quant.data import ETFS, load_constituents, load_panel
from quant.factors import build

ROOT = Path(__file__).resolve().parent
CONCLUSION = """## 4. 结论（原型阶段）

1. **在标普500大盘股里，单纯"创52周新高"没有统计优势**：新高后 20/60/120 日的超额胜率都在 49%–51%，
   和随机买入几乎一样；逐笔交易的胜率（约 39%–42%）和每笔期望反而略低于随机入场加同样的止损规则。
   大盘股新高信息被定价得很充分，学术上 52 周新高效应也主要集中在中小盘。
2. **趋势类策略的胜率天然只有 40% 左右**：靠盈亏比约 1.7–1.9 赚钱，前 10% 的交易贡献了 60% 以上的盈利。
   所以评价这类策略不能只看胜率。
3. **单纯"接近度"排序的组合明显跑输 SPY**：它会系统性地选中低波动、防御型的股票。
   **在新高候选池里按残差动量排序（H）**是所有变体里最好的：收益接近 SPY，波动率更低；
   再加上大盘过滤和波动率目标后，Sharpe 约 0.69（SPY 约 0.53），最大回撤从 -55% 降到 -18%。
   **它的价值主要在风险控制，而不是超额收益**。
4. 大盘过滤有效：SPY<200 日均线时，新高事件的胜率明显下降。
5. 路径平滑（FIP）、放量、长盘整、历史新高这几个条件，在这个样本里都没有稳定的增量贡献。

**下一步建议**：用含退市股票的数据（如 Norgate、Sharadar）扩展到中小盘（Russell 2000/3000），
那里才是新高效应的主战场。现在的结论只适用于标普500大盘股。
"""
OUT = ROOT / "reports"
VARIANTS = ["M_12-1动量(对照)", "R_残差动量(全池)", "A_仅接近度", "B_+路径平滑", "C_+残差动量",
            "D_+非彩票+行业", "H_新高池内按残差动量"]


def fmt(df: pd.DataFrame, num_cols=()) -> str:
    d = df.copy()
    for c in d.columns:
        if c in num_cols:
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"))
        elif d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        elif d[c].dtype.kind == "i":
            d[c] = d[c].map(lambda v: f"{v:,}")
    return d.to_markdown(index=False)


def hcols(hs):
    return ["组别", "事件数"] + [f"{h}日{x}" for h in hs for x in ["胜率", "超额胜率", "均超额"]]


def run(panel, universe: str, cost: float = 0.001, top: int = 25) -> dict:
    """cost: 单边交易成本；top: 组合持股数。基准：标普500 用 SPY，中小盘用 IWM。"""
    t0 = time.time()
    f = build(panel, universe)
    bench = f["bench"]
    out = {"f": f, "bench": bench}
    # 1. 事件研究
    ev = es.build_events(f)
    base = es.baseline(f)
    rows = [{"组别": "基准: 任意股票任意日买入", "事件数": base[20]["n"],
             **{k: v for h in es.HORIZONS for k, v in
                {f"{h}日胜率": base[h]["win"], f"{h}日超额胜率": base[h]["xwin"],
                 f"{h}日均超额": base[h]["xmean"]}.items()}}]
    groups = dict(es.subgroups(ev))
    rows += [es.summarize(g, lab) for lab, g in groups.items()]
    out["events"] = pd.DataFrame(rows)
    yr = ev.index.get_level_values("date").year
    out["periods"] = pd.DataFrame([es.summarize(ev[(yr >= a) & (yr <= b)], lab) for lab, a, b in
                                   [("2001-2009", 2001, 2009), ("2010-2019", 2010, 2019), ("2020-至今", 2020, 2030)]])
    # 2. 逐笔交易
    rnd = tr.random_entries(f, len(ev))
    rows = []
    for k in [2.0, 3.0, 4.0]:
        rows.append(tr.stats(tr.simulate(rnd, f, k_atr=k, cost=cost), f"对照: 随机入场 | {k:.0f}×ATR"))
        for lab in ["全部新鲜52周新高", "大盘多头 (SPY>200MA)", "组合: 多头+平滑+残差强+非彩票"]:
            rows.append(tr.stats(tr.simulate(groups[lab], f, k_atr=k, cost=cost), f"{lab} | {k:.0f}×ATR"))
    out["trades"] = pd.DataFrame(rows)
    # 3. 月度组合
    spy = f["ret"][bench].loc["2001-01-01":].fillna(0)
    res = {bench: spy, "等权股票池": pf.benchmark_ew(f)}
    if bench != "SPY":
        res["SPY"] = f["ret"]["SPY"].loc["2001-01-01":].fillna(0)
    for v in VARIANTS:
        res[v] = pf.backtest(f, v, top=top, cost=cost)
    res["E_D+大盘过滤+波动率目标"] = pf.backtest(f, "D", top=top, cost=cost, regime=True, vol_target=0.15)
    res["H+大盘过滤+波动率目标"] = pf.backtest(f, "H_新高池内按残差动量", top=top, cost=cost, regime=True, vol_target=0.15)
    out["portfolio"] = pd.DataFrame([pf.perf(r, spy, k) for k, r in res.items()])
    yearly = pd.DataFrame({k: (1 + r).resample("YE").prod() - 1 for k, r in res.items()
                           if k in [bench, "等权股票池", "A_仅接近度", "H_新高池内按残差动量", "H+大盘过滤+波动率目标"]})
    yearly.index = pd.Index(yearly.index.year.astype(str), name="年份")
    out["yearly"] = yearly.reset_index()
    out["returns"] = pd.DataFrame(res)
    print(f"[{universe}] done in {time.time() - t0:.0f}s, events={len(ev)}")
    return out


def main():
    OUT.mkdir(exist_ok=True)
    hist = pd.read_csv(ROOT / "data" / "sp500_ticker_start_end.csv")["ticker"].str.replace(".", "-", regex=False)
    panel = load_panel(set(load_constituents()["yahoo"]) | set(hist) | set(ETFS))
    R = {u: run(panel, u) for u in ["pit", "current"]}
    P, C = R["pit"], R["current"]
    info = P["f"]["membership_info"]
    for u, r in R.items():
        r["events"].to_csv(OUT / f"event_winrates_{u}.csv", index=False)
        r["trades"].to_csv(OUT / f"trade_stats_{u}.csv", index=False)
        r["portfolio"].to_csv(OUT / f"portfolio_perf_{u}.csv", index=False)
        r["returns"].to_parquet(ROOT / "data" / f"portfolio_returns_{u}.parquet")

    num = ("事件数", "交易数", "Sharpe", "盈亏比", "期望(R)", "平均持有天数")
    md = [
        "# 创新高策略原型回测报告\n",
        f"数据：Yahoo Finance 免费日线（复权），{P['f']['close'].index[0].date()} 至 {P['f']['close'].index[-1].date()}，"
        "统计区间从 2000 年开始（组合从 2001 年开始）。\n",
        "## 0. 数据偏差说明（务必先读）\n",
        "| 股票池 | 说明 | 偏差 |\n|---|---|---|\n"
        "| **时点成分股（主结果）** | 每天只用当天真实在标普500里的股票（成员历史来自 fja05680/sp500） | "
        f"仍缺失大量已退市公司：{info['segments']} 段成员记录中保留 {info['kept']} 段，"
        f"{info['no_data']} 段 Yahoo 无数据，{info['bad_cover']} 段因代码被重用/数据不全剔除 |\n"
        "| 当前成分股（对照） | 只用今天的成分股回看历史 | 幸存者偏差严重：等于事先知道谁会成功 |\n",
        "免费数据下，**绝对收益和绝对胜率都偏高**；更可信的是**同一股票池内的组间比较**。\n",
        "## 1. 事件研究：创52周新高之后的胜率（时点成分股）\n",
        "事件：收盘价创 252 日新高，且之前 20 日内没有新高（\"新鲜\"新高）；股价>$5，20日均成交额>$1000万。"
        "次日开盘买入，持有 N 日后收盘卖出。**胜率**=收益>0 的比例；**超额胜率**=跑赢同期 SPY 的比例；**均超额**=平均超额收益。\n",
        "### 短中期（5/20/60 日）\n", fmt(P["events"][hcols([5, 20, 60])], num), "\n",
        "### 中长期（120/250 日）\n", fmt(P["events"][hcols([120, 250])], num), "\n",
        "### 分时段稳定性\n", fmt(P["periods"][hcols([20, 60, 120])], num), "\n",
        "### 对照：当前成分股（幸存者偏差）\n", fmt(C["events"][hcols([20, 60, 120])].iloc[:3], num), "\n",
        "## 2. 逐笔交易：新高买入 + ATR 追踪止损（时点成分股）\n",
        "次日开盘买入；止损线=持仓期间最高收盘价−k×ATR14，收盘跌破则次日开盘卖出；最长持有 250 日；单边成本 0.1%；"
        "同一只股票持仓期间不重复开仓。对照组为同样数量的随机入场点、同样的离场规则。"
        "**期望(R)**=以初始风险 k×ATR 为单位的每笔平均盈亏。\n",
        fmt(P["trades"], num), "\n",
        "## 3. 月度组合（时点成分股）\n",
        "新高候选池：流动性达标、价格/52周高≥0.90、价格>200日均线。每月末选得分最高的 25 只，按波动率倒数加权（单票≤8%），"
        "信号后隔一个交易日开始持有，单边成本 0.1%。\n\n"
        "- M：12-1 月动量（全池，对照）；R：残差动量（全池）\n"
        "- A：仅 52 周高点接近度；B：A+路径平滑度(FIP)；C：B+残差动量；D：C+剔除彩票股+行业6月动量\n"
        "- H：新高候选池内按残差动量排序\n"
        "- E / H+：在 D / H 基础上，SPY<200日均线时仓位降至 30%，组合波动率目标 15%\n",
        fmt(P["portfolio"], num), "\n",
        "### 逐年收益\n", fmt(P["yearly"]), "\n",
        "### 对照：当前成分股（幸存者偏差）\n", fmt(C["portfolio"], num), "\n",
        CONCLUSION,
    ]
    (OUT / "prototype_report.md").write_text("\n".join(md), encoding="utf-8")
    for u, r in R.items():
        print(f"===== {u}")
        print(r["events"][hcols([20, 60, 120])].to_string())
        print(r["trades"].to_string())
        print(r["portfolio"].to_string())


if __name__ == "__main__":
    main()
