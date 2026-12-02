"""Longer-term swing strategies (holds of days to weeks), pre-registered in
/mnt/project-files/swing/HYPOTHESES.md.

H1 52-week high, H2 gap-and-go, H3 pullback in uptrend, H4 weekly reversal on
point-in-time S&P 500 members (judged against the equal-weight basket of the
same members, which shares the survivorship bias), H5 BTC/ETH trend pullback.
Periods: 2005-2012, 2013-2018, 2019-Jun 2024 in-sample; Jul 2024+ holdout.

    python examples/run_swing_research.py            # everything (~10 min after the first download)
    python examples/run_swing_research.py --only H2  # one hypothesis
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from backtester import COSTS, Backtester, MarketData
from backtester.data.fundamentals import load_bars, sp500_universe
from backtester.data.yahoo import load_market
from backtester.strategies import Breakout, BuyAndHold
from backtester.strategies.swing import (EqualWeightUniverse, FiftyTwoWeekHigh, GapContinuation,
                                         TrendPullback, WeeklyReversal)

PERIODS = {"2005-12": ("2005-01-01", "2012-12-31"), "2013-18": ("2013-01-01", "2018-12-31"),
           "2019-24H1": ("2019-01-01", "2024-06-30"), "HOLDOUT": ("2024-07-01", "2026-12-31"), "IS all": ("2005-01-01", "2024-06-30")}
IS = ("2005-01-01", "2024-06-30")


def stock_data(start="2003-01-01") -> MarketData:
    members, tickers = sp500_universe("2004-01-01")
    bars = load_bars(tickers + ["SPY"], start=start)
    bars = {s: b.loc[start:] for s, b in bars.items() if len(b.loc[start:]) > 60}
    data = MarketData(bars)
    idx = data.index
    m = members.reindex(idx, method="ffill")
    cols = [s for s in data.symbols if s != "SPY"]
    mask = pd.DataFrame(False, index=idx, columns=data.symbols)
    pos = {s: k for k, s in enumerate(data.symbols)}
    arr = mask.to_numpy().copy()
    for i, mem in enumerate(m.values):
        if isinstance(mem, frozenset):
            for s in mem:
                k = pos.get(s)
                if k is not None and s != "SPY":
                    arr[i, k] = True
    data.extra["members"] = pd.DataFrame(arr, index=idx, columns=data.symbols)
    print(f"{len(cols)} stocks with Yahoo bars; members with data per day: "
          f"{data.extra['members'].sum(axis=1).loc['2005':].describe()[['min', 'mean', 'max']].round(0).to_dict()}")
    return data


def period_table(rets: dict[str, pd.Series], bench: str) -> pd.DataFrame:
    """CAGR / Sharpe / max DD per period, plus excess over `bench` (ann.) and its t."""
    rows = []
    for name, r in rets.items():
        for p, (a, b) in PERIODS.items():
            x = r.loc[a:b].dropna()
            if len(x) < 50:
                continue
            eq = (1 + x).cumprod()
            yrs = len(x) / 252
            ex = (x - rets[bench].reindex(x.index)).dropna()
            rows.append(dict(strategy=name, period=p,
                             cagr=eq.iloc[-1] ** (1 / yrs) - 1,
                             sharpe=x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan,
                             maxdd=(eq / eq.cummax() - 1).min(),
                             excess=ex.mean() * 252,
                             t=ex.mean() / ex.std() * np.sqrt(len(ex)) if ex.std() > 0 else np.nan))
    return pd.DataFrame(rows)


def run(strat, data, costs, start="2005-01-01", min_trade=25.0, **kw):
    bt = Backtester(5_000, costs=costs, min_trade_value=min_trade, **kw)
    res = bt.run(strat, data, start=start)
    r = res.equity.pct_change().fillna(0.0)
    return r, res


def show(title, tab):
    print(f"\n=== {title}")
    t = tab.copy()
    for c in ("cagr", "maxdd", "excess"):
        t[c] = (t[c] * 100).round(1)
    t["sharpe"] = t["sharpe"].round(2)
    t["t"] = t["t"].round(2)
    print(t.pivot(index="strategy", columns="period", values=["cagr", "sharpe", "excess", "t"]).to_string())


def gap_events(data: MarketData, ew: pd.Series, gap=0.04, vol_mult=3.0, hold=20, cost=0.0015):
    """Per-event H2 return: next open to close of day `hold`, minus EW basket, net of a round trip."""
    sig = GapContinuation(gap=gap, vol_mult=vol_mult).signals(data)
    o, c = data.field("open"), data.field("close")
    ewi = (1 + ew.reindex(data.index).fillna(0.0)).cumprod()
    idx = data.index
    rows = []
    ii, jj = np.nonzero(sig.to_numpy())
    O, C = o.to_numpy(float), c.to_numpy(float)
    for i, j in zip(ii, jj):
        if i + hold >= len(idx):
            continue
        r = C[i + hold, j] / O[i + 1, j] - 1
        # EW basket from the close of day i (open approximated) to close i+hold
        b = ewi.iloc[i + hold] / ewi.iloc[i] - 1
        if np.isfinite(r):
            rows.append((idx[i], data.symbols[j], r - b - cost))
    return pd.DataFrame(rows, columns=["date", "sym", "ex"])


def event_table(ev: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p, (a, b) in PERIODS.items():
        x = ev[(ev.date >= a) & (ev.date <= b)]
        # cluster by date: average per day first
        d = x.groupby("date").ex.mean()
        out.append(dict(period=p, events=len(x), mean_ex=x.ex.mean() * 100,
                        t_clustered=d.mean() / d.std() * np.sqrt(len(d)) if len(d) > 2 else np.nan))
    return pd.DataFrame(out).round(2)


def main(only=None):
    want = lambda h: only is None or h in only
    costs = COSTS["large_cap"]
    out = {}
    if any(want(h) for h in ("H1", "H2", "H3", "H4")):
        data = stock_data()
        ew, _ = run(EqualWeightUniverse(), data, costs, min_trade=1.0)
        spy = data.field("close")["SPY"].pct_change().reindex(ew.index).fillna(0)
        base = {"EW universe": ew, "SPY": spy}
        if want("H1"):
            rets = dict(base)
            for name, kw in {"H1 top20 252d": {}, "n top10": {"top_n": 10}, "n top40": {"top_n": 40},
                             "n 126d high": {"window": 126}}.items():
                rets[name], _ = run(FiftyTwoWeekHigh(**kw), data, costs)
            out["H1"] = period_table(rets, "EW universe"); show("H1 52-week high", out["H1"])
        if want("H2"):
            rets = dict(base)
            for name, kw in {"H2 gap4 hold20": {}, "n gap3": {"gap": 0.03}, "n gap6": {"gap": 0.06},
                             "n hold10": {"hold": 10}, "n hold40": {"hold": 40}}.items():
                rets[name], _ = run(GapContinuation(**kw), data, costs)
            out["H2"] = period_table(rets, "EW universe"); show("H2 gap-and-go (10 slots)", out["H2"])
            ev = gap_events(data, ew)
            print("\nH2 per event, 20d minus EW, net 15 bp round trip, t clustered by day:")
            print(event_table(ev).to_string(index=False))
            for g, h in ((0.03, 20), (0.06, 20), (0.04, 10), (0.04, 40)):
                print(f"  neighbour gap {g} hold {h}:")
                print(event_table(gap_events(data, ew, gap=g, hold=h)).to_string(index=False))
        if want("H3"):
            rets = dict(base)
            for name, kw in {"H3 10d low top30%": {}, "n 5d low": {"low_days": 5}, "n 20d low": {"low_days": 20},
                             "n top50%": {"mom_pct": 0.5}}.items():
                rets[name], _ = run(TrendPullback(**kw), data, costs)
            out["H3"] = period_table(rets, "EW universe"); show("H3 pullback in uptrend (10 slots)", out["H3"])
        if want("H4"):
            ew100, _ = run(EqualWeightUniverse(liquid_n=100), data, costs, min_trade=1.0)
            rets = {"EW top100": ew100, "SPY": spy}
            for name, kw in {"H4 worst10 1wk": {}, "n worst5": {"top_n": 5}, "n worst20": {"top_n": 20},
                             "n 2wk hold": {"hold_weeks": 2}}.items():
                rets[name], _ = run(WeeklyReversal(**kw), data, costs)
            out["H4"] = period_table(rets, "EW top100"); show("H4 weekly reversal, top-100 liquid", out["H4"])
    if want("H6"):
        etfs = ["SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI",
                "XLB", "XLU", "XLRE", "XLC", "SMH", "GLD", "SLV", "TLT", "IEF", "HYG", "VNQ"]
        ed = load_market(etfs, start="2003-01-01")
        ec = COSTS["etf"]
        rets = {}
        rets["EW ETFs"], _ = run(EqualWeightUniverse(universe_key=None), ed, ec, min_trade=1.0)
        rets["SPY"], _ = run(BuyAndHold(symbols=["SPY"]), ed, ec)
        for name, kw in {"H6 10d low top30%": {}, "n 5d low": {"low_days": 5}, "n 20d low": {"low_days": 20},
                         "n top50%": {"mom_pct": 0.5}}.items():
            rets[name], _ = run(TrendPullback(universe_key=None, slots=5, **kw), ed, ec)
        out["H6"] = period_table(rets, "EW ETFs"); show("H6 ETF trend pullback (5 slots)", out["H6"])
        out["H6 vs SPY"] = period_table(rets, "SPY"); show("H6 excess vs SPY", out["H6 vs SPY"])
    if want("H5"):
        cd = load_market(["BTC-USD", "ETH-USD"], start="2015-01-01")
        cc = COSTS["crypto"]
        rets = {}
        rets["BTC+ETH hold"], _ = run(BuyAndHold(), cd, cc, start="2018-01-01")
        rets["Donchian 20/10"], _ = run(Breakout(entry=20, exit=10), cd, cc, start="2018-01-01")
        for name, kw in {"H5 10d low": {}, "n 5d low": {"low_days": 5}, "n 20d low": {"low_days": 20}}.items():
            strat = TrendPullback(universe_key=None, mom_pct=1.0, exit_high=kw.get("low_days", 10),
                                  exit_below_trend=True, max_hold=30, slots=2, **kw)
            rets[name], _ = run(strat, cd, cc, start="2018-01-01")
        global PERIODS
        saved = PERIODS
        PERIODS = {"2018-20": ("2018-01-01", "2020-12-31"), "2021-22": ("2021-01-01", "2022-12-31"),
                   "2023-24H1": ("2023-01-01", "2024-06-30"), "HOLDOUT": ("2024-07-01", "2026-12-31"), "IS all": ("2018-01-01", "2024-06-30")}
        out["H5"] = period_table(rets, "BTC+ETH hold"); show("H5 crypto trend pullback", out["H5"])
        corr = pd.DataFrame(rets).loc["2018":].corr().round(2)
        print("\nDaily return correlation:\n", corr.to_string())
        PERIODS = saved
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(a.only)
