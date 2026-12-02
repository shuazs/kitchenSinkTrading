"""Swing strategies: holds of days to a few weeks on stocks or coins.

All read an optional point-in-time universe mask from
`data.extra[universe_key]` (date x symbol bool, e.g. S&P 500 membership);
without it every symbol counts. Signals use closes up to day t; the engine
trades them at the open of t+1. Slot-based rules give each position a fixed
1/slots of equity and leave the rest in cash.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import MarketData, Strategy
from .indicators import month_ends


def _mask(data: MarketData, key, like: pd.DataFrame) -> pd.DataFrame:
    m = data.extra.get(key) if key else None
    if m is None:
        return like.notna()
    return m.reindex(index=like.index, columns=like.columns).fillna(False).astype(bool) & like.notna()


def _slot_book(entry: pd.DataFrame, rank: pd.DataFrame, exit_rule, slots: int, max_hold: int) -> pd.DataFrame:
    """Walk forward day by day: fill free slots with today's entry signals (best
    `rank` first), close positions when `exit_rule(i, j, days_held)` is true or
    after `max_hold` days. Returns 0/1 holdings decided at each close."""
    E = entry.to_numpy(bool)
    R = rank.to_numpy(float)
    n, m = E.shape
    held = np.zeros((n, m))
    age = {}
    for i in range(n):
        for j in list(age):
            age[j] += 1
            if age[j] >= max_hold or exit_rule(i, j, age[j]):
                del age[j]
        free = slots - len(age)
        if free > 0:
            cand = np.flatnonzero(E[i])
            cand = [j for j in cand if j not in age]
            if cand:
                order = sorted(cand, key=lambda j: -np.nan_to_num(R[i, j], nan=-np.inf))
                for j in order[:free]:
                    age[j] = 0
        for j in age:
            held[i, j] = 1.0
    return pd.DataFrame(held, index=entry.index, columns=entry.columns)


class FiftyTwoWeekHigh(Strategy):
    """Month-end: hold the `top_n` names closest to their `window`-day high
    (George and Hwang 2004), equal weight."""

    name = "fifty_two_week_high"
    params = {"top_n": 20, "window": 252, "universe_key": "members"}

    def generate_targets(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        close = data.field("close")
        ok = _mask(data, p["universe_key"], close)
        hist = close.notna().rolling(p["window"]).sum() >= p["window"] * 0.95
        score = (close / close.rolling(p["window"], min_periods=int(p["window"] * 0.9)).max()).where(ok & hist)
        w = pd.DataFrame(0.0, index=month_ends(data.index), columns=close.columns)
        for d in w.index:
            s = score.loc[d].dropna()
            if len(s) >= p["top_n"]:
                # ties at 1.0 (at the high) broken by 6-month return
                tb = (close.loc[d] / close.shift(126).loc[d]).reindex(s.index).fillna(0)
                picks = pd.DataFrame({"s": s, "tb": tb}).sort_values(["s", "tb"], ascending=False).index[: p["top_n"]]
                w.loc[d, picks] = 1.0 / p["top_n"]
        return w


class GapContinuation(Strategy):
    """Buy the next open after a gap-up day on heavy volume (earnings or news),
    hold `hold` days. A price-only proxy for post-earnings drift."""

    name = "gap_continuation"
    params = {"gap": 0.04, "vol_mult": 3.0, "hold": 20, "slots": 10, "universe_key": "members"}

    def signals(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        o, c, v = data.field("open"), data.field("close"), data.field("volume")
        ok = _mask(data, p["universe_key"], c)
        gap = o / c.shift(1) - 1
        base = v.shift(1).rolling(50, min_periods=40).median()
        return (gap >= p["gap"]) & (c > o) & (v >= p["vol_mult"] * base) & ok

    def generate_targets(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        sig = self.signals(data)
        c, o = data.field("close"), data.field("open")
        rank = (o / c.shift(1) - 1)
        held = _slot_book(sig, rank, lambda i, j, a: False, p["slots"], p["hold"])
        return held / p["slots"]


class TrendPullback(Strategy):
    """Buy a strong name (above its `trend_ma`, top `mom_pct` of the universe
    on `mom_lookback`-day return) when it closes below its prior `low_days`
    low; sell on the first close above the `exit_ma`-day average or after
    `max_hold` days."""

    name = "trend_pullback"
    params = {"trend_ma": 200, "mom_lookback": 126, "mom_pct": 0.3, "low_days": 10,
              "exit_ma": 10, "max_hold": 15, "slots": 10, "universe_key": "members",
              "exit_high": None, "exit_below_trend": False}

    def generate_targets(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        c = data.field("close")
        ok = _mask(data, p["universe_key"], c)
        ma = c.rolling(p["trend_ma"], min_periods=int(p["trend_ma"] * 0.9)).mean()
        mom = c / c.shift(p["mom_lookback"]) - 1
        mrank = mom.where(ok).rank(axis=1, pct=True)
        low = c.rolling(p["low_days"]).min().shift(1)
        entry = ok & (c > ma) & (mrank >= 1 - p["mom_pct"]) & (c < low)
        C = c.to_numpy(float)
        if p["exit_high"]:
            hi = c.rolling(p["exit_high"]).max().shift(1).to_numpy(float)
            X = C > hi
        else:
            X = C > c.rolling(p["exit_ma"]).mean().to_numpy(float)
        if p["exit_below_trend"]:
            X = X | (C < ma.to_numpy(float))
        X = X | np.isnan(C)
        held = _slot_book(entry, mrank, lambda i, j, a: bool(X[i, j]), p["slots"], p["max_hold"])
        return held / p["slots"]


class WeeklyReversal(Strategy):
    """Each week's last close: among the `liquid_n` names with the most
    60-day dollar volume, hold the `top_n` worst `lookback`-day returns for
    `hold_weeks` weeks (overlapping books when > 1)."""

    name = "weekly_reversal"
    params = {"liquid_n": 100, "top_n": 10, "lookback": 5, "hold_weeks": 1, "universe_key": "members",
              "dollar_key": "raw_close"}

    def generate_targets(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        c = data.field("close")
        ok = _mask(data, p["universe_key"], c)
        px = data.field(p["dollar_key"]) if p["dollar_key"] in next(iter(data.bars.values())) else c
        dv = (px * data.field("volume")).rolling(60, min_periods=40).mean().where(ok)
        ret = c / c.shift(p["lookback"]) - 1
        idx = pd.Series(data.index, index=data.index)
        week_end = idx.groupby(idx.dt.to_period("W")).max().values
        books = []
        w = pd.DataFrame(0.0, index=pd.DatetimeIndex(week_end), columns=c.columns)
        for d in w.index:
            liq = dv.loc[d].dropna().nlargest(p["liquid_n"]).index
            r = ret.loc[d, liq].dropna()
            books.append(list(r.nsmallest(p["top_n"]).index))
            books = books[-p["hold_weeks"]:]
            for b in books:
                w.loc[d, b] += 1.0 / (p["top_n"] * len(books))
        return w


class EqualWeightUniverse(Strategy):
    """Benchmark: equal weight of the point-in-time universe, monthly (or the
    `liquid_n` most traded names when set)."""

    name = "equal_weight_universe"
    params = {"universe_key": "members", "liquid_n": None, "dollar_key": "raw_close"}

    def generate_targets(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        c = data.field("close")
        ok = _mask(data, p["universe_key"], c) & (c.notna().rolling(252).sum() >= 240)
        if p["liquid_n"]:
            px = data.field(p["dollar_key"]) if p["dollar_key"] in next(iter(data.bars.values())) else c
            dv = (px * data.field("volume")).rolling(60, min_periods=40).mean().where(ok)
            ok = dv.rank(axis=1, ascending=False) <= p["liquid_n"]
        w = ok.loc[month_ends(data.index)].astype(float)
        return w.div(w.sum(axis=1).clip(lower=1), axis=0)
