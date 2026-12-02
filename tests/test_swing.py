import numpy as np
import pandas as pd

from backtester import Backtester, CostModel, MarketData
from backtester.data.synthetic import synthetic_market
from backtester.strategies.swing import (EqualWeightUniverse, FiftyTwoWeekHigh, GapContinuation, TrendPullback,
                                         WeeklyReversal, _slot_book)

FREE = CostModel(spread_bps=0, slippage_bps=0)
SYMS = [f"S{i}" for i in range(12)]


def _data(n=400, seed=1):
    return synthetic_market(SYMS, n=n, seed=seed)


def test_slot_book_caps_slots_and_max_hold():
    idx = pd.bdate_range("2024-01-01", periods=10)
    entry = pd.DataFrame(False, index=idx, columns=list("ABC"))
    entry.iloc[0] = True
    rank = pd.DataFrame([[3.0, 2.0, 1.0]] * 10, index=idx, columns=list("ABC"))
    held = _slot_book(entry, rank, lambda i, j, a: False, slots=2, max_hold=3)
    assert list(held.iloc[0]) == [1, 1, 0]          # best two by rank
    assert held["A"].sum() == 3 and held["C"].sum() == 0
    assert held.iloc[3].sum() == 0                   # exited after 3 days


def test_strategies_return_weights_within_budget():
    data = _data()
    for strat in (FiftyTwoWeekHigh(top_n=3, universe_key=None), GapContinuation(gap=0.0, vol_mult=0.0, universe_key=None),
                  TrendPullback(universe_key=None, slots=4), WeeklyReversal(liquid_n=10, top_n=3, universe_key=None,
                                                                             dollar_key="close"),
                  EqualWeightUniverse(universe_key=None)):
        w = strat.generate_targets(data)
        assert set(w.columns) <= set(data.symbols)
        assert (w.fillna(0).sum(axis=1) <= 1 + 1e-9).all()
        assert (w.fillna(0) >= 0).all().all()


def test_universe_mask_excludes_non_members():
    data = _data()
    mask = pd.DataFrame(True, index=data.index, columns=data.symbols)
    mask[["S0", "S1"]] = False
    data.extra["members"] = mask
    w = TrendPullback(slots=4, mom_pct=1.0).generate_targets(data)
    assert w[["S0", "S1"]].sum().sum() == 0
    w = FiftyTwoWeekHigh(top_n=3).generate_targets(data)
    assert w[["S0", "S1"]].sum().sum() == 0


def test_no_look_ahead_future_change_leaves_past_weights():
    data = _data()
    cut = data.index[300]
    bars2 = {s: b.copy() for s, b in data.bars.items()}
    for b in bars2.values():
        b.loc[b.index > cut, ["open", "high", "low", "close"]] *= 3.0
    data2 = MarketData(bars2)
    for strat in (TrendPullback(universe_key=None, slots=4), GapContinuation(gap=0.0, vol_mult=0.0, universe_key=None)):
        a = strat.generate_targets(data).loc[:cut]
        b = strat.generate_targets(data2).loc[:cut]
        pd.testing.assert_frame_equal(a, b)


def test_gap_signal_known_answer():
    idx = pd.bdate_range("2024-01-01", periods=80)
    close = pd.Series(100.0, index=idx)
    open_ = close.copy()
    vol = pd.Series(1_000.0, index=idx)
    open_.iloc[60], close.iloc[60], vol.iloc[60] = 105.0, 107.0, 5_000.0   # +5% gap, up day, 5x volume
    bars = {"X": pd.DataFrame({"open": open_, "high": close.clip(lower=open_), "low": open_.clip(upper=close),
                               "close": close, "volume": vol})}
    data = MarketData(bars)
    sig = GapContinuation(universe_key=None).signals(data)
    assert sig["X"].sum() == 1 and sig["X"].iloc[60]
    w = GapContinuation(universe_key=None, hold=5, slots=1).generate_targets(data)
    assert w["X"].iloc[60:65].eq(1.0).all() and w["X"].iloc[65] == 0
    res = Backtester(costs=FREE).run(GapContinuation(universe_key=None, hold=5, slots=1), data)
    assert res.positions["X"].iloc[60] == 0 and res.positions["X"].iloc[61] > 0   # bought next open
