"""Paper-trade the S&P 500 pullback-in-uptrend swing rule; logs only.

    python paper_loggers/trend_pullback.py            # after 4pm ET: fill yesterday's orders, log tonight's
    python paper_loggers/trend_pullback.py --report   # per-trade return vs RSP so far

Rule (`backtester/strategies/swing.py` `TrendPullback`, examples/run_swing_research.py H3):
a current S&P 500 member above its 200-day average, in the top 30% of members
on 126-day return, closes below its prior 10-day low -> buy at the next open.
Sell at the next open after the first close above the 10-day average, or
after 15 trading days. 10 slots (10% of the book each), strongest momentum
first. P&L per trade is open-to-open minus RSP (equal-weight S&P 500 ETF)
over the same days, less 15 bp round trip.

Log: ~/.cache/kitchensink/paper/trend_pullback/trades.csv. Backtest edge is
small (+0.12% per trade vs the equal-weight basket after 15 bp, ~330 trades a
year), so the log mainly checks fills and costs; graduates after 12 months at
>= +0.06% per trade vs RSP.
"""
import argparse

import pandas as pd

from _common import closes, log_dir, read_log, today, tstat, write_log
from backtester.data.sp500 import membership

LOG = log_dir("trend_pullback") / "trades.csv"
FIELDS = ["signal_date", "symbol", "mom_pct", "entry_date", "entry_open", "rsp_entry", "exit_signal_date",
          "exit_date", "exit_open", "rsp_exit", "net_vs_rsp"]
SLOTS, MAX_HOLD, COST, BAR = 10, 15, 0.0015, 0.0006


def _members() -> list[str]:
    m = membership(refresh=True).iloc[-1]
    return sorted(s.replace(".", "-") for s in m)


def run() -> None:
    tick = _members() + ["RSP"]
    start = today() - pd.Timedelta(days=420)
    c, o = closes(tick, start), closes(tick, start, "Open")
    days = c.index
    last = days[-1]
    log = read_log(LOG, FIELDS, ("signal_date", "entry_date", "exit_signal_date", "exit_date"))
    ma10 = c.rolling(10).mean()

    def next_day(d):
        k = days.searchsorted(d, side="right")
        return days[k] if k < len(days) else None

    for i in log.index:
        s = log.at[i, "symbol"]
        if pd.isna(log.at[i, "entry_date"]):
            t = next_day(log.at[i, "signal_date"])
            if t is not None and pd.notna(o.at[t, s]):
                log.loc[i, ["entry_date", "entry_open", "rsp_entry"]] = [t, round(o.at[t, s], 4), round(o.at[t, "RSP"], 4)]
                print(f"  bought {s} at {t:%Y-%m-%d} open {o.at[t, s]:.2f}")
        if pd.notna(log.at[i, "entry_date"]) and pd.isna(log.at[i, "exit_signal_date"]):
            held = days[days >= log.at[i, "entry_date"]]
            for k, d in enumerate(held, start=1):
                if c.at[d, s] > ma10.at[d, s] or k >= MAX_HOLD:
                    log.at[i, "exit_signal_date"] = d
                    if d == last:
                        print(f"{d:%Y-%m-%d} EXIT {s}: paper SELL at tomorrow's open")
                    break
        if pd.notna(log.at[i, "exit_signal_date"]) and pd.isna(log.at[i, "exit_date"]):
            t = next_day(log.at[i, "exit_signal_date"])
            if t is not None and pd.notna(o.at[t, s]):
                r = o.at[t, s] / float(log.at[i, "entry_open"]) - 1
                b = o.at[t, "RSP"] / float(log.at[i, "rsp_entry"]) - 1
                log.loc[i, ["exit_date", "exit_open", "rsp_exit", "net_vs_rsp"]] = \
                    [t, round(o.at[t, s], 4), round(o.at[t, "RSP"], 4), round(r - b - COST, 5)]
                print(f"  sold {s} on {t:%Y-%m-%d}: {r - b - COST:+.2%} vs RSP net")

    if last not in set(log.signal_date):
        members = [s for s in tick if s != "RSP" and s in c]
        cl = c[members]
        hist = cl.notna().sum() >= 252
        ma200 = cl.rolling(200, min_periods=180).mean().iloc[-1]
        mom = (cl.iloc[-1] / cl.iloc[-127] - 1).where(hist)
        pct = mom.rank(pct=True)
        low10 = cl.iloc[-11:-1].min()
        sig = (cl.iloc[-1] > ma200) & (pct >= 0.7) & (cl.iloc[-1] < low10)
        open_now = log[log.exit_date.isna()].symbol.tolist()
        free = SLOTS - len(open_now)
        picks = pct[sig & ~pct.index.isin(open_now)].sort_values(ascending=False).index[:max(free, 0)]
        rows = [{"signal_date": last, "symbol": s, "mom_pct": round(pct[s], 3)} for s in picks]
        for s in picks:
            print(f"{last:%Y-%m-%d} SIGNAL {s}: momentum pct {pct[s]:.2f}, close {cl.iloc[-1][s]:.2f} < 10d low "
                  f"{low10[s]:.2f} -> paper BUY at tomorrow's open (10% slot)")
        if rows:
            log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
        elif free > 0:
            print(f"{last:%Y-%m-%d}: no new signals ({len(open_now)} of {SLOTS} slots used)")
        else:
            print(f"{last:%Y-%m-%d}: all {SLOTS} slots used")
    write_log(log, LOG)


def report() -> None:
    log = read_log(LOG, FIELDS)
    x = pd.to_numeric(log.net_vs_rsp, errors="coerce").dropna()
    print(f"{len(x)} closed trades: mean {x.mean():+.2%} vs RSP net, t {tstat(x):.2f}, hit {(x > 0).mean():.0%}")
    print(f"Graduates at >= {BAR:+.2%} per trade after 12 months of logs")
    print(log.tail(15).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()


if __name__ == "__main__":
    main()
