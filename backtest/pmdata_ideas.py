"""
backtest/pmdata_ideas.py
------------------------
Quick checks of ways to improve the main rule on the order-book sample (2 May - 5 Jul, 785 signals),
all at the best ask (up to $25) unless stated. Small sample: treat any single good number with care
(about 1 in 20 filters will look "significant" by luck).

Run after backtest/pmdata_test.py:  python3 -m backtest.pmdata_ideas
"""
import glob
import os

import numpy as np
import pandas as pd

from backtest.pmdata_test import fee, tstat

MIN = os.path.join("backtest_data", "pmdata", "min")


def show(lab, x, pnl, sh):
    day = pnl.groupby([x.city, x.date]).sum()
    print(f"  {lab:44} {len(x):4} bets  {pnl.sum()/sh.sum()*100:+6.2f}c per share  "
          f"profit {pnl.sum():+7.0f}$  t {tstat(day):+.2f}")


def main():
    o = pd.read_csv(os.path.join("backtest_data", "pmdata", "pmdata_test.csv")).dropna(subset=["ask0"])
    tg = pd.read_csv(os.path.join("backtest_data", "kalshi_hist", "pmdata_targets.csv"), dtype={"token": str})
    tg = tg[tg.thr == 0.10].drop_duplicates(["city", "date", "t"])
    o = o.merge(tg[["city", "date", "t", "market_slug", "utc_day", "token"]], on=["city", "date", "t"], how="left")
    o["spread"] = o.ask0 - o.bid0
    o["sameday"] = pd.to_datetime(o.t, unit="s").dt.strftime("%Y-%m-%d") >= o.date   # UTC; rough
    base = lambda x: show_(x)
    pnl, sh = o.best25_0_pnl, o.best25_0_sh

    def show_(lab, m):
        show(lab, o[m], pnl[m], sh[m])

    print("Filters (best ask, up to $25):")
    show_("all", o.ask0 > 0)
    show_("ask 10-50c", o.ask0.between(0.10, 0.50))
    show_("ask < 10c", o.ask0 < 0.10)
    show_("ask > 50c", o.ask0 > 0.50)
    show_("spread <= 2c", o.spread <= 0.02)
    show_("spread > 2c", o.spread > 0.02)
    show_("best ask holds >= 25 shares", o.size0 >= 25)
    show_("best ask holds < 25 shares", o.size0 < 25)
    show_("signal on the market's own day (UTC)", o.sameday)
    show_("signal the day before", ~o.sameday)
    first = o.sort_values("t").groupby(["city", "date"]).head(1).index
    show_("first signal of each city-day only", o.index.isin(first))

    # resting bid instead of paying the ask: buy at the best bid, counted as filled only if the best
    # ask later comes down to our price within 60 min (someone sold there). Optimistic about queue.
    books = {}
    for f in glob.glob(os.path.join(MIN, "*.parquet")):
        b = pd.read_parquet(f, columns=["t", "best_bid", "best_ask", "market_slug"])
        books[(b.market_slug.iloc[0], os.path.basename(f)[:10])] = b.set_index("t")
    print("\nResting bid at the best bid (no fee), filled if the ask touches it within 60 min:")
    for improve in (0.0, 0.01):
        rows = []
        for r in o.itertuples():
            b = books.get((r.market_slug, r.utc_day))
            price = round(r.bid0 + improve, 3)
            if b is None or not 0.01 <= price < r.ask0:
                continue
            w = b[(b.index > r.t) & (b.index <= r.t + 3600)]
            hit = (w.best_ask <= price).any()
            sh = min(25 / price, 200) if hit else 0.0
            rows.append((r.city, r.date, hit, sh, sh * (r.won - price), sh * price))
        m = pd.DataFrame(rows, columns=["city", "date", "hit", "sh", "pnl", "cost"])
        f = m[m.hit]
        day = f.groupby(["city", "date"]).pnl.sum()
        print(f"  bid {'at best bid' if improve == 0 else '1c above best bid'}: filled {len(f)} of {len(m)}, "
              f"{f.pnl.sum()/f.sh.sum()*100:+.2f}c per share, profit {f.pnl.sum():+.0f}$, t {tstat(day):+.2f}")
        unf = o.loc[o.index.isin([]), :]
    # what the unfilled ones would have done: adverse selection check
    print("\n(If resting bids only fill on signals that then go wrong, that is adverse selection.)")


if __name__ == "__main__":
    main()
