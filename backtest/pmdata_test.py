"""
backtest/pmdata_test.py
-----------------------
The main rule (Kalshi >= 10c, Polymarket < 5c, neighbouring bracket, hold) on REAL order books
(pmdata.dev, per-minute books from backtest/pmdata_fetch.py), May to early July 2026.

For each signal we take the Polymarket book at the end of the signal minute (what the live paper
trader would see) and buy YES:
  best ask only   as many shares as the best ask holds, up to $25
  walk the book   $25, $100 and $500, level by level
Fee 0.01*p*(1-p) per share. Hold to resolution.
Also: the same with the book one and five minutes later (how fast does the chance go?), and a
comparison with the trade-based backtest (backtest/leadlag_hist.py) on the same signals.

Run:  python3 -m backtest.pmdata_test
"""
import glob
import os

import numpy as np
import pandas as pd

D = os.path.join("backtest_data", "kalshi_hist")
MIN = os.path.join("backtest_data", "pmdata", "min")
FEE = 0.01


def fee(p):
    return FEE * p * (1 - p)


def buy(asks, budget, best_only):
    """Shares and cost (fees included) for spending up to `budget` on the asks (cheapest first)."""
    sh = cost = 0.0
    for p, q in (asks[:1] if best_only else asks):
        per = p + fee(p)
        k = min(q, (budget - cost) / per)
        sh += k; cost += k * per
        if budget - cost <= 1e-9:
            break
    return sh, cost


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def main():
    tg = pd.read_csv(os.path.join(D, "pmdata_targets.csv"), dtype={"token": str})
    tg = tg[tg.thr == 0.10]
    pm = pd.read_csv(os.path.join(D, "pm_markets.csv"), dtype={"yes_token": str})
    won = dict(zip(pm.yes_token, pm.won))
    books = {}
    for f in glob.glob(os.path.join(MIN, "*.parquet")):
        b = pd.read_parquet(f)
        day = os.path.basename(f)[:10]
        books[(b.market_slug.iloc[0] if len(b) else None, day)] = b.set_index("t")
    tg = tg[[(s, d) in books for s, d in zip(tg.market_slug, tg.utc_day)]].copy()
    print(f"{len(books)} order-book files; {len(tg)} main-rule signals covered, "
          f"{tg.date.min()} to {tg.date.max()}, {tg[['city', 'date']].drop_duplicates().shape[0]} city-days\n")

    rows = []
    for r in tg.itertuples():
        b = books[(r.market_slug, r.utc_day)]
        w = int(won.get(r.token, np.nan)) if r.token in won else None
        if w is None:
            continue
        row = dict(city=r.city, date=r.date, t=r.t, won=w)
        for lag in (0, 1, 5):                       # book at the signal minute, 1 and 5 minutes later
            k = b.index.searchsorted(r.t + 60 * lag)
            if k >= len(b):
                continue
            bk = b.iloc[k]
            asks = [tuple(x) for x in bk.asks]
            if not asks or not 0.02 < asks[0][0] < 0.98:
                continue
            row[f"ask{lag}"] = asks[0][0]
            row[f"bid{lag}"] = bk.best_bid
            row[f"size{lag}"] = asks[0][1]
            for name, budget, best in (("best25", 25, True), ("walk25", 25, False),
                                       ("walk100", 100, False), ("walk500", 500, False)):
                sh, cost = buy(asks, budget, best)
                row[f"{name}_{lag}_sh"], row[f"{name}_{lag}_cost"] = sh, cost
                row[f"{name}_{lag}_pnl"] = sh * w - cost
        rows.append(row)
    o = pd.DataFrame(rows)
    o.to_csv(os.path.join("backtest_data", "pmdata", "pmdata_test.csv"), index=False)

    o1 = o.dropna(subset=["ask0"])
    print(f"signals with a book: {len(o1)}; best ask: median {o1.ask0.median():.2f}, spread median "
          f"{(o1.ask0 - o1.bid0).median()*100:.1f}c; shares at the best ask: median {o1.size0.median():.0f}, "
          f"25% {o1.size0.quantile(.25):.0f}, 75% {o1.size0.quantile(.75):.0f}\n")
    print("Profit, holding to resolution (t clustered by city-day):")
    for lag, lab in ((0, "book at the signal"), (1, "1 minute later"), (5, "5 minutes later")):
        x = o.dropna(subset=[f"ask{lag}"])
        print(f"  {lab}:")
        for name, lab2 in (("best25", "best ask only, up to $25"), ("walk25", "walk the book, $25"),
                           ("walk100", "walk the book, $100"), ("walk500", "walk the book, $500")):
            pnl, cost, sh = x[f"{name}_{lag}_pnl"], x[f"{name}_{lag}_cost"], x[f"{name}_{lag}_sh"]
            day = pnl.groupby([x.city, x.date]).sum()
            print(f"    {lab2:26} {len(x)} bets, avg {cost.mean():6.2f}$ staked ({sh.mean():5.0f} sh at "
                  f"{(cost.sum()/sh.sum())*100:4.1f}c), profit {pnl.sum():+8.0f}$, return {pnl.sum()/cost.sum():+6.1%}, "
                  f"per share {pnl.sum()/sh.sum()*100:+.2f}c, t {tstat(day):.2f}")
        if lag == 0:
            print(f"    per month (best ask only, $25): "
                  + ", ".join(f"{m}: {g.best25_0_pnl.sum():+.0f}$ ({len(g)} bets)"
                              for m, g in x.groupby(x.date.str[:7])))

    # same signals, trade-based fills (leadlag_hist.csv): how different are the prices?
    h = os.path.join(D, "leadlag_hist.csv")
    if os.path.exists(h):
        lh = pd.read_csv(h)
        lh = lh[(lh.thr == 0.10) & lh.filled]
        m = o1.merge(lh[["city", "date", "t", "entry", "pnl"]], on=["city", "date", "t"], how="inner")
        if len(m):
            print(f"\nSame signals with a real trade within 10 min ({len(m)}): trade price {m.entry.mean():.3f} "
                  f"vs best ask at the signal {m.ask0.mean():.3f}; per share: trade-based {m.pnl.mean():+.2f}c, "
                  f"book-based {100*(m.won - m.ask0 - fee(m.ask0)).mean():+.2f}c")


if __name__ == "__main__":
    main()
