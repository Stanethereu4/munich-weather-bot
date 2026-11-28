"""
backtest/pmdata_fetch.py
------------------------
Downloads Polymarket order-book files ("l2", one per bracket per UTC day) from pmdata.dev for the
bracket-days in backtest_data/kalshi_hist/pmdata_targets.csv (main rule >= 10c, oldest first),
and turns each into a small per-minute book (the 15 best levels each side at the end of every minute).

  GET https://api.pmdata.dev/v1/polymarket/l2/<YYYY>/<MM>/<DD>/<market_slug>.parquet
      header  api_key: <PMDATA_API_KEY>             (checked with the pmdata probe, 28 Nov 2026)
  Rows (checked on the first real file, Atlanta 2 May 60-61F):
    event_type "book"          full ladders in ask_prices/ask_sizes, bid_prices/bid_sizes
                               (about every 13 minutes; asks cheapest first)
    event_type "price_change"  one level changed: pc_price, pc_size = NEW size at that price
                               (0 = level gone), pc_side SELL = ask side, BUY = bid side;
                               best_bid / best_ask on every row
  Book at time T = last "book" row before T, then every price_change after it up to T.

Each download counts against the free allowance (600), so a file is never fetched twice:
the per-minute books are kept in backtest_data/pmdata/min/ (the raw files are too big for git).

Run:  python3 -m backtest.pmdata_fetch <max_files>
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import requests

D = os.path.join("backtest_data", "kalshi_hist")
OUT = os.path.join("backtest_data", "pmdata", "min")
RAW = os.path.join("backtest_data", "pmdata", "raw")          # the first file, kept as it came
URL = "https://api.pmdata.dev/v1/polymarket/l2/{y}/{m}/{d}/{slug}.parquet"
LEVELS = 15


def targets():
    t = pd.read_csv(os.path.join(D, "pmdata_targets.csv"))
    t = t[t.thr == 0.10].drop_duplicates(["market_slug", "utc_day"]).sort_values(["utc_day", "market_slug"])
    return list(t[["market_slug", "utc_day"]].itertuples(index=False))


def minute_books(raw):
    """Raw l2 rows -> one row per minute: time (end of minute, unix s), best_bid, best_ask,
    asks [[price, size], ...] cheapest first, bids [[price, size], ...] best first (15 levels each)."""
    raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
    t = (pd.to_datetime(raw.timestamp) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    raw["ts"] = t
    snaps = raw.index[raw.event_type == "book"].to_numpy()
    pcs = raw[raw.event_type == "price_change"]
    out = []
    if len(snaps) == 0:
        return pd.DataFrame()
    first = int(raw.ts.iloc[snaps[0]]) // 60 * 60 + 60
    for end in range(first, int(raw.ts.max()) // 60 * 60 + 61, 60):
        i = snaps[raw.ts.to_numpy()[snaps] < end]
        if len(i) == 0:
            continue
        s = raw.loc[i[-1]]
        asks = dict(zip(s.ask_prices, s.ask_sizes)) if s.ask_prices is not None else {}
        bids = dict(zip(s.bid_prices, s.bid_sizes)) if s.bid_prices is not None else {}
        ch = pcs[(pcs.index > i[-1]) & (pcs.ts < end)]
        if len(ch):
            last = ch.groupby(["pc_side", "pc_price"]).pc_size.last()
            for (side, p), q in last.items():
                book = asks if side == "SELL" else bids
                if q > 0:
                    book[p] = q
                else:
                    book.pop(p, None)
        a = sorted(asks.items())[:LEVELS]
        b = sorted(bids.items(), reverse=True)[:LEVELS]
        out.append((end, b[0][0] if b else np.nan, a[0][0] if a else np.nan,
                    [[float(p), float(q)] for p, q in a], [[float(p), float(q)] for p, q in b]))
    return pd.DataFrame(out, columns=["t", "best_bid", "best_ask", "asks", "bids"])


def save(slug, day, raw):
    mb = minute_books(raw)
    mb.insert(0, "market_slug", slug)
    mb.to_parquet(os.path.join(OUT, f"{day}_{slug}.parquet"), index=False)
    return len(mb)


def main(max_files):
    os.makedirs(OUT, exist_ok=True)
    key = os.environ["PMDATA_API_KEY"]
    got = skipped = 0
    for slug, day in targets():
        if os.path.exists(os.path.join(OUT, f"{day}_{slug}.parquet")):
            skipped += 1
            continue
        rawfile = os.path.join(RAW, f"{day}_{slug}.parquet")
        if os.path.exists(rawfile):                         # downloaded earlier (inspect run)
            n = save(slug, day, pd.read_parquet(rawfile)); print(f"{day} {slug}: from raw, {n} minutes", flush=True)
            continue
        if got >= max_files:
            break
        y, m, d = day.split("-")
        r = requests.get(URL.format(y=y, m=m, d=d, slug=slug), headers={"api_key": key}, timeout=120)
        got += 1
        if r.status_code != 200:
            print(f"{day} {slug}: {r.status_code} {r.text[:200]}", flush=True)
            if r.status_code in (401, 402, 403, 429):
                break                                       # out of downloads or not allowed: stop
            continue
        with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
            tmp.write(r.content); tmp.flush()
            n = save(slug, day, pd.read_parquet(tmp.name))
        if got % 25 == 0 or got <= 3:
            print(f"[{got}] {day} {slug}: {n} minutes", flush=True)
    print(f"downloaded {got}, already had {skipped}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
