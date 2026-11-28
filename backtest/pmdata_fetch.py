"""
backtest/pmdata_fetch.py
------------------------
Downloads Polymarket order-book files ("l2", one per bracket per UTC day) from pmdata.dev for the
bracket-days listed in backtest_data/kalshi_hist/pmdata_targets.csv (main rule, oldest first).

  GET https://api.pmdata.dev/v1/polymarket/l2/<YYYY>/<MM>/<DD>/<market_slug>.parquet
      header  api_key: <PMDATA_API_KEY>          (checked with the pmdata probe, 28 Nov 2026)
  columns: market_slug, timestamp, local_timestamp, event_type, ask_prices, ask_sizes, bid_prices,
           bid_sizes, best_ask, best_bid, pc_price, pc_size, pc_side, new_tick_size, winning_outcome

Each download counts against the free allowance, so files are saved raw in
backtest_data/pmdata/raw/ and never fetched twice.

Run:  python3 -m backtest.pmdata_fetch <max_files> [inspect]
"""
import os
import sys

import pandas as pd
import requests

D = os.path.join("backtest_data", "kalshi_hist")
OUT = os.path.join("backtest_data", "pmdata", "raw")
URL = "https://api.pmdata.dev/v1/polymarket/l2/{y}/{m}/{d}/{slug}.parquet"


def targets():
    t = pd.read_csv(os.path.join(D, "pmdata_targets.csv"))
    t = t[t.thr == 0.10].drop_duplicates(["market_slug", "utc_day"]).sort_values(["utc_day", "market_slug"])
    return t[["market_slug", "utc_day"]].itertuples(index=False)


def path(slug, day):
    return os.path.join(OUT, f"{day}_{slug}.parquet")


def main(max_files, inspect=False):
    os.makedirs(OUT, exist_ok=True)
    key = os.environ["PMDATA_API_KEY"]
    got = skipped = 0
    for slug, day in targets():
        if os.path.exists(path(slug, day)):
            skipped += 1
            continue
        if got >= max_files:
            break
        y, m, d = day.split("-")
        r = requests.get(URL.format(y=y, m=m, d=d, slug=slug), headers={"api_key": key}, timeout=120)
        got += 1
        if r.status_code != 200:
            print(f"{day} {slug}: {r.status_code} {r.text[:200]}", flush=True)
            if r.status_code in (401, 402, 403, 429):
                break                                   # out of downloads or not allowed: stop
            continue
        with open(path(slug, day), "wb") as fh:
            fh.write(r.content)
        if inspect:
            df = pd.read_parquet(path(slug, day))
            print(df.event_type.value_counts().to_dict())
            with pd.option_context("display.width", 250, "display.max_colwidth", 80):
                for et, g in df.groupby("event_type"):
                    print(f"--- {et}: first 2 rows")
                    print(g.head(2).T.to_string())
                print("--- first 5 rows (time order)")
                print(df.head(5)[["timestamp", "event_type", "best_bid", "best_ask", "pc_price", "pc_size", "pc_side"]])
                print("non-empty ask_prices share by type:",
                      df.groupby("event_type").ask_prices.apply(lambda s: s.map(lambda x: x is not None and len(x) > 0).mean()).to_dict())
    print(f"downloaded {got}, already had {skipped}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "inspect")
