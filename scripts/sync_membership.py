"""Refresh data/sp500_membership.csv from the fja05680/sp500 dataset (MIT licence).

Upstream stores the full member list on every change date (several MB). We keep a compact
change log instead: the first row lists every member on the baseline date, and each later
row lists only additions and removals. qscreen.data.universe.Membership reads this format.

    python scripts/sync_membership.py                     # download latest upstream
    python scripts/sync_membership.py --src local.csv     # convert a local copy
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

UPSTREAM = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
            "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")


def to_change_log(full: pd.DataFrame, baseline: str) -> pd.DataFrame:
    full = full.sort_values("date")
    norm = lambda s: {t.strip().replace(".", "-") for t in str(s).split(",") if t.strip()}  # noqa: E731
    full["set"] = full["tickers"].map(norm)
    start = full[full["date"] <= pd.Timestamp(baseline)]
    prev = start.iloc[-1]["set"] if len(start) else full.iloc[0]["set"]
    base_date = pd.Timestamp(baseline) if len(start) else full.iloc[0]["date"]
    rows = [(base_date.date(), ",".join(sorted(prev)), "")]
    for d, s in zip(full["date"], full["set"]):
        if d <= base_date:
            continue
        add, rem = s - prev, prev - s
        if add or rem:
            rows.append((d.date(), ",".join(sorted(add)), ",".join(sorted(rem))))
        prev = s
    return pd.DataFrame(rows, columns=["date", "added", "removed"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="local upstream CSV (default: download)")
    ap.add_argument("--out", default="data/sp500_membership.csv")
    ap.add_argument("--baseline", default="2010-01-01")
    a = ap.parse_args(argv)
    if a.src:
        full = pd.read_csv(a.src, parse_dates=["date"])
    else:
        import requests

        r = requests.get(UPSTREAM, timeout=60)
        r.raise_for_status()
        full = pd.read_csv(io.StringIO(r.text), parse_dates=["date"])
    log = to_change_log(full, a.baseline)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(a.out, index=False)
    print(f"Wrote {a.out}: baseline {log.iloc[0]['date']} ({len(log.iloc[0]['added'].split(','))} members), "
          f"{len(log) - 1} change dates through {log.iloc[-1]['date']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
