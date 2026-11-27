"""Point-in-time fundamentals.

`build_pit` turns raw reported facts into a table with one row per
(ticker, concept, period end): flows as trailing-twelve-month (TTM) values, balance-sheet
items as reported. Every row has a `known` date, the first date that value was public.

`asof_snapshot` answers "what did an investor know on date D?", which is the only
question a backtest is allowed to ask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PIT_COLUMNS = ["ticker", "concept", "end", "value", "known"]


def _dedupe(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    # Prefer the preferred tag; within a tag keep the ORIGINAL filing (restatements come later).
    return df.sort_values(["tag_rank", "filed"]).drop_duplicates(keys, keep="first")


def _near(a: pd.Timestamp, b: pd.Timestamp, days: int = 7) -> bool:
    return abs((a - b).days) <= days


def ttm_from_flows(g: pd.DataFrame) -> list[tuple[pd.Timestamp, float, pd.Timestamp]]:
    """Derive discrete quarters (incl. Q2/Q3/Q4 from year-to-date and annual figures), then TTM sums.

    g: rows for one ticker/concept with columns start, end, value, filed.
    Returns list of (period_end, ttm_value, known_date).
    """
    g = g.dropna(subset=["start"]).copy()
    if g.empty:
        return []
    g["dur"] = (g["end"] - g["start"]).dt.days
    rows = list(g[["start", "end", "value", "filed", "dur"]].itertuples(index=False, name=None))

    def bucket(lo, hi):
        return [r for r in rows if lo <= r[4] <= hi]

    q_rows, h_rows, n_rows, fy_rows = bucket(75, 105), bucket(165, 195), bucket(255, 285), bucket(345, 385)

    quarters: dict[pd.Timestamp, tuple[float, pd.Timestamp]] = {}
    for s, e, v, f, _ in q_rows:
        if e not in quarters or f < quarters[e][1]:
            quarters[e] = (v, f)

    def derive(long_rows, short_rows):
        # long YTD minus shorter YTD with the same start -> the latest quarter
        for s, e, v, f, _ in long_rows:
            if e in quarters:
                continue
            for s2, e2, v2, f2, _ in short_rows:
                if _near(s, s2) and e2 < e:
                    quarters[e] = (v - v2, max(f, f2))
                    break

    derive(h_rows, q_rows)   # Q2 = H1 - Q1
    derive(n_rows, h_rows)   # Q3 = 9M - H1
    derive(fy_rows, n_rows)  # Q4 = FY - 9M

    ttm: dict[pd.Timestamp, tuple[float, pd.Timestamp]] = {}
    ends = sorted(quarters)
    for i in range(3, len(ends)):
        window = ends[i - 3 : i + 1]
        gaps = np.diff([d.toordinal() for d in window])
        if np.all((gaps >= 75) & (gaps <= 105)):
            val = sum(quarters[d][0] for d in window)
            known = max(quarters[d][1] for d in window)
            ttm[ends[i]] = (val, known)
    for s, e, v, f, _ in fy_rows:  # an annual report is itself a TTM observation
        if e not in ttm or f < ttm[e][1]:
            ttm[e] = (v, f)
    return [(e, v, k) for e, (v, k) in sorted(ttm.items())]


def build_pit(facts: pd.DataFrame) -> pd.DataFrame:
    """Raw facts (from edgar.facts_to_long) -> PIT table [ticker, concept, end, value, known]."""
    if facts.empty:
        return pd.DataFrame(columns=PIT_COLUMNS)
    out = []
    stock = _dedupe(facts[facts["kind"] == "stock"], ["ticker", "concept", "end"])
    out.append(stock.rename(columns={"filed": "known"})[PIT_COLUMNS])

    flow = _dedupe(facts[facts["kind"] == "flow"], ["ticker", "concept", "start", "end"])
    recs = []
    for (t, c), g in flow.groupby(["ticker", "concept"], sort=False):
        for e, v, k in ttm_from_flows(g):
            recs.append((t, c, e, v, k))
    out.append(pd.DataFrame(recs, columns=PIT_COLUMNS))
    pit = pd.concat(out, ignore_index=True)
    pit["end"] = pd.to_datetime(pit["end"])
    pit["known"] = pd.to_datetime(pit["known"])
    return pit.sort_values(["ticker", "concept", "end"]).reset_index(drop=True)


def asof_snapshot(
    pit: pd.DataFrame,
    date: pd.Timestamp,
    lag_days: int = 1,
    max_staleness_days: int = 200,
    year_ago_tolerance: int = 45,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (current, year_ago) wide frames indexed by ticker with one column per concept.

    current  = latest period whose value was public by date - lag_days
    year_ago = the period ~365 days before that, as it was known at the same date
    """
    date = pd.Timestamp(date)
    cutoff = date - pd.Timedelta(days=lag_days)
    sub = pit[pit["known"] <= cutoff]
    if sub.empty:
        empty = pd.DataFrame()
        return empty, empty
    idx = sub.groupby(["ticker", "concept"], sort=False)["end"].idxmax()
    cur = sub.loc[idx]
    cur = cur[cur["end"] >= date - pd.Timedelta(days=max_staleness_days)]
    current = cur.pivot(index="ticker", columns="concept", values="value")

    target = cur[["ticker", "concept", "end"]].rename(columns={"end": "cur_end"})
    m = sub.merge(target, on=["ticker", "concept"])
    m["dist"] = (m["end"] - (m["cur_end"] - pd.Timedelta(days=365))).dt.days.abs()
    m = m[m["dist"] <= year_ago_tolerance]
    if m.empty:
        return current, pd.DataFrame(index=current.index)
    m = m.loc[m.groupby(["ticker", "concept"], sort=False)["dist"].idxmin()]
    year_ago = m.pivot(index="ticker", columns="concept", values="value")
    return current, year_ago
