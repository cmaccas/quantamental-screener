"""Universe membership and sector labels."""
from __future__ import annotations

from io import StringIO

import pandas as pd

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _norm(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


def _split(s) -> set[str]:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return set()
    return {_norm(t) for t in str(s).split(",") if str(t).strip()}


def _wiki_tables(user_agent: str) -> list[pd.DataFrame]:
    import requests

    html = requests.get(WIKI_SP500, headers={"User-Agent": user_agent}, timeout=30).text
    return pd.read_html(StringIO(html))


def fetch_sp500_current(user_agent: str = "qscreen research") -> pd.DataFrame:
    """Today's S&P 500 members with GICS sectors. Columns: ticker, name, sector."""
    table = _wiki_tables(user_agent)[0]
    df = table.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = df["ticker"].map(_norm)
    return df[["ticker", "name", "sector"]]


def parse_change_table(tables: list[pd.DataFrame]) -> dict[str, str]:
    """Extract ticker -> company name from Wikipedia's "Selected changes" table.

    Handles both layouts pandas produces: a two-level header (Added/Removed over
    Ticker/Security), or the header rows read as data with positional columns
    [date, added ticker, added security, removed ticker, removed security, reason].
    """
    def flat(c):
        return " ".join(map(str, c)) if isinstance(c, tuple) else str(c)

    for t in tables:
        head = " ".join(flat(c) for c in t.columns) + " " + " ".join(t.head(3).astype(str).values.ravel())
        if "Removed" not in head or t.shape[1] < 5:
            continue
        cols = [flat(c) for c in t.columns]
        pairs = []
        for side in ("Added", "Removed"):
            tk = next((i for i, c in enumerate(cols) if side in c and "Ticker" in c), None)
            nm = next((i for i, c in enumerate(cols) if side in c and "Security" in c), None)
            if tk is not None and nm is not None:
                pairs.append((tk, nm))
        if not pairs:  # header parsed as data rows: fall back to positions
            pairs = [(1, 2), (3, 4)]
        out: dict[str, str] = {}
        for _, row in t.iterrows():
            for tk, nm in pairs:
                a, b = row.iloc[tk], row.iloc[nm]
                if isinstance(a, str) and isinstance(b, str) and a.strip() and a.strip() not in ("Ticker", "Added", "Removed"):
                    if b.strip() not in ("Security", "Added", "Removed"):
                        out.setdefault(_norm(a), b.strip())
        if out:
            return out
    return {}


def fetch_sp500_change_names(user_agent: str = "qscreen research") -> dict[str, str]:
    """Ticker -> company name for companies added to or removed from the index, from Wikipedia.

    Used only to identify companies since acquired or delisted, whose tickers are no longer in
    the SEC's ticker list. Best effort: returns {} (and says why) if the page layout changes.
    """
    try:
        tables = _wiki_tables(user_agent)
    except Exception as exc:
        print(f"  (Wikipedia change table unavailable: {exc})")
        return {}
    out = parse_change_table(tables)
    if not out:
        print(f"  (no change table recognised among {len(tables)} Wikipedia tables; shapes {[t.shape for t in tables]}; "
              f"columns of last: {[str(c) for c in tables[-1].columns][:8]})")
    return out


class Membership:
    """Who was in the universe on a given date.

    history_csv is a change log (columns: date, added, removed; the first row lists every member
    on the baseline date), as written by scripts/sync_membership.py. With it, membership is
    point-in-time. Dates after the log's last row use the current list. Without a log, every
    date uses the current list: survivorship-biased, and the output metadata says so.

    `canonical` maps historical symbols to the identifier used for data (e.g. FB -> META);
    symbols mapped to None could not be resolved and are dropped (and counted).
    """

    def __init__(self, current: list[str], history_csv: str | None = None):
        self.current = sorted({_norm(t) for t in current})
        self.snapshots: list[tuple[pd.Timestamp, frozenset]] | None = None
        self.canonical: dict[str, str | None] = {}
        if history_csv:
            h = pd.read_csv(history_csv, parse_dates=["date"], dtype={"added": str, "removed": str}).sort_values("date")
            if "tickers" in h.columns:  # also accept the full upstream format
                self.snapshots = [(d, frozenset(_split(s))) for d, s in zip(h["date"], h["tickers"])]
            else:
                cur: set[str] = set()
                snaps = []
                for d, a, r in zip(h["date"], h["added"], h["removed"]):
                    cur = (cur | _split(a)) - _split(r)
                    snaps.append((d, frozenset(cur)))
                self.snapshots = snaps

    @property
    def point_in_time(self) -> bool:
        return self.snapshots is not None

    @property
    def last_history_date(self) -> pd.Timestamp | None:
        return self.snapshots[-1][0] if self.snapshots else None

    def symbols(self, date: pd.Timestamp) -> list[str]:
        """Raw index symbols on `date`, before canonical mapping."""
        date = pd.Timestamp(date)
        if self.snapshots is None or date > self.snapshots[-1][0]:
            return list(self.current)
        chosen = self.snapshots[0][1]
        for d, s in self.snapshots:
            if d <= date:
                chosen = s
            else:
                break
        return sorted(chosen)

    def symbols_between(self, start, end=None) -> list[str]:
        """Every symbol that was a member at any point in [start, end]."""
        start = pd.Timestamp(start)
        out = set(self.symbols(start))
        if self.snapshots:
            for d, s in self.snapshots:
                if d > start and (end is None or d <= pd.Timestamp(end)):
                    out |= s
        out |= set(self.current)
        return sorted(out)

    def members(self, date: pd.Timestamp) -> list[str]:
        """Data identifiers for the members on `date` (unresolved symbols dropped)."""
        out = []
        for s in self.symbols(date):
            c = self.canonical.get(s, s)
            if isinstance(c, str) and c:   # None/NaN = unresolved
                out.append(c)
        return sorted(set(out))

    def all_tickers(self) -> list[str]:
        if self.snapshots is None:
            return self.current
        out = set(self.current)
        for _, s in self.snapshots:
            out |= s
        return sorted(out)
