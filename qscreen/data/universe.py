"""Universe membership and sector labels."""
from __future__ import annotations

from io import StringIO

import pandas as pd

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def fetch_sp500_current(user_agent: str = "qscreen research") -> pd.DataFrame:
    """Today's S&P 500 members with GICS sectors. Columns: ticker, name, sector."""
    import requests

    html = requests.get(WIKI_SP500, headers={"User-Agent": user_agent}, timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    df = table.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df[["ticker", "name", "sector"]]


class Membership:
    """Who was in the universe on a given date.

    With a history file (columns: date, tickers), membership is point-in-time.
    Without one, every date uses the current list. That is survivorship-biased, and the
    output metadata says so.
    """

    def __init__(self, current: list[str], history_csv: str | None = None):
        self.current = list(current)
        self.history = None
        if history_csv:
            h = pd.read_csv(history_csv, parse_dates=["date"]).sort_values("date")
            self.history = [(d, set(str(t).replace(".", "-") for t in s.split(","))) for d, s in zip(h["date"], h["tickers"])]

    @property
    def point_in_time(self) -> bool:
        return self.history is not None

    def all_tickers(self) -> list[str]:
        if self.history is None:
            return self.current
        out = set(self.current)
        for _, s in self.history:
            out |= s
        return sorted(out)

    def members(self, date: pd.Timestamp) -> list[str]:
        if self.history is None:
            return self.current
        chosen = self.history[0][1]
        for d, s in self.history:
            if d <= date:
                chosen = s
            else:
                break
        return sorted(chosen)
