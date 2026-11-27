"""Daily prices (total-return adjusted close) and volume.

Default source is yfinance (free). Known limits: delisted tickers are often missing,
which is another source of survivorship bias, and adjusted history can change after
the fact. For production research, swap in a vendor file that includes delisted names
(e.g. Sharadar SEP) via `load_price_csv`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def download_yfinance(tickers: list[str], start: str, cache_dir: str | Path = ".cache") -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    cache = Path(cache_dir) / "prices.pkl"
    if cache.exists():
        close, volume = pd.read_pickle(cache)
        if set(tickers) <= set(close.columns) and (pd.Timestamp.today() - close.index.max()).days <= 3:
            return close[tickers], volume[tickers]
    closes, vols = [], []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        data = yf.download(chunk, start=start, auto_adjust=True, progress=False, group_by="column", threads=True)
        closes.append(data["Close"])
        vols.append(data["Volume"])
        print(f"  prices: {min(i + 100, len(tickers))}/{len(tickers)}")
    close = pd.concat(closes, axis=1).sort_index()
    volume = pd.concat(vols, axis=1).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    volume.index = close.index
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((close, volume), cache)
    return close, volume


def load_price_csv(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long CSV with columns date, ticker, close (total-return adjusted), volume."""
    df = pd.read_csv(path, parse_dates=["date"])
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    volume = df.pivot(index="date", columns="ticker", values="volume").reindex(close.index)
    return close, volume
