"""Factor engineering: raw metrics as of a date, from PIT fundamentals and prices."""
from __future__ import annotations

import numpy as np
import pandas as pd

TAX_RATE = 0.21

# metric -> (pillar, direction). direction +1 means higher is better.
METRICS: dict[str, tuple[str, int]] = {
    "roic": ("quality", +1),
    "accruals": ("quality", -1),          # (NI - CFO) / assets: earnings not backed by cash
    "net_debt_ebitda": ("quality", -1),
    "fcf_yield": ("value", +1),
    "ebit_yield": ("value", +1),
    "mom_12_1": ("momentum", +1),         # price momentum, skipping the latest month
    "margin_chg": ("momentum", +1),       # fundamental momentum: change in operating margin YoY
}

PILLARS = ["quality", "value", "momentum"]


def _col(df: pd.DataFrame, name: str, index: pd.Index) -> pd.Series:
    if df is None or df.empty or name not in df.columns:
        return pd.Series(np.nan, index=index)
    return df[name].reindex(index)


def compute_factors(
    cur: pd.DataFrame,
    prev: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    date: pd.Timestamp,
    tickers: list[str],
) -> pd.DataFrame:
    """One row per ticker with raw metrics, size/liquidity, and growth inputs for red flags."""
    date = pd.Timestamp(date)
    idx = pd.Index([t for t in tickers if t in close.columns], name="ticker")
    px_hist = close.loc[:date, idx]
    vol_hist = volume.loc[:date, idx]
    out = pd.DataFrame(index=idx)
    if len(px_hist) == 0:
        return out

    price = px_hist.ffill().iloc[-1]
    out["price"] = price
    out["addv"] = (px_hist * vol_hist).tail(63).mean()
    if len(px_hist) >= 253:
        out["mom_12_1"] = px_hist.iloc[-22] / px_hist.iloc[-253] - 1.0
    else:
        out["mom_12_1"] = np.nan

    c = lambda n: _col(cur, n, idx)  # noqa: E731
    p = lambda n: _col(prev, n, idx)  # noqa: E731

    shares = c("shares")
    out["mcap"] = price * shares
    debt = c("debt_lt").fillna(0) + c("debt_st").fillna(0)
    cash = c("cash").fillna(0)
    ebit, rev, ni, cfo = c("ebit"), c("revenue"), c("net_income"), c("cfo")
    capex, da, assets, equity = c("capex").fillna(0), c("da").fillna(0), c("assets"), c("equity")

    ev = (out["mcap"] + debt - cash).where(lambda s: s > 0)
    invested = (debt + equity - cash).where(lambda s: s > 0)
    ebitda = (ebit + da).where(lambda s: s > 0)

    out["ev"] = ev
    out["roic"] = ebit * (1 - TAX_RATE) / invested
    out["accruals"] = (ni - cfo) / assets.where(assets > 0)
    out["net_debt_ebitda"] = (debt - cash) / ebitda
    out["fcf_yield"] = (cfo - capex) / ev
    out["ebit_yield"] = ebit / ev
    margin = ebit / rev.where(rev > 0)
    margin_prev = p("ebit") / p("revenue").where(p("revenue") > 0)
    out["margin_chg"] = margin - margin_prev

    out["rev_growth"] = rev / p("revenue").where(p("revenue") > 0) - 1
    out["rec_growth"] = c("receivables") / p("receivables").where(p("receivables") > 0) - 1
    out["share_growth"] = shares / p("shares").where(p("shares") > 0) - 1
    out["ni"], out["cfo"], out["ebitda_pos"] = ni, cfo, ebitda.notna()
    out["revenue"] = rev
    return out.replace([np.inf, -np.inf], np.nan)
