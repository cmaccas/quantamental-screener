"""The quantamental gatekeeper: accounting red flags plus a manual override log.

The automatic flags catch what ratios miss. The override log (overrides.csv) records
your discretionary calls with a date and a reason. The backtest then measures whether
the gate helped, which turns "judgment" into something you can show evidence for.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FLAG_LABELS = {
    "receivables": "Receivables growing faster than revenue",
    "dilution": "Share count dilution",
    "accruals": "High accruals (earnings not backed by cash)",
    "cash_gap": "Positive net income but negative operating cash flow",
    "neg_ebitda": "Negative EBITDA",
}


def red_flags(f: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = cfg["gatekeeper"]
    flags = pd.DataFrame(False, index=f.index, columns=list(FLAG_LABELS))
    flags["receivables"] = (f["rec_growth"] - f["rev_growth"]) > g["receivables_gap"]
    flags["dilution"] = f["share_growth"] > g["dilution"]
    if f["accruals"].notna().sum() >= 10:
        flags["accruals"] = f["accruals"] >= f["accruals"].quantile(g["accrual_pct"])
    flags["cash_gap"] = (f["ni"] > 0) & (f["cfo"] < 0)
    flags["neg_ebitda"] = ~f["ebitda_pos"].astype(bool) & f["revenue"].notna()
    return flags.fillna(False).astype(bool)


def load_overrides(path: str | Path | None) -> pd.DataFrame:
    cols = ["date", "ticker", "action", "reason"]
    if not path or not Path(path).exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, parse_dates=["date"])
    df["action"] = df["action"].str.lower().str.strip()
    bad = set(df["action"]) - {"exclude", "include"}
    if bad:
        raise ValueError(f"overrides.csv: action must be 'exclude' or 'include', got {bad}")
    return df[cols].sort_values("date")


def eligible_after_gate(
    candidates: pd.Index, flags: pd.DataFrame, overrides: pd.DataFrame, date: pd.Timestamp, cfg: dict, use_auto: bool = True
) -> tuple[pd.Index, dict[str, str]]:
    """Apply automatic flag exclusions then manual overrides (latest override on or before `date` wins).

    Returns (eligible tickers, {ticker: reason} for everything removed).
    """
    removed: dict[str, str] = {}
    keep = set(candidates)
    if use_auto:
        n = flags.reindex(candidates).fillna(False).sum(axis=1)
        for t in n[n >= cfg["gatekeeper"]["exclude_if_flags_at_least"]].index:
            keep.discard(t)
            removed[t] = "auto: " + ", ".join(c for c in flags.columns if flags.at[t, c])
    if not overrides.empty:
        active = overrides[overrides["date"] <= date].groupby("ticker").tail(1)
        for _, r in active.iterrows():
            if r["ticker"] not in candidates:
                continue
            if r["action"] == "exclude":
                keep.discard(r["ticker"])
                removed[r["ticker"]] = "manual: " + str(r["reason"])
            elif r["action"] == "include":
                keep.add(r["ticker"])
                removed.pop(r["ticker"], None)
    return pd.Index([t for t in candidates if t in keep]), removed
