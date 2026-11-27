"""One point-in-time pass: universe -> factors -> scores -> gate -> sized portfolio."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data.universe import Membership
from .factors import compute_factors
from .fundamentals import asof_snapshot
from .gatekeeper import eligible_after_gate, red_flags
from .risk import daily_returns, shrunk_cov, trailing_vol
from .scoring import score
from .sizing import optimize_weights, score_inverse_vol, sector_caps_from_benchmark


@dataclass
class Data:
    pit: pd.DataFrame                 # PIT fundamentals [ticker, concept, end, value, known]
    close: pd.DataFrame               # adjusted close, date x ticker
    volume: pd.DataFrame
    meta: pd.DataFrame                # index ticker; columns name, sector
    membership: Membership
    overrides: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["date", "ticker", "action", "reason"]))


@dataclass
class Snapshot:
    date: pd.Timestamp
    factors: pd.DataFrame
    scores: pd.DataFrame
    flags: pd.DataFrame
    sector: pd.Series
    bench_sector: pd.Series
    removed: dict
    weights: pd.Series
    weights_ungated: pd.Series
    vol: pd.Series
    coverage: dict = field(default_factory=dict)


def select_sector_aware(ranked_names, sector: pd.Series, caps: dict, cap: float, top_n: int) -> list[str]:
    """Walk down the ranking and skip names whose sector can't absorb more weight.

    A name only adds usable capacity if its sector still has room under the sector cap
    (count x name cap < sector cap). Skipping the rest means the chosen set can always
    reach 100% when the universe allows it, and the next-best name in an open sector
    gets the slot instead of a name that would be capped to nothing.
    """
    chosen, used = [], {}
    for t in ranked_names:
        s = sector.get(t, "Unknown")
        if used.get(s, 0.0) + 1e-12 >= caps.get(s, 1.0):
            continue
        chosen.append(t)
        used[s] = used.get(s, 0.0) + cap
        if len(chosen) == top_n:
            break
    # Second pass: fill remaining slots with the next-best names; they share their sector's cap.
    for t in ranked_names:
        if len(chosen) == top_n:
            break
        if t not in chosen:
            chosen.append(t)
    return chosen


def capacity(chosen, sector: pd.Series, caps: dict, cap: float) -> float:
    n = pd.Series([sector.get(t, "Unknown") for t in chosen]).value_counts()
    return float(sum(min(caps.get(s, 1.0), k * cap) for s, k in n.items()))


def _select_and_size(ranked, data, date, cfg, sector, bench, w_prev):
    pc = cfg["portfolio"]
    pool = ranked.index[: pc["top_n"] * 5]  # deep enough to skip names in full sectors
    rets = daily_returns(data.close, date, max(pc["vol_lookback"], pc["cov_lookback"]), pool)
    vol = trailing_vol(rets.tail(pc["vol_lookback"])).dropna()
    pool = [t for t in pool if t in vol.index]
    if not pool:
        return pd.Series(dtype=float), vol
    cap = max(pc["max_weight"], 1.0 / min(pc["top_n"], len(pool)))
    band = pc["sector_band"]
    # If the constraints can't reach 100% (thin or very concentrated universe), widen the
    # sector band in 5-pt steps rather than failing; the band actually used is reported.
    for _ in range(20):
        caps = sector_caps_from_benchmark(bench, band, sector.reindex(pool).unique())
        chosen = select_sector_aware(pool, sector, caps, cap, pc["top_n"])
        if capacity(chosen, sector, caps, cap) >= 1 - 1e-9:
            break
        band += 0.05
    else:
        caps = {s: 1.0 for s in sector.reindex(pool).unique()}
        chosen = pool[: pc["top_n"]]
    cap = max(cap, 1.0 / len(chosen))
    if band > pc["sector_band"] + 1e-9:
        print(f"  note {pd.Timestamp(date).date()}: sector band widened to {band:.0%} to stay feasible")
    if pc["method"] == "optimize":
        cov = shrunk_cov(rets[chosen])
        w = optimize_weights(
            ranked[chosen], cov, sector, cap, caps, pc["risk_aversion"], w_prev, pc["turnover_max"]
        )
    else:
        w = score_inverse_vol(ranked[chosen], vol, sector, pc["gamma"], cap, caps)
    return w[w > 0].sort_values(ascending=False), vol


def run_snapshot(data: Data, date: pd.Timestamp, cfg: dict, w_prev: pd.Series | None = None, size_ungated: bool = True) -> Snapshot:
    date = pd.Timestamp(date)
    dc, uc = cfg["data"], cfg["universe"]
    members = data.membership.members(date)
    cur, prev = asof_snapshot(data.pit, date, dc["filing_lag_days"], dc["max_staleness_days"])
    f = compute_factors(cur, prev, data.close, data.volume, date, members)
    sector = data.meta["sector"].reindex(f.index).fillna("Unknown")
    # Coverage: how much of the real index on this date the backtest can actually see.
    symbols = data.membership.symbols(date)
    canon = data.membership.canonical
    last_px = data.close.loc[:date].tail(5).ffill().iloc[-1] if len(data.close.loc[:date]) else pd.Series(dtype=float)
    coverage = {
        "index": len(symbols),
        "resolved": sum(1 for x in symbols if isinstance(canon.get(x, x), str)),
        "priced": int(sum(1 for m in members if pd.notna(last_px.get(m)))),
        "fundamentals": int(f["mcap"].notna().sum()) if "mcap" in f else 0,
    }

    keep = ~sector.isin(uc["exclude_sectors"]) & (f["mcap"] >= uc["min_market_cap"]) & (f["addv"] >= uc["min_addv"])
    f = f[keep.fillna(False)]
    sector = sector[f.index]
    s = score(f, sector, cfg)
    flags = red_flags(f, cfg)

    scored = s["composite"].dropna()
    bench = f.loc[scored.index, "mcap"].groupby(sector[scored.index]).sum()
    bench = bench / bench.sum() if bench.sum() > 0 else bench
    ranked = scored.sort_values(ascending=False)

    gated_idx, removed = eligible_after_gate(ranked.index, flags, data.overrides, date, cfg, use_auto=True)
    w, vol = _select_and_size(ranked[gated_idx], data, date, cfg, sector, bench, w_prev)
    w_un = pd.Series(dtype=float)
    if size_ungated:
        w_un, _ = _select_and_size(ranked, data, date, cfg, sector, bench, None)
    coverage["scored"] = int(len(scored))
    return Snapshot(date, f, s, flags, sector, bench, removed, w, w_un, vol, coverage)


def rebalance_dates(close: pd.DataFrame, start: str, end: str | None) -> list[pd.Timestamp]:
    idx = close.index
    idx = idx[idx >= pd.Timestamp(start)]
    if end:
        idx = idx[idx <= pd.Timestamp(end)]
    s = pd.Series(idx, index=idx)
    return list(s.groupby([idx.year, idx.month]).max())


def forward_returns(close: pd.DataFrame, d0: pd.Timestamp, d1: pd.Timestamp, tickers) -> pd.Series:
    """Total return d0 -> d1. If a stock stops trading in between, use its last available price."""
    cols = [t for t in tickers if t in close.columns]
    window = close.loc[d0:d1, cols]
    p0 = window.iloc[0]
    p1 = window.ffill().iloc[-1]
    r = p1 / p0 - 1
    return r.replace([np.inf, -np.inf], np.nan)
