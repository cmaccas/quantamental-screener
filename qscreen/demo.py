"""Synthetic market for demos and tests. Every company here is FICTIONAL.

Produces data in exactly the shapes the live loaders produce (PIT fundamentals table, price
and volume panels, metadata, membership), so the same pipeline code runs end to end.
A small, noisy return premium is built in for quality, cheapness and improving margins,
and a penalty for companies with aggressive accounting. The backtest then shows realistic
(not spectacular) signal strength. None of these results describe real markets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data.universe import Membership
from .engine import Data

SECTORS = {
    "Information Technology": (46, 0.22, 22.0),   # count, base operating margin, base EV/EBIT
    "Health Care": (40, 0.17, 18.0),
    "Industrials": (44, 0.13, 16.0),
    "Consumer Discretionary": (36, 0.10, 17.0),
    "Consumer Staples": (24, 0.12, 18.0),
    "Energy": (18, 0.14, 9.0),
    "Materials": (16, 0.13, 12.0),
    "Utilities": (14, 0.20, 15.0),
    "Communication Services": (18, 0.18, 16.0),
    "Financials": (30, 0.28, 11.0),
    "Real Estate": (14, 0.35, 20.0),
}

_A = ["Ar", "Bel", "Cor", "Dun", "El", "Fen", "Gal", "Hal", "Ix", "Jun", "Kel", "Lor", "Mar", "Nor", "Ost", "Pel",
      "Quor", "Ros", "Sel", "Tam", "Ul", "Ver", "Wex", "Yor", "Zan", "Cal", "Bry", "Dor", "Esk", "Fal"]
_B = ["vex", "mont", "vane", "more", "stree", "wick", "dra", "cyon", "ora", "ell", "ton", "ix", "ion", "ara", "en",
      "ford", "is", "wyn", "ant", "ius"]
_C = {"Information Technology": ["Systems", "Software", "Semiconductor", "Networks"],
      "Health Care": ["Therapeutics", "Medical", "Health", "Biosciences"],
      "Industrials": ["Industries", "Aerospace", "Machinery", "Logistics"],
      "Consumer Discretionary": ["Brands", "Retail", "Motors", "Leisure"],
      "Consumer Staples": ["Foods", "Beverage", "Household", "Farms"],
      "Energy": ["Energy", "Petroleum", "Resources", "Midstream"],
      "Materials": ["Materials", "Chemicals", "Metals", "Packaging"],
      "Utilities": ["Power", "Utilities", "Water", "Electric"],
      "Communication Services": ["Media", "Telecom", "Interactive", "Broadcasting"],
      "Financials": ["Bancorp", "Financial", "Insurance", "Capital"],
      "Real Estate": ["Realty", "Properties", "REIT", "Land"]}


def _make_names(rng, n_by_sector):
    used_t, used_n, out = set(), set(), []
    for sector, n in n_by_sector.items():
        k = 0
        while k < n:
            base = rng.choice(_A) + rng.choice(_B)
            name = f"{base} {rng.choice(_C[sector])}"
            letters = (base.upper() + "XQZ").replace(" ", "")
            t = letters[0] + "".join(rng.choice(list(letters[1:]), size=3))
            if name in used_n or t in used_t:
                continue
            used_n.add(name)
            used_t.add(t)
            out.append((t, name, sector))
            k += 1
    return out


def make_demo_data(seed: int = 7, start: str = "2012-01-01", end: str = "2026-10-30") -> tuple[Data, dict]:
    rng = np.random.default_rng(seed)
    comp = _make_names(rng, {s: v[0] for s, v in SECTORS.items()})
    N = len(comp)
    tickers = [c[0] for c in comp]
    sectors = np.array([c[2] for c in comp])
    sec_list = list(SECTORS)
    sec_idx = np.array([sec_list.index(s) for s in sectors])
    base_margin = np.array([SECTORS[s][1] for s in sectors])
    base_mult = np.array([SECTORS[s][2] for s in sectors])

    # ---------- quarterly fundamentals ----------
    qends = pd.date_range(start, end, freq="QE")
    Q = len(qends)
    quality = np.zeros((N, Q))
    quality[:, 0] = rng.normal(0, 1, N)
    for t in range(1, Q):
        quality[:, t] = 0.95 * quality[:, t - 1] + np.sqrt(1 - 0.95**2) * rng.normal(0, 1, N)
    growth = rng.normal(0.012, 0.01, N)[:, None] + 0.004 * quality + rng.normal(0, 0.03, (N, Q))
    rev_q = np.exp(np.log(rng.lognormal(np.log(1.5e9), 0.8, N))[:, None] + np.cumsum(growth, axis=1))
    margin = base_margin[:, None] + 0.05 * quality + rng.normal(0, 0.015, (N, Q))
    ebit_q = rev_q * margin
    da_q = rev_q * rng.uniform(0.02, 0.08, N)[:, None]
    ni_q = ebit_q * 0.75 - rev_q * 0.01
    manip = np.zeros((N, Q), dtype=bool)  # aggressive-accounting episodes: earnings run ahead of cash
    for i in rng.choice(N, size=int(N * 0.08), replace=False):
        s0 = rng.integers(8, Q - 6)
        manip[i, s0 : s0 + rng.integers(3, 7)] = True
    cfo_q = ni_q * (1.05 + 0.08 * quality) + da_q + rng.normal(0, 0.02, (N, Q)) * rev_q
    cfo_q = np.where(manip, ni_q * rng.uniform(-0.6, 0.3, (N, Q)), cfo_q)
    capex_q = da_q * rng.uniform(0.8, 1.4, N)[:, None]
    dso = rng.uniform(40, 75, N)[:, None] / 91 * np.ones((N, Q))
    dso = np.where(manip, dso * np.cumsum(manip, axis=1).clip(0, 4) * 0.35 + dso, dso)
    receivables = rev_q * dso
    assets = rev_q * 4 / rng.uniform(0.5, 1.4, N)[:, None]
    lev = np.clip(rng.normal(0.30, 0.12, N) - 0.05 * quality[:, 0], 0.02, 0.7)[:, None]
    debt = assets * lev
    cash = assets * rng.uniform(0.03, 0.15, N)[:, None]
    equity = assets - debt - assets * 0.25
    diluter = rng.random(N) < 0.10
    sh_growth = np.where(diluter, 0.012, -0.004)[:, None] + rng.normal(0, 0.002, (N, Q))
    shares0 = rng.lognormal(np.log(3e8), 0.6, N)
    shares = shares0[:, None] * np.exp(np.cumsum(sh_growth, axis=1))

    lag = rng.integers(25, 45, (N, Q))
    lag[:, qends.month == 12] += 25  # 10-K takes longer
    known = qends.values[None, :] + lag.astype("timedelta64[D]")

    def ttm(a):
        out = np.full_like(a, np.nan)
        out[:, 3:] = a[:, 3:] + a[:, 2:-1] + a[:, 1:-2] + a[:, :-3]
        return out

    flows = {"revenue": ttm(rev_q), "ebit": ttm(ebit_q), "net_income": ttm(ni_q), "cfo": ttm(cfo_q),
             "capex": ttm(capex_q), "da": ttm(da_q)}
    stocks = {"assets": assets, "equity": equity, "cash": cash, "debt_lt": debt * 0.85, "debt_st": debt * 0.15,
              "receivables": receivables, "shares": shares}
    recs = []
    for concept, arr in (flows | stocks).items():
        for i in range(N):
            for q in range(Q):
                if np.isfinite(arr[i, q]):
                    recs.append((tickers[i], concept, qends[q], float(arr[i, q]), known[i, q]))
    pit = pd.DataFrame(recs, columns=["ticker", "concept", "end", "value", "known"])
    pit["known"] = pd.to_datetime(pit["known"])

    # ---------- daily prices with a PIT-observable premium ----------
    days = pd.bdate_range(start, end)
    T = len(days)
    beta = rng.uniform(0.7, 1.4, N)
    idio = rng.uniform(0.18, 0.38, N) / np.sqrt(252)
    mkt = rng.normal(0.075 / 252, 0.16 / np.sqrt(252), T)
    secr = rng.normal(0, 0.10 / np.sqrt(252), (T, len(sec_list)))
    logp = np.zeros((T, N))
    ebit_ttm0 = np.nan_to_num(flows["ebit"][:, 3], nan=1e8)
    mcap0 = np.clip(ebit_ttm0, 5e7, None) * base_mult * np.exp(rng.normal(0, 0.3, N))
    logp[0] = np.log(mcap0 / shares[:, 3])
    month_id = days.year * 12 + days.month
    alpha_d = np.zeros(N)
    qpos = np.searchsorted(qends.values, days.values, side="right") - 1
    for t in range(1, T):
        if month_id[t] != month_id[t - 1]:
            # Recompute expected returns from what is publicly known today.
            avail = known <= days.values[t]
            last_q = np.where(avail.any(axis=1), Q - 1 - np.argmax(avail[:, ::-1], axis=1), 0)
            e = np.nan_to_num(flows["ebit"][np.arange(N), last_q], nan=0.0)
            mcap = np.exp(logp[t - 1]) * shares[np.arange(N), last_q]
            ey = np.log(np.clip(e, 1e6, None) * base_mult / mcap)  # >0 means cheap vs sector norm
            mchg = margin[np.arange(N), last_q] - margin[np.arange(N), np.maximum(last_q - 4, 0)]
            alpha_ann = (0.010 * quality[np.arange(N), last_q] + 0.035 * np.clip(ey, -1, 1)
                         + 0.25 * np.clip(mchg, -0.05, 0.05) - 0.10 * manip[np.arange(N), last_q])
            alpha_d = alpha_ann / 252
        logp[t] = logp[t - 1] + alpha_d + beta * mkt[t] + secr[t, sec_idx] + idio * rng.normal(0, 1, N) - 0.5 * idio**2
    close = pd.DataFrame(np.exp(logp), index=days, columns=tickers)
    dollar_vol = np.exp(logp) * shares[:, np.clip(qpos, 0, Q - 1)].T * 0.004 * rng.lognormal(0, 0.4, (T, N))
    volume = pd.DataFrame(dollar_vol / np.exp(logp), index=days, columns=tickers)

    meta = pd.DataFrame({"name": [c[1] for c in comp], "sector": sectors}, index=pd.Index(tickers, name="ticker"))
    pick = rng.choice(N, 3, replace=False)
    overrides = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-03-15", "2023-08-01", "2025-05-12"]),
            "ticker": [tickers[i] for i in pick],
            "action": ["exclude", "exclude", "include"],
            "reason": [
                "Demo: auditor change disclosed in 8-K, revisit after 10-K",
                "Demo: customer concentration >40% revealed on earnings call",
                "Demo: dilution flag reviewed, one-off acquisition financing, accept",
            ],
        }
    )
    data = Data(pit=pit, close=close, volume=volume, meta=meta, membership=Membership(tickers), overrides=overrides)
    return data, {"style_only": True}
