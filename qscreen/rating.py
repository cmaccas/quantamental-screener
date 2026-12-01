"""Data for the portfolio-rating page.

1. A broader stock universe: US-listed SEC filers above a size floor (not just the S&P 500),
   scored at the latest date against the S&P 500 universe's distributions, so every score is on
   the same scale.
2. Risk loadings for those stocks on the screener's statistical factor model, so the page can
   estimate a portfolio's volatility.
3. ETF look-through: each recognised US stock fund's latest SEC N-PORT holdings, mapped to rated
   companies, so a portfolio is rated on what it really owns.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data.edgar import facts_to_long
from .data.tickers import lookup_name, norm_name, sic_to_sector
from .factors import compute_factors
from .fundamentals import asof_snapshot, build_pit
from .gatekeeper import FLAG_LABELS, red_flags
from .risk import ANN, daily_returns, shrunk_cov
from .scoring import score

EXCHANGE_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/{period}.json"


# --------------------------------------------------------------------------- universe

def listed_companies(client) -> pd.DataFrame:
    """Common stocks on NYSE/Nasdaq from the SEC's ticker-exchange list (one row per company)."""
    data = client._get_json(EXCHANGE_URL, "company_tickers_exchange.json", 7)
    df = pd.DataFrame(data["data"], columns=data["fields"])
    df["ticker"] = df["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    df = df[df["exchange"].isin(["NYSE", "Nasdaq"])]
    ok = df["ticker"].str.fullmatch(r"[A-Z]{1,4}(-[A-Z])?|[A-Z]{5}") & ~df["ticker"].str.fullmatch(r"[A-Z]{4}[WURZ]")
    df = df[ok]
    df = df[~df["name"].str.upper().str.contains(r"ACQUISITION CORP|\bTRUST\b.*\bETF\b|\bETF\b|\bFUND\b", regex=True)]
    return df.drop_duplicates("cik")[["cik", "ticker", "name", "exchange"]]


def recent_frame(client, tax, tag, unit, quarters=6) -> pd.Series:
    """Latest value per CIK across the last few quarterly SEC 'frames' (one request per quarter)."""
    today = pd.Timestamp.today()
    out = {}
    for k in range(quarters, 0, -1):
        q = (today - pd.DateOffset(months=3 * k)).to_period("Q")
        try:
            data = client._get_json(FRAMES_URL.format(tax=tax, tag=tag, unit=unit, period=f"CY{q.year}Q{q.quarter}I"),
                                    f"frame_{tag}_{q}.json", 30)
        except Exception:
            continue
        for row in (data or {}).get("data", []):
            out[int(row["cik"])] = row["val"]
    return pd.Series(out, dtype=float)


def size_prefilter(client, companies: pd.DataFrame, min_float: float, min_assets: float) -> pd.DataFrame:
    float_ = recent_frame(client, "dei", "EntityPublicFloat", "USD")
    assets = recent_frame(client, "us-gaap", "Assets", "USD")
    c = companies.copy()
    c["float"] = c["cik"].map(float_)
    c["assets"] = c["cik"].map(assets)
    keep = (c["float"] >= min_float) | (c["float"].isna() & (c["assets"] >= min_assets))
    print(f"  size prefilter: {len(float_)} public-float and {len(assets)} asset values from SEC frames; "
          f"{int(keep.sum())} of {len(c)} listed companies pass")
    return c[keep]


def _parallel(fn, items, workers=6, label="", every=250):
    """Run fn over items with a few threads; the client's shared throttle keeps SEC's rate limit."""
    from concurrent.futures import ThreadPoolExecutor

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (k, v) in enumerate(zip(items, ex.map(fn, items))):
            out[k] = v
            if label and (i + 1) % every == 0:
                print(f"  {label}: {i + 1}/{len(items)}")
    return out


def company_sectors(client, ciks, cache_dir) -> pd.DataFrame:
    """SIC code and SEC name per CIK (cached compactly; SIC codes rarely change)."""
    path = Path(cache_dir) / "sic_map.pkl"
    known = pd.read_pickle(path) if path.exists() else pd.DataFrame(columns=["sic", "sec_name"])
    todo = [int(c) for c in ciks if int(c) not in known.index]

    def one(cik):
        try:
            sub = client._get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", None) or {}
            return (sub.get("sic"), sub.get("name"))
        except Exception:
            return (None, None)

    rows = _parallel(one, todo, label="SEC industry codes")
    if rows:
        known = pd.concat([known, pd.DataFrame.from_dict(rows, orient="index", columns=["sic", "sec_name"])])
        path.parent.mkdir(parents=True, exist_ok=True)
        known.to_pickle(path)
    return known


def download_recent_facts(client, ids: dict[str, int], years: int = 4) -> pd.DataFrame:
    """Company facts for many companies without caching the raw files; keeps recent rows only."""
    cutoff = pd.Timestamp.today() - pd.DateOffset(years=years)

    def one(t):
        try:
            payload = client.company_facts(int(ids[t]), cache=False)
        except Exception:
            return None
        if not payload:
            return None
        f = facts_to_long(payload, t)
        return f[f["end"] >= cutoff] if not f.empty else None

    res = _parallel(one, list(ids), label="EDGAR (broader universe)")
    frames = [f for f in res.values() if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_recent_prices(tickers: list[str], cache_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    start = (pd.Timestamp.today() - pd.DateOffset(days=420)).strftime("%Y-%m-%d")
    closes, vols = [], []
    for i in range(0, len(tickers), 200):
        chunk = tickers[i: i + 200]
        try:
            data = yf.download(chunk, start=start, auto_adjust=True, progress=False, group_by="column", threads=True)
            closes.append(data["Close"])
            vols.append(data["Volume"])
        except Exception as exc:
            print(f"  prices chunk failed ({exc})")
        time.sleep(1)
    close = pd.concat(closes, axis=1).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    volume = pd.concat(vols, axis=1).reindex(close.index)
    volume.index = close.index
    return close, volume


def project_loadings(core_close, ext_close, date, names_core, lookback=252, k=8) -> tuple[pd.DataFrame, pd.Series]:
    """Loadings of other stocks on the core statistical factors (same B, D convention as the
    screener's export: annualised, cov ~= B B' + diag(D))."""
    rc = daily_returns(core_close, date, lookback, names_core)
    cov = shrunk_cov(rc)
    vals, vecs = np.linalg.eigh(cov.values)
    order = np.argsort(vals)[::-1][:k]
    V, lam_d = vecs[:, order], np.clip(vals[order], 1e-12, None) / ANN
    R = (rc[cov.index] - rc[cov.index].mean()).fillna(0.0).to_numpy()
    F = R @ V / np.sqrt(lam_d)                      # unit-variance daily factor returns
    re = daily_returns(ext_close, date, lookback, list(ext_close.columns))
    re = re.loc[re.index.intersection(rc.index)]
    F = pd.DataFrame(F, index=rc.index).loc[re.index].to_numpy()
    B, D = {}, {}
    for t in re.columns:
        x = re[t]
        ok = x.notna().to_numpy()
        if ok.mean() < 0.8:
            continue
        xv = (x[ok] - x[ok].mean()).to_numpy()
        b = (F[ok].T @ xv) / ok.sum() * np.sqrt(ANN)
        var = xv.var() * ANN
        B[t], D[t] = b, max(var - float(b @ b), 1e-4)
    return pd.DataFrame(B).T, pd.Series(D)


def broader_universe(client, data, snap, cfg, _unused, exclude_tickers, min_float=7e8, min_assets=1e9, min_mcap=1e9, min_addv=5e6):
    """Score companies outside the core universe against the core (S&P 500) distributions."""
    dc = cfg["data"]
    companies = listed_companies(client)
    companies = companies[~companies["ticker"].isin(exclude_tickers)]
    cands = size_prefilter(client, companies, min_float, min_assets)
    sic = company_sectors(client, cands["cik"], dc["cache_dir"])
    cands = cands.assign(sic=cands["cik"].map(sic["sic"]), sector=lambda d: d["sic"].map(sic_to_sector))
    excluded = set(cfg["universe"]["exclude_sectors"])
    unrated = {r.ticker: {"n": r.name, "s": r.sector, "why": f"{r.sector}: outside the methodology (ROIC, FCF and leverage don't describe these businesses)"}
               for r in cands[cands["sector"].isin(excluded)].itertuples()}
    excluded_ciks = set(cands.loc[cands["sector"].isin(excluded), "cik"].astype(int))
    cands = cands[~cands["sector"].isin(excluded)]
    ids = dict(zip(cands["ticker"], cands["cik"].astype(int)))
    print(f"  broader universe: {len(ids)} candidates outside the S&P 500 (financials and real estate excluded)")
    facts = download_recent_facts(client, ids)
    pit = build_pit(facts)
    close, volume = download_recent_prices(sorted(ids), dc["cache_dir"])
    date = snap.date
    cur, prev = asof_snapshot(pit, date, dc["filing_lag_days"], dc["max_staleness_days"])
    f = compute_factors(cur, prev, close, volume, date, sorted(ids))
    sector = cands.set_index("ticker")["sector"].reindex(f.index).fillna("Unknown")
    big = (f["mcap"] >= min_mcap) & (f["addv"] >= min_addv)
    for t in f.index[~big.fillna(False)]:
        unrated[t] = {"n": cands.set_index("ticker").at[t, "name"], "s": sector[t],
                      "why": "Below the size or liquidity floor ($1B market cap, $5M daily trading), or missing data"}
    f = f[big.fillna(False)]
    sc = score(f, sector[f.index], cfg, reference=(snap.factors, snap.sector))
    flags = red_flags(f, cfg)
    rated = sc["composite"].dropna().index
    for t in set(f.index) - set(rated):
        unrated[t] = {"n": cands.set_index("ticker").at[t, "name"], "s": sector[t], "why": "Missing quality or value data"}
    B, D = project_loadings(data.close, close[[t for t in rated if t in close.columns]], date, list(snap.scores["composite"].dropna().index))
    names = cands.set_index("ticker")
    stocks = []
    vol = daily_returns(close, date, 126, list(rated)).std() * np.sqrt(ANN)
    for t in rated:
        if t not in B.index:
            continue
        s, fr = sc.loc[t], f.loc[t]
        stocks.append({
            "t": t, "n": names.at[t, "name"].title() if names.at[t, "name"].isupper() else names.at[t, "name"],
            "s": sector[t], "cik": int(names.at[t, "cik"]), "mcap": fr["mcap"], "px": fr["price"], "vol": vol.get(t),
            "comp": s["composite"], "p": {p: s[p] for p in ("quality", "value", "momentum")},
            "flags": [k for k in FLAG_LABELS if bool(flags.at[t, k])], "b": list(B.loc[t].values), "d": D[t], "ext": True,
        })
    print(f"  broader universe: {len(stocks)} additional companies rated")
    return stocks, unrated, excluded_ciks


# --------------------------------------------------------------------------- ETF look-through

def load_fund_list(path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", dtype=str).fillna("")
    df["ticker"] = df["ticker"].str.upper()
    return df.drop_duplicates("ticker").set_index("ticker")


class Matcher:
    """N-PORT position names -> rated tickers (or a known reason they can't be rated)."""

    def __init__(self, rated: list[dict], known_unrated: dict, sec_index: dict, name_to_cik_extra: dict):
        self.by_name, self.by_cik = {}, {}
        for r in rated:
            self.by_name.setdefault(norm_name(r["n"]), r["t"])
            if r.get("cik"):
                self.by_cik[int(r["cik"])] = r["t"]
        self.unrated_names = {norm_name(v["n"]): v for v in known_unrated.values() if v.get("n")}
        self.sec = sec_index
        self.extra = name_to_cik_extra  # names of excluded (e.g. financial) companies -> CIK
        self.memo = {}

    def match(self, name: str, ticker: str | None):
        if name in self.memo:
            return self.memo[name]
        n = norm_name(name)
        hit = None
        if n in self.by_name:
            hit = ("rated", self.by_name[n])
        elif n in self.unrated_names:
            hit = ("unrated", self.unrated_names[n].get("why", ""))
        else:
            ciks = lookup_name(name, self.sec)
            rated = [self.by_cik[c] for c in ciks if c in self.by_cik]
            if len(set(rated)) == 1:
                hit = ("rated", rated[0])
            elif any(c in self.extra for c in ciks):
                hit = ("unrated", "Financials or real estate: outside the methodology")
        self.memo[name] = hit
        return hit


def fund_lookthrough(client, funds: pd.DataFrame, matcher: Matcher) -> dict:
    """Latest holdings per recognised fund, expressed as rated tickers' % of the fund's net assets."""
    from .data.nport import fetch_holdings, fund_ticker_map, list_filings

    fmap = fund_ticker_map(client).drop_duplicates("ticker").set_index("ticker")
    out = {}
    for t, row in funds.iterrows():
        kind = row["kind"]
        rec = {"kind": kind}
        if kind not in ("equity", "global"):
            out[t] = rec
            continue
        src = row["proxy"] or t
        if row["proxy"] == "" and t in ("DIA",):
            rec["status"] = "no_filing"
            out[t] = rec
            continue
        if src not in fmap.index:
            rec["status"] = "no_filing"
            out[t] = rec
            continue
        try:
            fl = list_filings(client, fmap.at[src, "seriesId"])
            if fl.empty:
                rec["status"] = "no_filing"
                out[t] = rec
                continue
            last = fl.iloc[-1]
            h = fetch_holdings(client, last["href"], last["accession"])
        except Exception as exc:
            rec.update(status="error", error=str(exc)[:160])
            out[t] = rec
            continue
        p = h.positions.copy()
        p = p[p["pct"].notna()]
        deriv = float(p.loc[p["derivative"], "pct"].abs().sum())
        eq = p[~p["derivative"] & p["asset_cat"].isin(["EC", "EP", ""]) & (p["pct"] > 0)]
        rated, unrated = {}, {"Non-US companies": 0.0, "Financials or real estate": 0.0, "Not matched or below size floor": 0.0}
        top = []
        for r in eq.itertuples():
            m = matcher.match(r.name, r.ticker)
            if m and m[0] == "rated":
                rated[m[1]] = rated.get(m[1], 0.0) + float(r.pct)
            elif r.country and r.country != "US":
                unrated["Non-US companies"] += float(r.pct)
            elif m and m[0] == "unrated" and "outside the methodology" in m[1]:
                unrated["Financials or real estate"] += float(r.pct)
            else:
                unrated["Not matched or below size floor"] += float(r.pct)
        for r in eq.nlargest(10, "pct").itertuples():
            m = matcher.match(r.name, r.ticker)
            top.append({"name": r.name, "pct": float(r.pct), "t": m[1] if m and m[0] == "rated" else None})
        cov = sum(rated.values()) / 100
        rec.update({
            "status": "derivatives" if deriv > 25 else ("rated" if cov >= 0.3 else "low_coverage"),
            "source": src, "filing_date": str(last["filing_date"].date()), "report_date": str(h.report_date.date()) if pd.notna(h.report_date) else None,
            "fund_name": h.series_name, "equity_pct": float(eq["pct"].sum()), "derivative_pct": deriv, "coverage": cov,
            "holdings": [[k, round(v, 4)] for k, v in sorted(rated.items(), key=lambda kv: -kv[1])],
            "unrated": {k: round(v, 3) for k, v in unrated.items() if v > 0}, "top": top, "n_positions": int(len(eq)),
        })
        out[t] = rec
    ok = sum(1 for v in out.values() if v.get("status") == "rated")
    print(f"  fund look-through: {ok} of {sum(1 for v in out.values() if v['kind'] in ('equity', 'global'))} stock funds rated")
    return out
