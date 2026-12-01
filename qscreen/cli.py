"""Command line entry point.

    qscreen demo --out web/data/screener_output.json         # synthetic data, no network
    qscreen run  --config config.toml --out web/data/screener_output.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
import time

import pandas as pd

from .attribution import attribute
from .backtest import run_backtest
from .config import load_config
from .engine import Data, run_snapshot
from .export import build_payload, write_json


def _finish(data: Data, cfg: dict, bt: dict | None, ff: pd.DataFrame | None, meta_block: dict, out: str) -> None:
    last = data.close.index.max()
    snap = run_snapshot(data, last, cfg, size_ungated=False)
    attributions = []
    if bt:
        if ff is not None and not ff.empty:
            attributions.append(attribute(bt["returns"]["port"], ff, "RF", "Fama-French 5 + Momentum"))
        sf = bt["style_factors"].copy()
        attributions.append(attribute(bt["returns"]["port"], sf, None, "In-universe style factors (MKT, QUAL, VAL, MOM)"))
    payload = build_payload(snap, data.close, cfg, bt, attributions, {"names": data.meta["name"].to_dict(), "meta": meta_block})
    payload["aliases"], payload["unrated"] = rating_lookup(data, snap, cfg)
    path = write_json(payload, out)
    write_score_history(data, snap, bt, Path(out).with_name("score_history.csv.gz"))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB): {len(payload['stocks'])} scored names, "
          f"{len(snap.weights)} holdings as of {snap.date.date()}")
    return snap, payload


def rating_lookup(data: Data, snap, cfg: dict) -> tuple[dict, dict]:
    """For the portfolio-rating page: share-class aliases (GOOGL -> GOOG) and, for index members
    without a score, the reason (excluded sector, missing data, size or liquidity floor)."""
    aliases = {s: c for s, c in data.membership.canonical.items()
               if isinstance(c, str) and c != s and s in set(data.membership.current)}
    scored = set(snap.scores["composite"].dropna().index)
    excluded = set(cfg["universe"]["exclude_sectors"])
    last_px = data.close.ffill().iloc[-1] if len(data.close) else pd.Series(dtype=float)
    unrated = {}
    for t in data.membership.members(snap.date):
        if t in scored:
            continue
        sector = data.meta["sector"].get(t, "Unknown") if "sector" in data.meta else "Unknown"
        if sector in excluded:
            why = f"{sector}: outside the methodology (ROIC, FCF and leverage don't describe these businesses)"
        elif pd.isna(last_px.get(t)):
            why = "No price data"
        elif t in snap.factors.index:
            why = "Missing quality or value data"
        else:
            why = "Below the size or liquidity floor, or missing fundamentals"
        unrated[t] = {"n": data.meta["name"].get(t, t), "s": sector, "why": why}
    for s, c in aliases.items():  # explain aliases of unrated names too
        if c in unrated:
            unrated.setdefault(s, unrated[c])
    return aliases, unrated


def write_score_history(data: Data, snap, bt: dict | None, path: Path) -> None:
    """Monthly scores for every ranked company (plus the latest snapshot), keyed by SEC CIK, so
    other tools (the ETF allocator's holdings look-through) can reuse them point-in-time."""
    frames = [bt["score_panel"]] if bt and len(bt.get("score_panel", [])) else []
    last = snap.scores[["composite", "quality", "value", "momentum"]].dropna(subset=["composite"])
    frames.append(last.assign(date=snap.date).rename_axis("ticker").reset_index())
    df = pd.concat(frames, ignore_index=True)
    cik = data.meta["cik"] if "cik" in data.meta else pd.Series(dtype=float)
    df["cik"] = df["ticker"].map(cik)
    df["name"] = df["ticker"].map(data.meta["name"])
    df["sector"] = df["ticker"].map(data.meta["sector"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    cols = ["date", "ticker", "cik", "name", "sector", "composite", "quality", "value", "momentum"]
    df[cols].round(4).to_csv(path, index=False, compression="gzip")
    print(f"Wrote {path} ({len(df)} rows, {df['date'].nunique()} dates)")


def cmd_demo(args) -> None:
    from .demo import make_demo_data

    cfg = load_config(args.config) if args.config else load_config()
    t0 = time.time()
    data, _ = make_demo_data(seed=args.seed)
    print(f"Synthetic market: {len(data.meta)} fictional companies, {len(data.close)} trading days ({time.time() - t0:.1f}s)")
    bt = None if args.no_backtest else run_backtest(data, cfg)
    meta = {
        "mode": "demo",
        "title": "Quantamental Screener",
        "universe_label": "Synthetic universe (fictional companies)",
        "point_in_time_universe": True,
        "notes": [
            "DEMO DATA: every company, price and fundamental here is synthetic and fictional.",
            "The simulated market has a small built-in premium for quality, cheapness and improving margins, so results show how the tooling works, not how real markets behave.",
            "Run `qscreen run` with config.toml to produce live S&P 500 output from SEC EDGAR filings.",
        ],
    }
    snap, payload = _finish(data, cfg, bt, None, meta, args.out)
    import json
    from .rating import load_fund_list
    funds = {t: {"kind": r["kind"]} for t, r in load_fund_list("data/rating_etfs.csv").iterrows()}
    Path(args.out).with_name("rating_data.json").write_text(json.dumps(
        {"as_of": str(snap.date.date()), "ext_stocks": [], "ext_unrated": {}, "funds": funds, "demo": True}))


def build_universe(client, cfg: dict, ua: str):
    """Point-in-time membership plus a resolved identity (CIK, data ticker, sector) for every
    symbol that was in the index during the backtest. Returns (membership, resolution, meta)."""
    from .data.tickers import (CIK_LOOKUP_URL, first_member_dates, load_aliases, load_names, lookup_name,
                               make_chooser, parse_cik_lookup, resolve, sic_to_sector)
    from .data.universe import Membership, fetch_sp500_change_names, fetch_sp500_current

    uc, bc = cfg["universe"], cfg["backtest"]
    current = fetch_sp500_current(ua)
    hist = uc["constituents_history_csv"] or None
    membership = Membership(current["ticker"].tolist(), hist)
    symbols = membership.symbols_between(bc["start"]) if membership.point_in_time else membership.current
    sec_map = client.ticker_map()
    aliases = load_aliases(uc.get("ticker_aliases_csv", "data/ticker_aliases.csv"))
    res = resolve(symbols, set(membership.current), sec_map, aliases)
    if (res["method"] == "unresolved").any():
        names = fetch_sp500_change_names(ua)  # best effort; Wikipedia currently has no change table
        curated, pinned = load_names(uc.get("former_names_csv", "data/former_member_names.csv"))
        names.update(curated)
        try:
            index = parse_cik_lookup(client.get_text(CIK_LOOKUP_URL, "cik-lookup-data.txt"))
        except Exception as exc:
            print(f"  (SEC name lookup unavailable: {exc})")
            index = {}
        todo = res.loc[res["method"] == "unresolved", "symbol"].tolist()
        named = [t for t in todo if t in names]
        hits = [t for t in named if lookup_name(names[t], index)]
        print(f"  name matching: {len(names)} company names, {len(index)} SEC name keys; "
              f"{len(named)}/{len(todo)} unresolved symbols have a name, {len(hits)} of those match an SEC name")
        miss = [f"{t}={names[t]!r}" for t in named if t not in hits][:20]
        if miss:
            print("  e.g. no SEC match: " + "; ".join(miss))
        chooser = make_chooser(client, first_member_dates(membership, todo), bc["start"])
        res = resolve(symbols, set(membership.current), sec_map, aliases, names, index, chooser, pinned)

    cur = current.set_index("ticker")
    meta = {}
    for _, r in res.dropna(subset=["canonical"]).iterrows():
        c = r["canonical"]
        if c in meta:
            continue
        if c in cur.index:
            meta[c] = (cur.at[c, "name"], cur.at[c, "sector"])
        elif r["symbol"] in cur.index:
            meta[c] = (cur.at[r["symbol"], "name"], cur.at[r["symbol"], "sector"])
        else:
            sub = client.submissions(int(r["cik"])) or {}
            meta[c] = (sub.get("name") or r["name"] or c, sic_to_sector(sub.get("sic")))
    meta_df = pd.DataFrame.from_dict(meta, orient="index", columns=["name", "sector"])
    meta_df["cik"] = res.dropna(subset=["canonical"]).drop_duplicates("canonical").set_index("canonical")["cik"]
    meta_df.index.name = "ticker"
    return membership, res, meta_df


def cmd_run(args) -> None:
    from .data.edgar import EdgarClient, download_facts_by_cik
    from .data.famafrench import download_factors
    from .data.prices import download_yfinance, load_price_csv
    from .data.tickers import first_member_dates, reject_reused
    from .fundamentals import build_pit
    from .gatekeeper import load_overrides

    cfg = load_config(args.config)
    dc, uc, bc = cfg["data"], cfg["universe"], cfg["backtest"]
    ua = os.environ.get("SEC_USER_AGENT") or dc["sec_user_agent"]
    client = EdgarClient(ua, dc["cache_dir"])

    print("1/6 universe and ticker resolution")
    membership, res, meta = build_universe(client, cfg, ua)
    print("  " + ", ".join(f"{k}: {v}" for k, v in res["method"].value_counts().items()))

    ids = res.dropna(subset=["canonical"]).drop_duplicates("canonical").set_index("canonical")["cik"].astype(int).to_dict()
    print(f"2/6 SEC EDGAR fundamentals for {len(ids)} companies (cached after first run)")
    facts = download_facts_by_cik(client, ids)
    res = reject_reused(res, facts, first_member_dates(membership, res["symbol"]), bc["start"])
    rejected = res.loc[res["method"] == "rejected_reused_ticker", "symbol"].tolist()
    if rejected:
        print(f"  rejected {len(rejected)} reused tickers: {rejected}")
    membership.canonical = {s: (c if isinstance(c, str) else None) for s, c in zip(res["symbol"], res["canonical"])}
    used = set(res["canonical"].dropna())
    facts = facts[facts["ticker"].isin(used)] if not facts.empty else facts
    pit = build_pit(facts)
    meta = meta[meta.index.isin(used)]

    print("3/6 prices")
    tickers = sorted(used)
    if args.prices_csv:
        close, volume = load_price_csv(args.prices_csv)
    else:
        close, volume = download_yfinance(tickers, dc["price_history_start"], dc["cache_dir"])
    no_price = sorted(set(tickers) - set(close.dropna(axis=1, how="all").columns))
    close = close.dropna(axis=1, how="all")
    former = set(res.loc[~res["symbol"].isin(membership.current), "canonical"].dropna())
    print(f"  no price history for {len(no_price)} of {len(tickers)} companies "
          f"({len(former & set(no_price))} of {len(former)} former members)")

    data = Data(pit=pit, close=close, volume=volume.reindex(columns=close.columns), meta=meta,
                membership=membership, overrides=load_overrides(args.overrides))

    bt = None
    ff = None
    if not args.no_backtest:
        print("4/6 backtest")
        bt = run_backtest(data, cfg)
        try:
            ff = download_factors(dc["cache_dir"])
        except Exception as exc:  # network hiccup should not kill the run
            print(f"  (Fama-French download failed: {exc}; using in-universe style factors only)")

    print("5/6 export")
    pit_u = membership.point_in_time
    counts = res["method"].value_counts().to_dict()
    n_former = int((~res["symbol"].isin(membership.current)).sum())
    notes = [
        "Fundamentals: SEC EDGAR XBRL filings, point-in-time by filing date (first-reported values, no restatements).",
        "Prices: yfinance adjusted closes. Free price data mostly lacks companies that were acquired or went bankrupt.",
    ]
    if pit_u:
        last = membership.last_history_date.date()
        notes.append(
            f"Universe: S&P 500 members as of each rebalance date (history from the fja05680/sp500 dataset through {last}; "
            f"today's Wikipedia list after that). {n_former} former members since {bc['start'][:4]} are included where data allows."
        )
        if bt:
            c = bt["summary"]["coverage"]
            notes.append(
                f"Coverage: on average {c['priced_pct']:.0%} of each month's index members had usable prices "
                f"({c['priced_pct_first']:.0%} at the start of the test, {c['priced_pct_last']:.0%} at the end). "
                "The missing names are mostly companies later acquired or delisted, so some survivorship bias remains."
            )
    else:
        notes.append("SURVIVORSHIP BIAS: backtest uses today's S&P 500 members for all history. Supply a historical constituents file for an unbiased test.")
    resolution = res.assign(priced=res["canonical"].isin(close.columns))[["symbol", "canonical", "method", "priced"]]
    resolution = resolution[~resolution["symbol"].isin(membership.current)]
    meta_block = {
        "mode": "live",
        "title": "Quantamental Screener",
        "universe_label": "S&P 500" + (" (point-in-time membership)" if pit_u else " (current members)"),
        "point_in_time_universe": pit_u,
        "notes": notes,
        "resolution": {
            "counts": {str(k): int(v) for k, v in counts.items()},
            "former_members": resolution.where(resolution.notna(), None).to_dict("records"),
        },
    }
    snap, payload = _finish(data, cfg, bt, ff, meta_block, args.out)
    if not args.no_rating:
        print("6/6 portfolio-rating data (broader universe, ETF look-through)")
        build_rating_data(client, data, snap, payload, cfg, Path(args.out).with_name("rating_data.json"))


def build_rating_data(client, data: Data, snap, payload: dict, cfg: dict, path: Path) -> None:
    import json

    from .data.tickers import CIK_LOOKUP_URL, parse_cik_lookup
    from .export import _clean
    from .rating import Matcher, broader_universe, fund_lookthrough, load_fund_list

    core_tickers = set(data.membership.current) | {c for c in data.membership.canonical.values() if isinstance(c, str)}
    ext, ext_unrated, excl_ciks = broader_universe(client, data, snap, cfg, None, core_tickers)
    cik = data.meta["cik"] if "cik" in data.meta else pd.Series(dtype=float)
    core = [{"t": s["t"], "n": s["n"], "cik": cik.get(s["t"])} for s in payload["stocks"]]
    excl_sectors = set(cfg["universe"]["exclude_sectors"])
    core_excl = {int(c) for t, c in cik.items() if pd.notna(c) and data.meta["sector"].get(t) in excl_sectors}
    try:
        sec_index = parse_cik_lookup(client.get_text(CIK_LOOKUP_URL, "cik-lookup-data.txt"))
    except Exception as exc:
        print(f"  (SEC name index unavailable: {exc})")
        sec_index = {}
    matcher = Matcher(core + ext, {**payload.get("unrated", {}), **ext_unrated}, sec_index, excl_ciks | core_excl)
    funds = fund_lookthrough(client, load_fund_list(cfg["universe"].get("rating_funds_csv", "data/rating_etfs.csv")), matcher)
    out = {"as_of": str(snap.date.date()), "ext_stocks": ext, "ext_unrated": ext_unrated, "funds": funds}
    path.write_text(json.dumps(_clean(out), separators=(",", ":")))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB): {len(ext)} more stocks, {len(funds)} funds")


def cmd_universe(args) -> None:
    """Resolve the point-in-time universe only and print a report (fast check, no backtest)."""
    from .data.edgar import EdgarClient

    cfg = load_config(args.config)
    ua = os.environ.get("SEC_USER_AGENT") or cfg["data"]["sec_user_agent"]
    client = EdgarClient(ua, cfg["data"]["cache_dir"])
    membership, res, meta = build_universe(client, cfg, ua)
    former = res[~res["symbol"].isin(membership.current)]
    print(f"current members: {len(membership.current)}; symbols in test window: {len(res)}; former: {len(former)}")
    print(former["method"].value_counts().to_string())
    for m in ("name_match", "unresolved"):
        sub = former[former["method"] == m]
        print(f"\n{m} ({len(sub)}):")
        print("; ".join(f"{r.symbol}={r.name}" + (f" [CIK {int(r.cik)}]" if pd.notna(r.cik) else "") for r in sub.itertuples()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="qscreen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run end to end on a synthetic market (no network)")
    d.add_argument("--config", default=None)
    d.add_argument("--out", default="web/data/screener_output.json")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--no-backtest", action="store_true")
    d.set_defaults(func=cmd_demo)
    r = sub.add_parser("run", help="live run: S&P 500, SEC EDGAR, yfinance")
    r.add_argument("--config", default="config.toml")
    r.add_argument("--out", default="web/data/screener_output.json")
    r.add_argument("--overrides", default="overrides.csv")
    r.add_argument("--prices-csv", default=None, help="long CSV date,ticker,close,volume instead of yfinance")
    r.add_argument("--no-backtest", action="store_true")
    r.add_argument("--no-rating", action="store_true", help="skip the portfolio-rating data (broader universe, ETF look-through)")
    r.set_defaults(func=cmd_run)
    u = sub.add_parser("universe", help="resolve the point-in-time universe and print a coverage report")
    u.add_argument("--config", default="config.toml")
    u.set_defaults(func=cmd_universe)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
