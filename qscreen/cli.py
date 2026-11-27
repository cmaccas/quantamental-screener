"""Command line entry point.

    qscreen demo --out web/data/screener_output.json         # synthetic data, no network
    qscreen run  --config config.toml --out web/data/screener_output.json
"""
from __future__ import annotations

import argparse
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
    path = write_json(payload, out)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB): {len(payload['stocks'])} scored names, "
          f"{len(snap.weights)} holdings as of {snap.date.date()}")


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
    _finish(data, cfg, bt, None, meta, args.out)


def cmd_run(args) -> None:
    from .data.edgar import EdgarClient, download_facts
    from .data.famafrench import download_factors
    from .data.prices import download_yfinance, load_price_csv
    from .data.universe import Membership, fetch_sp500_current
    from .fundamentals import build_pit
    from .gatekeeper import load_overrides

    cfg = load_config(args.config)
    dc, uc = cfg["data"], cfg["universe"]
    ua = os.environ.get("SEC_USER_AGENT") or dc["sec_user_agent"]

    print("1/5 universe")
    current = fetch_sp500_current(ua)
    membership = Membership(current["ticker"].tolist(), uc["constituents_history_csv"] or None)
    tickers = membership.all_tickers()
    meta = current.set_index("ticker")[["name", "sector"]].reindex(tickers)
    meta["name"] = meta["name"].fillna(pd.Series(tickers, index=tickers))
    meta["sector"] = meta["sector"].fillna("Unknown")

    print(f"2/5 SEC EDGAR fundamentals for {len(tickers)} companies (cached after first run)")
    client = EdgarClient(ua, dc["cache_dir"])
    pit = build_pit(download_facts(client, tickers))

    print("3/5 prices")
    if args.prices_csv:
        close, volume = load_price_csv(args.prices_csv)
    else:
        close, volume = download_yfinance(tickers, dc["price_history_start"], dc["cache_dir"])
    close = close.dropna(axis=1, how="all")

    data = Data(pit=pit, close=close, volume=volume.reindex(columns=close.columns), meta=meta,
                membership=membership, overrides=load_overrides(args.overrides))

    bt = None
    ff = None
    if not args.no_backtest:
        print("4/5 backtest")
        bt = run_backtest(data, cfg)
        try:
            ff = download_factors(dc["cache_dir"])
        except Exception as exc:  # network hiccup should not kill the run
            print(f"  (Fama-French download failed: {exc}; using in-universe style factors only)")

    print("5/5 export")
    notes = [
        "Fundamentals: SEC EDGAR XBRL filings, point-in-time by filing date (first-reported values, no restatements).",
        "Prices: yfinance adjusted closes.",
    ]
    if not membership.point_in_time:
        notes.append("SURVIVORSHIP BIAS: backtest uses today's S&P 500 members for all history. Supply a historical constituents file for an unbiased test.")
    meta_block = {
        "mode": "live",
        "title": "Quantamental Screener",
        "universe_label": "S&P 500" + ("" if membership.point_in_time else " (current members)"),
        "point_in_time_universe": membership.point_in_time,
        "notes": notes,
    }
    _finish(data, cfg, bt, ff, meta_block, args.out)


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
    r.set_defaults(func=cmd_run)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
