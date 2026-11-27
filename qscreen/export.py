"""Write the single JSON file the web front end reads."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Snapshot
from .factors import METRICS, PILLARS
from .gatekeeper import FLAG_LABELS
from .risk import daily_returns, risk_contributions, shrunk_cov, statistical_factor_model


def _clean(x, nd=5):
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return float(f"{x:.{nd}g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def build_payload(snap: Snapshot, close: pd.DataFrame, cfg: dict, bt: dict | None, attributions: list[dict], meta: dict) -> dict:
    comp = snap.scores["composite"].dropna().sort_values(ascending=False)
    names = list(comp.index)

    rets = daily_returns(close, snap.date, cfg["portfolio"]["cov_lookback"], names)
    cov = shrunk_cov(rets)
    B, D = statistical_factor_model(cov, k=8)
    vol_all = pd.Series(np.sqrt(np.diag(cov.values)), index=cov.index)
    port_vol, rc = risk_contributions(snap.weights, cov)

    stocks = []
    for rank, t in enumerate(names, start=1):
        if t not in cov.index:
            continue
        f, s = snap.factors.loc[t], snap.scores.loc[t]
        stocks.append(
            {
                "t": t,
                "n": meta["names"].get(t, t),
                "s": snap.sector[t],
                "rank": rank,
                "mcap": f["mcap"],
                "addv": f["addv"],
                "px": f["price"],
                "vol": vol_all[t],
                "comp": s["composite"],
                "p": {p: s[p] for p in PILLARS},
                "z": {m: s[f"z_{m}"] for m in METRICS},
                "raw": {m: f[m] for m in METRICS} | {k: f[k] for k in ("rev_growth", "rec_growth", "share_growth")},
                "flags": [k for k in FLAG_LABELS if bool(snap.flags.at[t, k])],
                "w": float(snap.weights.get(t, 0.0)),
                "removed": snap.removed.get(t),
                "b": list(B.loc[t].values),
                "d": D[t],
            }
        )

    payload = {
        "meta": meta["meta"]
        | {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "as_of": str(snap.date.date()),
            "config": {k: cfg[k] for k in ("universe", "scoring", "gatekeeper", "portfolio", "backtest")},
        },
        "metrics": {m: {"pillar": p, "dir": d} for m, (p, d) in METRICS.items()},
        "flag_labels": FLAG_LABELS,
        "bench_sector": snap.bench_sector.to_dict(),
        "pipeline_portfolio": {"weights": snap.weights.to_dict(), "vol": port_vol, "risk_contrib": rc.to_dict()},
        "stocks": stocks,
        "attribution": attributions,
    }
    if bt:
        r, ic = bt["returns"], bt["ic"]
        payload["backtest"] = {
            "dates": [str(d.date()) for d in r.index],
            "port": r["port"].tolist(),
            "port_gross": r["port_gross"].tolist(),
            "port_ungated": r["port_ungated"].tolist(),
            "bench_cw": r["bench_cw"].tolist(),
            "bench_ew": r["bench_ew"].tolist(),
            "turnover": r["turnover"].tolist(),
            "coverage": {k: r[c].tolist() for k, c in (("index", "cov_index"), ("priced", "cov_priced"), ("fundamentals", "cov_fundamentals"))},
            "ic": {c: ic[c].tolist() for c in ic.columns},
            "summary": bt["summary"],
            "gate_log": bt["gate_log"].tail(60).assign(date=lambda d: d["date"].astype(str)).to_dict("records") if len(bt["gate_log"]) else [],
        }
    return _clean(payload)


def write_json(payload: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path
