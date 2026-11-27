"""Load config.toml into a plain nested dict with defaults filled in."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULTS: dict = {
    "universe": {
        "source": "sp500_current",
        "constituents_history_csv": "",
        "ticker_aliases_csv": "data/ticker_aliases.csv",
        "former_names_csv": "data/former_member_names.csv",
        "min_market_cap": 2.0e9,
        "min_addv": 20.0e6,
        "exclude_sectors": ["Financials", "Real Estate"],
    },
    "data": {
        "sec_user_agent": "",
        "cache_dir": ".cache",
        "filing_lag_days": 1,
        "max_staleness_days": 200,
        "price_history_start": "2014-01-01",
    },
    "scoring": {
        "winsor_pct": 0.01,
        "shrinkage_k": 10,
        "z_clip": 3.0,
        "min_metric_coverage": 0.5,
        "weights": {"quality": 0.45, "value": 0.35, "momentum": 0.20},
    },
    "gatekeeper": {
        "receivables_gap": 0.15,
        "dilution": 0.03,
        "accrual_pct": 0.90,
        "exclude_if_flags_at_least": 2,
    },
    "portfolio": {
        "top_n": 30,
        "method": "inverse_vol",
        "gamma": 1.0,
        "max_weight": 0.05,
        "sector_band": 0.10,
        "vol_lookback": 126,
        "cov_lookback": 252,
        "risk_aversion": 4.0,
        "turnover_max": 0.40,
    },
    "backtest": {"start": "2017-01-31", "end": "", "rebalance": "M", "cost_bps": 10},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path, "rb") as f:
        return _merge(DEFAULTS, tomllib.load(f))
