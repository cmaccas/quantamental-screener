"""Risk model: shrunk covariance, trailing vol, a compact statistical factor model for the web
front end, and risk contributions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

ANN = 252


def daily_returns(close: pd.DataFrame, date: pd.Timestamp, lookback: int, tickers) -> pd.DataFrame:
    cols = [t for t in tickers if t in close.columns]
    px = close.loc[:date, cols].tail(lookback + 1)
    return px.pct_change(fill_method=None).iloc[1:]


def trailing_vol(rets: pd.DataFrame, min_frac: float = 0.8) -> pd.Series:
    ok = rets.notna().mean() >= min_frac
    return (rets.std() * np.sqrt(ANN)).where(ok)


def shrunk_cov(rets: pd.DataFrame, min_frac: float = 0.8) -> pd.DataFrame:
    """Ledoit-Wolf shrunk, annualised covariance. Names with too little history are dropped."""
    ok = rets.columns[rets.notna().mean() >= min_frac]
    r = rets[ok]
    r = (r - r.mean()).fillna(0.0)
    if r.shape[1] == 0:
        return pd.DataFrame()
    lw = LedoitWolf().fit(r.values)
    return pd.DataFrame(lw.covariance_ * ANN, index=ok, columns=ok)


def statistical_factor_model(cov: pd.DataFrame, k: int = 8) -> tuple[pd.DataFrame, pd.Series]:
    """cov ~= B B' + diag(D). Lets the browser compute portfolio risk for any weights cheaply."""
    vals, vecs = np.linalg.eigh(cov.values)
    order = np.argsort(vals)[::-1][:k]
    B = vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))
    D = np.clip(np.diag(cov.values) - (B**2).sum(axis=1), 1e-6, None)
    return pd.DataFrame(B, index=cov.index), pd.Series(D, index=cov.index)


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> tuple[float, pd.Series]:
    """Portfolio vol and each holding's share of portfolio variance (sums to 1)."""
    w = w.reindex(cov.index).fillna(0.0)
    sigma_w = cov.values @ w.values
    var = float(w.values @ sigma_w)
    if var <= 0:
        return 0.0, pd.Series(0.0, index=w.index)
    rc = pd.Series(w.values * sigma_w / var, index=w.index)
    return float(np.sqrt(var)), rc[w > 0]
