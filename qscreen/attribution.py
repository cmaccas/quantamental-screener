"""Factor attribution: is the return alpha, or just known factor premia?"""
from __future__ import annotations

import numpy as np
import pandas as pd


def newey_west_ols(y: np.ndarray, X: np.ndarray, lags: int = 3) -> dict:
    """OLS with Newey-West (HAC) standard errors. X should already include a constant column."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = u[lag:].T @ u[:-lag]
        S += w * (g + g.T)
    cov = XtX_inv @ S @ XtX_inv * n / max(n - k, 1)
    se = np.sqrt(np.diag(cov))
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"beta": beta, "se": se, "t": beta / se, "r2": 1 - (e**2).sum() / ss_tot if ss_tot > 0 else np.nan, "n": n}


def attribute(port: pd.Series, factors: pd.DataFrame, rf_col: str | None = "RF", label: str = "") -> dict:
    """Regress monthly portfolio excess returns on factor returns."""
    port = port.copy()
    port.index = pd.to_datetime(port.index) + pd.offsets.MonthEnd(0)
    f = factors.copy()
    f.index = pd.to_datetime(f.index) + pd.offsets.MonthEnd(0)
    df = pd.concat([port.rename("port"), f], axis=1, join="inner").dropna()
    if len(df) < 24:
        return {"error": f"only {len(df)} overlapping months; need 24+"}
    rf = df[rf_col] if rf_col and rf_col in df else 0.0
    y = (df["port"] - rf).values
    names = [c for c in f.columns if c != rf_col]
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in names])
    r = newey_west_ols(y, X)
    return {
        "label": label,
        "factors": names,
        "beta": [float(b) for b in r["beta"][1:]],
        "t": [float(t) for t in r["t"][1:]],
        "alpha_ann": float(r["beta"][0] * 12),
        "alpha_t": float(r["t"][0]),
        "r2": float(r["r2"]),
        "n": int(r["n"]),
        "start": str(df.index.min().date()),
        "end": str(df.index.max().date()),
    }
