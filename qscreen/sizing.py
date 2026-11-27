"""Position sizing with hard constraints that are actually enforced (and checked for feasibility)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class InfeasibleError(ValueError):
    pass


def cap_weights(raw: pd.Series, cap: float) -> pd.Series:
    """Normalise positive `raw` to sum to 1 with no weight above `cap` (exact water-filling)."""
    raw = raw.clip(lower=0).astype(float)
    n = int((raw > 0).sum())
    if n * cap < 1 - 1e-12:
        raise InfeasibleError(f"{n} names x {cap:.1%} cap < 100%: raise max_weight or top_n")
    w = pd.Series(0.0, index=raw.index)
    free = raw > 0
    remaining = 1.0
    for _ in range(len(raw) + 1):
        w[free] = raw[free] / raw[free].sum() * remaining
        over = free & (w > cap + 1e-12)
        if not over.any():
            break
        w[over] = cap
        free &= ~over
        remaining = 1.0 - w[~free].sum()
    return w


def sector_caps_from_benchmark(bench: pd.Series, band: float, sectors) -> dict[str, float]:
    return {s: float(min(1.0, bench.get(s, 0.0) + band)) for s in sectors}


def project_constraints(target: pd.Series, sector: pd.Series, cap: float, sector_caps: dict[str, float]) -> pd.Series:
    """Closest weights to `target` (relative squared distance) satisfying name and sector caps."""
    sec = sector.reindex(target.index)
    total = target.groupby(sec).sum()
    if all(total.get(s, 0) <= sector_caps.get(s, 1.0) + 1e-9 for s in total.index):
        return target
    names_per = sec.value_counts()
    capacity = sum(min(sector_caps.get(s, 1.0), n * cap) for s, n in names_per.items())
    if capacity < 1 - 1e-9:
        raise InfeasibleError("sector caps and name cap cannot reach 100% with these names")
    t = target.values.clip(1e-6)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for s in names_per.index:
        mask = (sec == s).values
        cons.append({"type": "ineq", "fun": lambda w, m=mask, c=sector_caps.get(s, 1.0): c - w[m].sum()})
    res = minimize(
        lambda w: (((w - t) ** 2) / t).sum(),
        x0=np.minimum(t, cap) / np.minimum(t, cap).sum(),
        jac=lambda w: 2 * (w - t) / t,
        bounds=[(0, cap)] * len(t),
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = pd.Series(np.clip(res.x, 0, cap), index=target.index)
    return w / w.sum()


def score_inverse_vol(
    scores: pd.Series, vol: pd.Series, sector: pd.Series, gamma: float, cap: float, sector_caps: dict[str, float]
) -> pd.Series:
    """w_i ~ max(score_i, 0.01)^gamma / vol_i, then name and sector caps."""
    raw = scores.clip(lower=0.01) ** gamma / vol.reindex(scores.index).clip(lower=0.05)
    w = cap_weights(raw.dropna(), cap)
    return project_constraints(w, sector, cap, sector_caps)


def optimize_weights(
    scores: pd.Series,
    cov: pd.DataFrame,
    sector: pd.Series,
    cap: float,
    sector_caps: dict[str, float],
    risk_aversion: float,
    w_prev: pd.Series | None = None,
    turnover_max: float | None = None,
    ic: float = 0.05,
) -> pd.Series:
    """Mean-variance with Grinold-style alphas: alpha_i = IC * vol_i * score_i.

    max  alpha'w - lambda w'Sigma w   s.t. sum w = 1, 0 <= w <= cap, sector caps, turnover cap
    """
    names = [t for t in scores.index if t in cov.index]
    S = cov.loc[names, names].values
    vol = np.sqrt(np.diag(S))
    alpha = ic * vol * scores[names].values
    sec = sector.reindex(names)
    if len(names) * cap < 1:
        raise InfeasibleError("not enough names for the cap")
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for s in sec.unique():
        m = (sec == s).values
        cons.append({"type": "ineq", "fun": lambda w, m=m, c=sector_caps.get(s, 1.0): c - w[m].sum()})
    if w_prev is not None and turnover_max is not None and w_prev.sum() > 0:
        wp = w_prev.reindex(names).fillna(0).values
        forced = float(w_prev.drop(names, errors="ignore").sum())  # names leaving must be sold
        budget = max(turnover_max * 2 - forced, 0.0) + 1e-6       # two-sided budget
        cons.append({"type": "ineq", "fun": lambda w: budget - np.sqrt((w - wp) ** 2 + 1e-8).sum()})
    x0 = cap_weights(pd.Series(1.0, index=names), cap).values
    res = minimize(
        lambda w: -(alpha @ w) + risk_aversion * w @ S @ w,
        x0=x0,
        jac=lambda w: -alpha + 2 * risk_aversion * S @ w,
        bounds=[(0, cap)] * len(names),
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    w = pd.Series(np.clip(res.x, 0, cap), index=names)
    w[w < 1e-4] = 0
    return w / w.sum()
