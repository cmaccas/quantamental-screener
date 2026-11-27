"""Cross-sectional scoring: winsorize -> sector-neutral z-scores (shrunk toward the universe for
small sectors) -> pillar scores -> composite.

Design notes (each fixes a weakness of the naive approach):
* Winsorize across the whole universe, not within tiny sectors, so the clip points are stable.
* Small sectors (say 15 names) give noisy means/stdevs. Blending sector stats toward
  universe stats with weight n/(n+k) keeps the scores sector-neutral where there is enough
  data and stops a handful of names from producing extreme z-scores.
* Missing data is NOT set to zero (that quietly calls it "average"). A pillar is scored from
  the metrics a company has, if it has enough of them; otherwise the pillar is missing and
  the composite reweights over the pillars that exist. Quality and value are both required.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import METRICS, PILLARS


def winsorize(s: pd.Series, pct: float) -> pd.Series:
    if s.notna().sum() < 5:
        return s
    lo, hi = s.quantile(pct), s.quantile(1 - pct)
    return s.clip(lo, hi)


def shrunk_sector_z(x: pd.Series, sector: pd.Series, k: float, z_clip: float) -> pd.Series:
    valid = x.notna()
    mu_all, sd_all = x[valid].mean(), x[valid].std()
    if not np.isfinite(sd_all) or sd_all == 0:
        return pd.Series(np.nan, index=x.index)
    g = x[valid].groupby(sector[valid])
    stats = pd.DataFrame({"n": g.count(), "mu": g.mean(), "var": g.var(ddof=1)})
    stats["var"] = stats["var"].fillna(sd_all**2)
    w = stats["n"] / (stats["n"] + k)
    stats["mu_s"] = w * stats["mu"] + (1 - w) * mu_all
    stats["sd_s"] = np.sqrt(w * stats["var"] + (1 - w) * sd_all**2)
    mu = sector.map(stats["mu_s"])
    sd = sector.map(stats["sd_s"]).replace(0, np.nan)
    return ((x - mu) / sd).clip(-z_clip, z_clip)


def score(factors: pd.DataFrame, sectors: pd.Series, cfg: dict) -> pd.DataFrame:
    """Return frame with z_<metric>, pillar scores, and composite (re-standardised to mean 0, sd 1)."""
    sc = cfg["scoring"]
    out = pd.DataFrame(index=factors.index)
    sector = sectors.reindex(factors.index).fillna("Unknown")
    for m, (_, direction) in METRICS.items():
        if m not in factors:
            out[f"z_{m}"] = np.nan
            continue
        x = winsorize(factors[m].astype(float) * direction, sc["winsor_pct"])
        out[f"z_{m}"] = shrunk_sector_z(x, sector, sc["shrinkage_k"], sc["z_clip"])

    for p in PILLARS:
        cols = [f"z_{m}" for m, (pp, _) in METRICS.items() if pp == p]
        have = out[cols].notna().sum(axis=1)
        need = int(np.ceil(sc["min_metric_coverage"] * len(cols)))
        out[p] = out[cols].mean(axis=1).where(have >= max(need, 1))

    weights = pd.Series(sc["weights"], dtype=float).reindex(PILLARS).fillna(0)
    pill = out[PILLARS]
    w = pill.notna().mul(weights, axis=1)
    comp = (pill.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    comp = comp.where(pill["quality"].notna() & pill["value"].notna())
    out["composite"] = (comp - comp.mean()) / comp.std()
    return out
