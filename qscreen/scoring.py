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


def shrunk_sector_z(x: pd.Series, sector: pd.Series, k: float, z_clip: float, ref: tuple | None = None) -> pd.Series:
    """Sector-neutral z-scores. With `ref=(x_ref, sector_ref)`, means and spreads come from the
    reference set (e.g. the S&P 500 universe), so other companies are scored on the same scale."""
    xr, sr = ref if ref is not None else (x, sector)
    valid = xr.notna()
    mu_all, sd_all = xr[valid].mean(), xr[valid].std()
    if not np.isfinite(sd_all) or sd_all == 0:
        return pd.Series(np.nan, index=x.index)
    g = xr[valid].groupby(sr[valid])
    stats = pd.DataFrame({"n": g.count(), "mu": g.mean(), "var": g.var(ddof=1)})
    stats["var"] = stats["var"].fillna(sd_all**2)
    w = stats["n"] / (stats["n"] + k)
    stats["mu_s"] = w * stats["mu"] + (1 - w) * mu_all
    stats["sd_s"] = np.sqrt(w * stats["var"] + (1 - w) * sd_all**2)
    mu = sector.map(stats["mu_s"]).fillna(mu_all)          # a sector absent from the reference uses the universe
    sd = sector.map(stats["sd_s"]).fillna(sd_all).replace(0, np.nan)
    return ((x - mu) / sd).clip(-z_clip, z_clip)


def _metric_z(factors, sector, sc, reference=None) -> pd.DataFrame:
    out = pd.DataFrame(index=factors.index)
    for m, (_, direction) in METRICS.items():
        if m not in factors:
            out[f"z_{m}"] = np.nan
            continue
        raw = factors[m].astype(float) * direction
        if reference is None:
            x = winsorize(raw, sc["winsor_pct"])
            out[f"z_{m}"] = shrunk_sector_z(x, sector, sc["shrinkage_k"], sc["z_clip"])
        else:
            rf, rs = reference
            rraw = rf[m].astype(float) * direction if m in rf else pd.Series(dtype=float)
            xr = winsorize(rraw, sc["winsor_pct"])
            lo, hi = xr.min(), xr.max()                      # clip at the reference's winsor bounds
            x = raw.clip(lo, hi)
            out[f"z_{m}"] = shrunk_sector_z(x, sector, sc["shrinkage_k"], sc["z_clip"], (xr, rs.reindex(rf.index).fillna("Unknown")))
    return out


def _pillars_and_raw_composite(out: pd.DataFrame, sc: dict) -> pd.Series:
    for p in PILLARS:
        cols = [f"z_{m}" for m, (pp, _) in METRICS.items() if pp == p]
        have = out[cols].notna().sum(axis=1)
        need = int(np.ceil(sc["min_metric_coverage"] * len(cols)))
        out[p] = out[cols].mean(axis=1).where(have >= max(need, 1))
    weights = pd.Series(sc["weights"], dtype=float).reindex(PILLARS).fillna(0)
    pill = out[PILLARS]
    w = pill.notna().mul(weights, axis=1)
    comp = (pill.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    return comp.where(pill["quality"].notna() & pill["value"].notna())


def score(factors: pd.DataFrame, sectors: pd.Series, cfg: dict, reference: tuple | None = None) -> pd.DataFrame:
    """Return frame with z_<metric>, pillar scores, and composite (re-standardised to mean 0, sd 1).

    With reference=(ref_factors, ref_sectors), companies are scored against the reference
    universe's distributions (winsor bounds, sector means and spreads, composite scale) instead
    of their own, so a stock outside the S&P 500 gets a score directly comparable to members'.
    """
    sc = cfg["scoring"]
    sector = sectors.reindex(factors.index).fillna("Unknown")
    out = _metric_z(factors, sector, sc, reference)
    comp = _pillars_and_raw_composite(out, sc)
    if reference is None:
        mu, sd = comp.mean(), comp.std()
    else:
        rf, rs = reference
        rout = _metric_z(rf, rs.reindex(rf.index).fillna("Unknown"), sc)
        rcomp = _pillars_and_raw_composite(rout, sc)
        mu, sd = rcomp.mean(), rcomp.std()
    out["composite"] = (comp - mu) / sd
    return out
