"""Walk-forward monthly backtest. Every decision uses only data known at the rebalance date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Data, forward_returns, rebalance_dates, run_snapshot
from .factors import PILLARS


def _drift(w: pd.Series, r: pd.Series) -> pd.Series:
    if w.empty:
        return w
    grown = w * (1 + r.reindex(w.index).fillna(0))
    return grown / grown.sum()


def _period_return(w: pd.Series, r: pd.Series) -> float:
    return float((w * r.reindex(w.index).fillna(0)).sum()) if not w.empty else 0.0


def _turnover(w_new: pd.Series, w_old: pd.Series) -> float:
    """One-way turnover = half the sum of absolute weight changes."""
    allx = w_new.index.union(w_old.index)
    return 0.5 * float((w_new.reindex(allx).fillna(0) - w_old.reindex(allx).fillna(0)).abs().sum())


def _long_short(score: pd.Series, r: pd.Series) -> float:
    s = score.dropna()
    s = s[s.index.isin(r.dropna().index)]
    if len(s) < 15:
        return np.nan
    q = s.rank(pct=True)
    return float(r[q[q >= 2 / 3].index].mean() - r[q[q <= 1 / 3].index].mean())


def perf_stats(ret: pd.Series, bench: pd.Series | None = None, rf: pd.Series | None = None, periods: int = 12) -> dict:
    ret = ret.dropna()
    if ret.empty:
        return {}
    excess = ret - (rf.reindex(ret.index).fillna(0) if rf is not None else 0)
    wealth = (1 + ret).cumprod()
    years = len(ret) / periods
    out = {
        "cagr": float(wealth.iloc[-1] ** (1 / years) - 1),
        "vol": float(ret.std() * np.sqrt(periods)),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(periods)) if excess.std() > 0 else None,
        "max_drawdown": float((wealth / wealth.cummax() - 1).min()),
        "months": int(len(ret)),
    }
    if bench is not None:
        active = ret - bench.reindex(ret.index)
        out["active_return"] = float(active.mean() * periods)
        out["tracking_error"] = float(active.std() * np.sqrt(periods))
        out["info_ratio"] = float(active.mean() / active.std() * np.sqrt(periods)) if active.std() > 0 else None
        out["hit_rate"] = float((active > 0).mean())
    return out


def run_backtest(data: Data, cfg: dict, progress: bool = True) -> dict:
    bc = cfg["backtest"]
    dates = rebalance_dates(data.close, bc["start"], bc["end"] or None)
    cost = bc["cost_bps"] / 1e4
    recs, ics, quint, style, panel = [], [], [], [], []
    w_prev = pd.Series(dtype=float)
    w_prev_un = pd.Series(dtype=float)
    gate_rows = []

    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        snap = run_snapshot(data, d0, cfg, w_prev if not w_prev.empty else None)
        comp = snap.scores["composite"].dropna()
        universe = comp.index
        panel.append(snap.scores.loc[universe, ["composite", "quality", "value", "momentum"]].assign(date=d0))
        r = forward_returns(data.close, d0, d1, universe.union(snap.weights.index).union(snap.weights_ungated.index))
        ru = r.reindex(universe)

        to = _turnover(snap.weights, w_prev)
        to_un = _turnover(snap.weights_ungated, w_prev_un)
        gross = _period_return(snap.weights, r)
        gross_un = _period_return(snap.weights_ungated, r)
        mcap = snap.factors.loc[universe, "mcap"]
        recs.append(
            {
                "date": d1,
                "port_gross": gross,
                "port": gross - 2 * to * cost,
                "port_ungated": gross_un - 2 * to_un * cost,
                "bench_ew": float(ru.mean()),
                "bench_cw": float((ru.fillna(0) * mcap).sum() / mcap.sum()),
                "turnover": to,
                "n_holdings": int(len(snap.weights)),
                "n_universe": int(len(universe)),
                "cov_index": snap.coverage.get("index"),
                "cov_resolved": snap.coverage.get("resolved"),
                "cov_priced": snap.coverage.get("priced"),
                "cov_fundamentals": snap.coverage.get("fundamentals"),
            }
        )
        valid = ru.notna()
        ic_row = {"date": d1, "composite": comp[valid].corr(ru[valid], method="spearman")}
        for p in PILLARS:
            ps = snap.scores[p].reindex(universe)
            ok = valid & ps.notna()
            ic_row[p] = ps[ok].corr(ru[ok], method="spearman") if ok.sum() > 10 else np.nan
        ics.append(ic_row)
        if valid.sum() >= 25:
            q = pd.qcut(comp[valid].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            quint.append(ru[valid].groupby(q, observed=True).mean().rename(d1))
        style.append(
            {
                "date": d1,
                "MKT": float((ru.fillna(0) * mcap).sum() / mcap.sum()),
                "QUAL": _long_short(snap.scores["quality"].reindex(universe), ru),
                "VAL": _long_short(snap.scores["value"].reindex(universe), ru),
                "MOM": _long_short(snap.scores["momentum"].reindex(universe), ru),
            }
        )
        # Did the gate help? Compare names it removed (that would otherwise rank in the top N) with names kept.
        top_un = set(snap.weights_ungated.index)
        for t, why in snap.removed.items():
            if t in top_un:
                gate_rows.append({"date": d0, "ticker": t, "reason": why, "fwd_return": float(r.get(t, np.nan)), "port_return": gross})

        w_prev = _drift(snap.weights, r)
        w_prev_un = _drift(snap.weights_ungated, r)
        if progress and (i + 1) % 12 == 0:
            print(f"  backtest: {d1.date()} ({i + 1}/{len(dates) - 1})")

    res = pd.DataFrame(recs).set_index("date")
    ic = pd.DataFrame(ics).set_index("date")
    q = pd.DataFrame(quint)
    gate = pd.DataFrame(gate_rows)
    ic_mean = ic["composite"].mean()
    ic_sd = ic["composite"].std()
    summary = {
        "portfolio": perf_stats(res["port"], res["bench_cw"]),
        "portfolio_gross": perf_stats(res["port_gross"], res["bench_cw"]),
        "portfolio_ungated": perf_stats(res["port_ungated"], res["bench_cw"]),
        "benchmark_cw": perf_stats(res["bench_cw"]),
        "benchmark_ew": perf_stats(res["bench_ew"]),
        "avg_turnover": float(res["turnover"].mean()),
        "coverage": {
            "index_avg": float(res["cov_index"].mean()),
            "priced_pct": float((res["cov_priced"] / res["cov_index"]).mean()),
            "fundamentals_pct": float((res["cov_fundamentals"] / res["cov_index"]).mean()),
            "priced_pct_first": float(res["cov_priced"].iloc[0] / res["cov_index"].iloc[0]),
            "priced_pct_last": float(res["cov_priced"].iloc[-1] / res["cov_index"].iloc[-1]),
        },
        "ic_mean": float(ic_mean),
        "ic_ir": float(ic_mean / ic_sd * np.sqrt(12)) if ic_sd > 0 else None,
        "ic_t": float(ic_mean / ic_sd * np.sqrt(len(ic))) if ic_sd > 0 else None,
        "ic_hit": float((ic["composite"] > 0).mean()),
        "pillar_ic": {p: float(ic[p].mean()) for p in PILLARS},
        "quintile_ann": {int(k): float((1 + v).prod() ** (12 / len(q)) - 1) for k, v in q.items()} if len(q) else {},
        "gate": {
            "removed_count": int(len(gate)),
            "removed_avg_fwd": float(gate["fwd_return"].mean()) if len(gate) else None,
            "port_avg_fwd": float(gate["port_return"].mean()) if len(gate) else None,
        },
    }
    return {
        "returns": res,
        "ic": ic,
        "quintiles": q,
        "style_factors": pd.DataFrame(style).set_index("date"),
        "gate_log": gate,
        "summary": summary,
        "score_panel": pd.concat(panel).rename_axis("ticker").reset_index() if panel else pd.DataFrame(),
    }
