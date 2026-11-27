import numpy as np
import pandas as pd
import pytest

from qscreen.attribution import newey_west_ols
from qscreen.config import load_config
from qscreen.fundamentals import asof_snapshot, build_pit, ttm_from_flows
from qscreen.scoring import score, shrunk_sector_z
from qscreen.sizing import InfeasibleError, cap_weights, project_constraints

T = pd.Timestamp


def _facts(rows):
    df = pd.DataFrame(rows, columns=["ticker", "concept", "tag_rank", "kind", "start", "end", "value", "filed", "form"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


# ---------- point-in-time fundamentals ----------

def test_ttm_derives_quarters_from_ytd_and_annual():
    # FY2023 quarters 10, 20, 30, 40 (FY=100). 2024 reported as YTD: Q1=15, H1=35 (Q2=20), 9M=60 (Q3=25)
    g = pd.DataFrame(
        [
            ("2023-01-01", "2023-03-31", 10, "2023-05-01"),
            ("2023-01-01", "2023-06-30", 30, "2023-08-01"),
            ("2023-01-01", "2023-09-30", 60, "2023-11-01"),
            ("2023-01-01", "2023-12-31", 100, "2024-02-15"),
            ("2024-01-01", "2024-03-31", 15, "2024-05-01"),
            ("2024-01-01", "2024-06-30", 35, "2024-08-01"),
            ("2024-01-01", "2024-09-30", 60, "2024-11-01"),
        ],
        columns=["start", "end", "value", "filed"],
    )
    for c in ("start", "end", "filed"):
        g[c] = pd.to_datetime(g[c])
    ttm = {e: (v, k) for e, v, k in ttm_from_flows(g)}
    assert ttm[T("2023-12-31")][0] == 100
    # TTM at Q1-24 = Q2..Q4 of 2023 + Q1 2024 = 20 + 30 + 40 + 15
    assert ttm[T("2024-03-31")][0] == pytest.approx(105)
    # TTM at Q3-24 = Q4'23 + 15 + 20 + 25 = 100, known only once the 9M filing is out
    assert ttm[T("2024-09-30")] == (pytest.approx(100), T("2024-11-01"))


def test_asof_uses_only_filed_data_and_ignores_restatements():
    rows = [
        ("AAA", "assets", 0, "stock", None, "2024-03-31", 100, "2024-05-01", "10-Q"),
        ("AAA", "assets", 0, "stock", None, "2024-03-31", 999, "2025-05-01", "10-Q"),  # later restatement
        ("AAA", "assets", 0, "stock", None, "2024-06-30", 110, "2024-08-01", "10-Q"),
    ]
    pit = build_pit(_facts(rows))
    cur, _ = asof_snapshot(pit, T("2024-07-15"))
    assert cur.loc["AAA", "assets"] == 100          # June quarter not filed yet; restated value never used
    cur, _ = asof_snapshot(pit, T("2024-08-01"))
    assert cur.loc["AAA", "assets"] == 100          # filed today -> usable tomorrow (1-day lag)
    cur, _ = asof_snapshot(pit, T("2024-08-02"))
    assert cur.loc["AAA", "assets"] == 110


def test_asof_year_ago_lookup():
    rows = [("AAA", "shares", 0, "stock", None, e, v, f, "10-Q") for e, v, f in
            [("2023-06-30", 100, "2023-08-01"), ("2024-03-31", 103, "2024-05-01"), ("2024-06-30", 104, "2024-08-01")]]
    cur, prev = asof_snapshot(build_pit(_facts(rows)), T("2024-09-01"))
    assert cur.loc["AAA", "shares"] == 104 and prev.loc["AAA", "shares"] == 100


# ---------- sizing ----------

def test_cap_weights_exact_and_capped():
    raw = pd.Series([10, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    w = cap_weights(raw, 0.05)
    assert w.sum() == pytest.approx(1)
    assert w.max() <= 0.05 + 1e-12


def test_cap_weights_infeasible_raises():
    # The original Gemini loop silently returned bad weights here (15 names x 5% < 100%)
    with pytest.raises(InfeasibleError):
        cap_weights(pd.Series(np.ones(15)), 0.05)


def test_sector_projection_respects_caps():
    idx = [f"S{i}" for i in range(20)]
    target = pd.Series(np.r_[np.full(10, 0.08), np.full(10, 0.02)], index=idx)
    sector = pd.Series(["Tech"] * 10 + ["Other"] * 10, index=idx)
    w = project_constraints(target, sector, cap=0.10, sector_caps={"Tech": 0.5, "Other": 1.0})
    assert w.sum() == pytest.approx(1, abs=1e-6)
    assert w[sector == "Tech"].sum() <= 0.5 + 1e-6
    assert w.max() <= 0.10 + 1e-6


# ---------- scoring ----------

def test_small_sector_shrinkage_tames_extremes():
    x = pd.Series(np.r_[np.random.default_rng(0).normal(0, 1, 100), [5.0, 5.2, 5.1]])
    sector = pd.Series(["Big"] * 100 + ["Tiny"] * 3)
    z = shrunk_sector_z(x, sector, k=10, z_clip=10)
    # without shrinkage, the tiny sector would centre on ~5.1 and all three names score ~0
    assert z.iloc[-3:].mean() > 1.0


def test_missing_metrics_are_not_treated_as_average():
    cfg = load_config()
    n = 40
    rng = np.random.default_rng(1)
    f = pd.DataFrame({m: rng.normal(size=n) for m in
                      ["roic", "accruals", "net_debt_ebitda", "fcf_yield", "ebit_yield", "mom_12_1", "margin_chg"]},
                     index=[f"T{i}" for i in range(n)])
    f.loc["T0", ["fcf_yield", "ebit_yield"]] = np.nan     # no value data at all
    s = score(f, pd.Series("Sector", index=f.index), cfg)
    assert np.isnan(s.loc["T0", "composite"])               # excluded, not scored as average


# ---------- attribution ----------

def test_newey_west_recovers_betas():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(240, 2))
    y = 0.002 + X @ np.array([1.0, 0.5]) + rng.normal(0, 0.01, 240)
    r = newey_west_ols(y, np.column_stack([np.ones(240), X]))
    assert r["beta"][1] == pytest.approx(1.0, abs=0.02) and r["beta"][2] == pytest.approx(0.5, abs=0.02)


# ---------- end to end ----------

def test_demo_snapshot_end_to_end():
    from qscreen.demo import make_demo_data
    from qscreen.engine import run_snapshot

    data, _ = make_demo_data(seed=1, start="2016-01-01", end="2020-12-31")
    cfg = load_config()
    snap = run_snapshot(data, data.close.index[-1], cfg)
    assert len(snap.weights) == cfg["portfolio"]["top_n"]
    assert snap.weights.sum() == pytest.approx(1)
    assert snap.weights.max() <= cfg["portfolio"]["max_weight"] + 1e-9
    assert not snap.sector[snap.weights.index].isin(cfg["universe"]["exclude_sectors"]).any()


def test_edgar_payload_parsing():
    from qscreen.data.edgar import facts_to_long

    payload = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [
        {"end": "2024-03-31", "val": 100, "filed": "2024-05-01", "form": "10-Q"},
        {"end": "2024-03-31", "val": 100, "filed": "2024-05-02", "form": "8-K"},   # not a periodic report
    ]}}}}}
    df = facts_to_long(payload, "AAA")
    assert len(df) == 1 and df.iloc[0]["concept"] == "assets" and df.iloc[0]["kind"] == "stock"


def test_sector_aware_selection_stays_feasible():
    # The live failure: top-ranked names crowd into small-benchmark sectors (e.g. energy in 2020)
    from qscreen.engine import capacity, select_sector_aware
    from qscreen.sizing import project_constraints, cap_weights

    names = [f"E{i}" for i in range(25)] + [f"T{i}" for i in range(25)] + [f"H{i}" for i in range(25)]
    sector = pd.Series(["Energy"] * 25 + ["Tech"] * 25 + ["Health"] * 25, index=names)
    caps = {"Energy": 0.13, "Tech": 0.62, "Health": 0.25}  # benchmark + 10pt band
    chosen = select_sector_aware(names, sector, caps, 0.05, 30)  # ranking puts all energy first
    assert len(chosen) == 30
    first_pass = select_sector_aware(names, sector, caps, 0.05, 21)
    assert sum(t.startswith("E") for t in first_pass) == 3      # only what energy can absorb
    assert capacity(chosen, sector, caps, 0.05) >= 1
    w = project_constraints(cap_weights(pd.Series(1.0, index=chosen), 0.05), sector, 0.05, caps)
    assert w.sum() == pytest.approx(1, abs=1e-6)
    assert w[sector[chosen] == "Energy"].sum() <= 0.13 + 1e-6
