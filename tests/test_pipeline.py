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


# ---------- point-in-time universe ----------

def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_membership_change_log_and_canonical(tmp_path):
    from qscreen.data.universe import Membership

    log = _write(tmp_path, "m.csv", 'date,added,removed\n2018-01-01,"AAA,BBB,FB,GOOG,GOOGL",\n2020-06-01,CCC,BBB\n2022-06-09,META,FB\n')
    m = Membership(["AAA", "CCC", "META", "GOOG", "GOOGL", "NEW"], log)
    assert m.symbols("2019-01-01") == ["AAA", "BBB", "FB", "GOOG", "GOOGL"]
    assert m.symbols("2021-01-01") == ["AAA", "CCC", "FB", "GOOG", "GOOGL"]
    assert "NEW" in m.symbols("2023-01-01")          # after the log ends, today's list applies
    m.canonical = {"FB": "META", "GOOGL": "GOOG", "BBB": None}
    assert m.members("2019-01-01") == ["AAA", "GOOG", "META"]
    assert "BBB" not in m.members("2019-01-01")       # unresolved symbol dropped
    assert set(m.symbols_between("2019-01-01")) >= {"BBB", "FB", "META", "CCC", "NEW"}


def test_sync_change_log_roundtrip():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("sync", pathlib.Path(__file__).parents[1] / "scripts" / "sync_membership.py")
    sync = importlib.util.module_from_spec(spec); spec.loader.exec_module(sync)
    full = pd.DataFrame({"date": pd.to_datetime(["2009-06-01", "2015-01-02", "2016-03-01"]),
                         "tickers": ["A,B,BRK.B", "A,B,BRK.B,C", "A,BRK.B,C,D"]})
    log = sync.to_change_log(full, "2010-01-01")
    assert log.iloc[0]["added"] == "A,B,BRK-B" and log.iloc[1]["added"] == "C" and log.iloc[2]["removed"] == "B"


def test_resolve_paths():
    from qscreen.data.tickers import resolve, norm_name, parse_cik_lookup

    sec = pd.DataFrame({"ticker": ["AAA", "META", "GOOG", "GOOGL", "OLD"], "cik": [1, 2, 3, 3, 9],
                        "name": ["Aaa Inc", "Meta Platforms", "Alphabet", "Alphabet", "Someone New Corp"]})
    idx = parse_cik_lookup("XILINX INC:743988:\nXILINX, INC.:743988:\nAMBIG CO:5:\nAMBIG CORP:6:\n")
    assert norm_name("Xilinx, Inc.") == "XILINX" and idx["XILINX"] == {743988}
    r = resolve(["AAA", "FB", "GOOG", "GOOGL", "XLNX", "AMB", "ZZZ", "OLD"], {"AAA", "META", "GOOG", "GOOGL"}, sec,
                {"FB": "META"}, {"XLNX": "Xilinx", "AMB": "Ambig"}, idx).set_index("symbol")
    assert r.at["FB", "canonical"] == "META" and r.at["FB", "method"] == "renamed"
    assert r.at["GOOGL", "canonical"] == r.at["GOOG", "canonical"]          # share classes collapse to one company
    assert r.at["XLNX", "cik"] == 743988 and r.at["XLNX", "method"] == "name_match"
    assert r.at["AMB", "method"] == "unresolved"                            # ambiguous name -> not guessed
    assert pd.isna(r.at["ZZZ", "canonical"])
    assert bool(r.at["OLD", "check_reuse"])                                 # former member on a live ticker


def test_reject_reused_ticker():
    from qscreen.data.tickers import reject_reused

    res = pd.DataFrame({"symbol": ["DNB", "KEEP"], "canonical": ["DNB", "KEEP"], "cik": [1, 2],
                        "name": ["x", "y"], "method": ["sec_ticker"] * 2, "check_reuse": [True, True]})
    facts = pd.DataFrame({"ticker": ["DNB", "KEEP"], "end": pd.to_datetime(["2020-09-30", "2012-12-31"])})
    out = reject_reused(res, facts, {"DNB": T("2010-01-01"), "KEEP": T("2010-01-01")}, "2017-01-31").set_index("symbol")
    assert pd.isna(out.at["DNB", "canonical"]) and out.at["DNB", "method"] == "rejected_reused_ticker"
    assert out.at["KEEP", "canonical"] == "KEEP"


def test_sic_sectors():
    from qscreen.data.tickers import sic_to_sector

    assert sic_to_sector(3674) == "Information Technology"
    assert sic_to_sector(2834) == "Health Care"
    assert sic_to_sector(6798) == "Real Estate" and sic_to_sector(6021) == "Financials"
    assert sic_to_sector(1311) == "Energy" and sic_to_sector(7372) == "Information Technology"
    assert sic_to_sector(None) == "Unknown"
    assert sic_to_sector(7948) == "Consumer Discretionary"     # racetracks, not media
    assert sic_to_sector(4922) == "Energy" and sic_to_sector(3533) == "Energy" and sic_to_sector(3021) == "Consumer Discretionary"


def test_build_universe_offline(monkeypatch, tmp_path):
    """The live universe step, with network calls replaced by fakes."""
    import qscreen.data.universe as U
    from qscreen.cli import build_universe
    from qscreen.config import load_config

    log = _write(tmp_path, "m.csv", 'date,added,removed\n2016-01-01,"AAA,FB,XLNX,GONE",\n2022-02-14,BBB,XLNX\n2022-06-09,META,FB\n')
    aliases = _write(tmp_path, "a.csv", "old,new\nFB,META\n")
    monkeypatch.setattr(U, "fetch_sp500_current", lambda ua: pd.DataFrame(
        {"ticker": ["AAA", "BBB", "META"], "name": ["Aaa", "Bbb", "Meta"], "sector": ["Industrials", "Energy", "Communication Services"]}))
    monkeypatch.setattr(U, "fetch_sp500_change_names", lambda ua: {"XLNX": "Xilinx"})

    class FakeClient:
        def ticker_map(self):
            return pd.DataFrame({"ticker": ["AAA", "BBB", "META"], "cik": [1, 2, 3], "name": ["Aaa", "Bbb", "Meta"]})
        def get_text(self, url, name):
            return "XILINX INC:743988:\n"
        def submissions(self, cik):
            return {"name": "XILINX INC", "sic": "3674"}

    cfg = load_config()
    cfg["universe"]["constituents_history_csv"] = log
    cfg["universe"]["ticker_aliases_csv"] = aliases
    m, res, meta = build_universe(FakeClient(), cfg, "ua")
    r = res.set_index("symbol")
    assert r.at["FB", "canonical"] == "META" and r.at["XLNX", "canonical"] == "XLNX" and pd.isna(r.at["GONE", "canonical"])
    assert meta.loc["XLNX", "sector"] == "Information Technology" and meta.loc["META", "sector"] == "Communication Services"


def test_wikipedia_change_table_both_layouts():
    from qscreen.data.universe import parse_change_table

    multi = pd.DataFrame([["2022-02-14", "BBB", "Bbb Corp", "XLNX", "Xilinx", "Acquired"]],
                         columns=pd.MultiIndex.from_tuples([("Effective Date", "Effective Date"), ("Added", "Ticker"), ("Added", "Security"),
                                                            ("Removed", "Ticker"), ("Removed", "Security"), ("Reason", "Reason")]))
    flat = pd.DataFrame([["Effective Date", "Added", "Added", "Removed", "Removed", "Reason"],
                         ["Effective Date", "Ticker", "Security", "Ticker", "Security", "Reason"],
                         ["2019-11-21", "NOW", "ServiceNow", "CELG", "Celgene", "Acquired"]])
    current = pd.DataFrame({"Symbol": ["AAA"], "Security": ["Aaa"]})
    assert parse_change_table([current, multi]) == {"BBB": "Bbb Corp", "XLNX": "Xilinx"}
    assert parse_change_table([current, flat]) == {"NOW": "ServiceNow", "CELG": "Celgene"}


def test_pinned_cik_beats_shared_name(tmp_path):
    from qscreen.data.tickers import load_names, parse_cik_lookup, resolve

    names, pinned = load_names(_write(tmp_path, "n.csv", "symbol,name,cik\nVIAB,Viacom Inc,1339947\nCBS,CBS Corp,\n"))
    idx = parse_cik_lookup("VIACOM INC:813828:\nVIACOM INC:1339947:\nCBS CORP:813828:\n")
    r = resolve(["VIAB", "CBS"], set(), pd.DataFrame(columns=["ticker", "cik", "name"]), {}, names, idx,
                choose=lambda s, c: 813828, pinned=pinned).set_index("symbol")
    assert r.at["VIAB", "cik"] == 1339947 and r.at["CBS", "cik"] == 813828
    assert r.at["VIAB", "canonical"] != r.at["CBS", "canonical"]          # two companies stay two companies


def test_score_against_reference_matches_self_scoring():
    """Scoring a reference member against the reference gives its own score; outsiders share the scale."""
    cfg = load_config()
    rng = np.random.default_rng(5)
    cols = ["roic", "accruals", "net_debt_ebitda", "fcf_yield", "ebit_yield", "mom_12_1", "margin_chg"]
    ref = pd.DataFrame(rng.normal(size=(120, 7)), columns=cols, index=[f"R{i}" for i in range(120)])
    sec = pd.Series(np.where(np.arange(120) % 2, "A", "B"), index=ref.index)
    own = score(ref, sec, cfg)
    again = score(ref.iloc[:5], sec.iloc[:5], cfg, reference=(ref, sec))
    assert np.allclose(again["composite"], own["composite"].iloc[:5], atol=1e-9)
    better = ref.iloc[[0]].copy() + 1.0                        # an outsider better on every metric's raw value
    better.index = ["X"]
    better[["accruals", "net_debt_ebitda"]] -= 2.0             # those are lower-is-better
    x = score(better, pd.Series(["A"], index=["X"]), cfg, reference=(ref, sec))
    assert x.at["X", "composite"] > own.at["R0", "composite"]


def test_rating_matcher_and_loadings():
    from qscreen.rating import Matcher, project_loadings

    m = Matcher([{"t": "AAPL", "n": "Apple Inc.", "cik": 320193}, {"t": "RKLB", "n": "Rocket Lab Corp", "cik": 1819994}],
                {"JPM": {"n": "JPMorgan Chase & Co.", "why": "Financials: outside the methodology"}},
                {"APPLE": {320193}, "~APPLE": {320193}}, set())
    assert m.match("APPLE INC", None) == ("rated", "AAPL")
    assert m.match("Rocket Lab Corporation", None) == ("rated", "RKLB")
    assert m.match("JPMorgan Chase & Co", None)[0] == "unrated"
    assert m.match("Some Private Co", None) is None

    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=300)
    f = rng.normal(0, 0.01, 300)
    core = pd.DataFrame({f"C{i}": 100 * np.cumprod(1 + f * (0.5 + i / 20) + rng.normal(0, 0.005, 300)) for i in range(20)}, index=idx)
    ext = pd.DataFrame({"X": 100 * np.cumprod(1 + f + rng.normal(0, 0.005, 300))}, index=idx)
    B, D = project_loadings(core, ext, idx[-1], list(core.columns), lookback=250, k=3)
    vol_model = np.sqrt((B.loc["X"] ** 2).sum() + D["X"])
    vol_real = ext["X"].pct_change().tail(250).std() * np.sqrt(252)
    assert abs(vol_model - vol_real) / vol_real < 0.1        # the factor model reproduces its volatility
