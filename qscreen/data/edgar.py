"""SEC EDGAR XBRL "companyfacts" -> long table of reported facts with filing dates.

Every XBRL fact carries the date it was *filed*, which is what makes point-in-time
backtests possible with free data: at any historical date we only use facts whose
filing date is on or before that date, and we keep the FIRST reported value for each
period (later restatements would be look-ahead).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

# Concept name -> ordered list of XBRL tags to try. The first tag that reports a given
# period wins; companies switch tags over time (e.g. ASC 606 revenue tags in 2018).
FLOW_TAGS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "ebit": ["OperatingIncomeLoss"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "da": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
}

STOCK_TAGS: dict[str, list[str]] = {
    "assets": ["Assets"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "debt_lt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "debt_st": ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    # Dual-class companies (e.g. Nike) report shares per class, which the SEC's summary data omits;
    # the diluted weighted-average share count is the fallback.
    "shares": ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"],
}

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


class EdgarClient:
    """Polite, cached EDGAR client (SEC asks for <=10 requests/second and a real User-Agent)."""

    def __init__(self, user_agent: str, cache_dir: str | Path = ".cache", min_interval: float = 0.12):
        if not user_agent or "example.com" in user_agent:
            raise ValueError(
                "Set data.sec_user_agent in config.toml (or SEC_USER_AGENT env var) to 'Your Name you@domain.com'."
            )
        import requests  # local import so the demo path has no network dependency

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.cache = Path(cache_dir) / "edgar"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last = 0.0
        import threading

        self._lock = threading.Lock()  # shared rate limit when downloading in parallel

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _get_json(self, url: str, cache_name: str | None, max_age_days: float = 7.0) -> dict | None:
        """cache_name=None fetches without writing to disk (for bulk downloads)."""
        path = self.cache / cache_name if cache_name else None
        if path is not None and path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
            return json.loads(path.read_text())
        self._throttle()
        resp = self.session.get(url, timeout=60)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        if path is not None:
            path.write_text(resp.text)
        return resp.json()

    def get_text(self, url: str, cache_name: str, max_age_days: float = 30.0) -> str:
        path = self.cache / cache_name
        if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
            return path.read_text(encoding="latin-1")
        self._throttle()
        resp = self.session.get(url, timeout=120)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return resp.content.decode("latin-1")

    def submissions(self, cik: int) -> dict | None:
        return self._get_json(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", f"sub_CIK{int(cik):010d}.json", 30)

    def ticker_map(self) -> pd.DataFrame:
        data = self._get_json(SEC_TICKERS_URL, "company_tickers.json", max_age_days=1)
        df = pd.DataFrame.from_dict(data, orient="index")
        df = df.rename(columns={"cik_str": "cik", "title": "name"})
        df["ticker"] = df["ticker"].str.upper().str.replace(".", "-", regex=False)
        return df[["ticker", "cik", "name"]].drop_duplicates("ticker")

    def company_facts(self, cik: int, cache: bool = True) -> dict | None:
        return self._get_json(COMPANYFACTS_URL.format(cik=int(cik)), f"CIK{int(cik):010d}.json" if cache else None)


def facts_to_long(facts: dict, ticker: str) -> pd.DataFrame:
    """Flatten a companyfacts payload into rows for the concepts we use.

    Output columns: ticker, concept, tag_rank, kind (flow|stock), start, end, value, filed, form
    """
    rows: list[dict] = []
    taxonomies = facts.get("facts", {}) if facts else {}
    for kind, table in (("flow", FLOW_TAGS), ("stock", STOCK_TAGS)):
        for concept, tags in table.items():
            for rank, tag in enumerate(tags):
                node = None
                for tax in ("us-gaap", "dei"):
                    node = taxonomies.get(tax, {}).get(tag)
                    if node:
                        break
                if not node:
                    continue
                units = node.get("units", {})
                series = units.get("USD") or units.get("shares") or []
                for f in series:
                    form = f.get("form", "")
                    if not form.startswith(("10-K", "10-Q", "20-F", "40-F")):
                        continue
                    rows.append(
                        {
                            "ticker": ticker,
                            "concept": concept,
                            "tag_rank": rank,
                            "kind": kind,
                            "start": f.get("start"),
                            "end": f.get("end"),
                            "value": f.get("val"),
                            "filed": f.get("filed"),
                            "form": form,
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["end", "filed", "value"])


def download_facts_by_cik(client: EdgarClient, ids: dict[str, int], progress: bool = True) -> pd.DataFrame:
    """ids: data identifier -> CIK. Facts are labelled with the identifier."""
    frames = []
    for i, (t, cik) in enumerate(ids.items()):
        payload = client.company_facts(int(cik))
        if payload:
            frames.append(facts_to_long(payload, t))
        if progress and (i + 1) % 100 == 0:
            print(f"  EDGAR: {i + 1}/{len(ids)} companies")
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_facts(client: EdgarClient, tickers: list[str], progress: bool = True) -> pd.DataFrame:
    tmap = client.ticker_map().set_index("ticker")
    frames = []
    missing = []
    for i, t in enumerate(tickers):
        if t not in tmap.index:
            missing.append(t)
            continue
        payload = client.company_facts(int(tmap.loc[t, "cik"]))
        if payload:
            frames.append(facts_to_long(payload, t))
        if progress and (i + 1) % 50 == 0:
            print(f"  EDGAR: {i + 1}/{len(tickers)} companies")
    if missing:
        print(f"  EDGAR: no CIK for {len(missing)} tickers (often delisted/renamed): {missing[:10]}...")
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
