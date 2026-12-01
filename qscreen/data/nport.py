"""ETF holdings from SEC Form N-PORT.

Registered funds report full portfolio holdings to the SEC every month; the filing for the
last month of each fiscal quarter is public (form NPORT-P). Each filing has a filing date, so
holdings can be used point-in-time: a rebalance on date D only sees filings made before D.
Grantor trusts and unit investment trusts (SPY, GLD, commodity pools) don't file N-PORT.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import pandas as pd

# N-PORT asset categories for derivatives (equity, FX, interest rate, credit, commodity, other)
DERIVATIVE_CATS = {"DE", "DFE", "DIR", "DCR", "DCO", "DO"}

MF_TICKERS_URL = "https://www.sec.gov/files/company_tickers_mf.json"
BROWSE_URL = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={series}&type=NPORT-P"
              "&dateb=&owner=include&count=100&start={start}&output=atom")


def fund_ticker_map(client) -> pd.DataFrame:
    """Fund share-class tickers -> trust CIK, series ID, class ID (SEC's mutual fund/ETF list)."""
    data = client._get_json(MF_TICKERS_URL, "company_tickers_mf.json", max_age_days=7)
    df = pd.DataFrame(data["data"], columns=data["fields"])
    df = df.rename(columns={"symbol": "ticker"})
    df["ticker"] = df["ticker"].astype(str).str.upper()
    return df


def parse_filing_list(atom: str) -> pd.DataFrame:
    """EDGAR browse atom feed -> accession, filing_date, href."""
    rows = []
    for entry in re.findall(r"<entry>(.*?)</entry>", atom, flags=re.S):
        acc = re.search(r"<accession-number>([^<]+)</accession-number>", entry)
        date = re.search(r"<filing-date>([^<]+)</filing-date>", entry)
        href = re.search(r"<filing-href>([^<]+)</filing-href>", entry)
        form = re.search(r"<filing-type>([^<]+)</filing-type>", entry)
        if acc and date and href and (not form or form.group(1).startswith("NPORT-P")):
            rows.append((acc.group(1).strip(), pd.Timestamp(date.group(1).strip()), href.group(1).strip()))
    return pd.DataFrame(rows, columns=["accession", "filing_date", "href"])


def list_filings(client, series_id: str) -> pd.DataFrame:
    frames, start = [], 0
    while True:
        atom = client.get_text(BROWSE_URL.format(series=series_id, start=start), f"nport_list_{series_id}_{start}.atom", 7)
        df = parse_filing_list(atom)
        frames.append(df)
        if len(df) < 100:
            break
        start += 100
    out = pd.concat(frames, ignore_index=True).drop_duplicates("accession")
    return out.sort_values("filing_date").reset_index(drop=True)


def primary_doc_url(href: str, accession: str) -> str:
    m = re.search(r"/edgar/data/(\d+)/", href)
    cik = m.group(1) if m else ""
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/primary_doc.xml"


@dataclass
class Holdings:
    series_id: str
    report_date: pd.Timestamp
    net_assets: float
    positions: pd.DataFrame  # name, cusip, isin, ticker, pct, asset_cat, country, derivative
    series_name: str = ""


def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def parse_nport(xml_text: str) -> Holdings:
    root = _strip_ns(ET.fromstring(xml_text))
    t = lambda path: (root.findtext(path) or "").strip()  # noqa: E731
    series = t(".//genInfo/seriesId")
    rep = pd.to_datetime(t(".//genInfo/repPdDate") or t(".//genInfo/repPdEnd"), errors="coerce")
    net = pd.to_numeric(t(".//fundInfo/netAssets"), errors="coerce")
    rows = []
    for s in root.iter("invstOrSec"):
        ident = s.find("identifiers")
        isin = tick = None
        if ident is not None:
            e = ident.find("isin")
            isin = e.get("value") if e is not None else None
            e = ident.find("ticker")
            tick = e.get("value") if e is not None else None
        cat = (s.findtext("assetCat") or "").strip()
        rows.append({
            "derivative": s.find("derivativeInfo") is not None or cat in DERIVATIVE_CATS,
            "name": (s.findtext("name") or "").strip(),
            "cusip": (s.findtext("cusip") or "").strip(),
            "isin": isin,
            "ticker": (tick or "").upper().replace(".", "-") or None,
            "pct": pd.to_numeric(s.findtext("pctVal"), errors="coerce"),
            "asset_cat": cat,
            "country": (s.findtext("invCountry") or "").strip(),
        })
    return Holdings(series, rep, float(net) if pd.notna(net) else float("nan"), pd.DataFrame(rows), t(".//genInfo/seriesName"))


def fetch_holdings(client, href: str, accession: str) -> Holdings:
    xml = client.get_text(primary_doc_url(href, accession), f"nport_{accession}.xml", max_age_days=3650)
    return parse_nport(xml)
