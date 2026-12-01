"""Map historical index symbols to SEC company IDs (CIKs) and to the ticker their prices trade under.

Three kinds of former member need different handling:

1. Still listed under the same ticker (e.g. demoted to the S&P 400): found in the SEC's
   current ticker list. Tickers get reused, so these are checked later against the company's
   filing history (`reject_reused`).
2. Renamed (FB -> META): data/ticker_aliases.csv maps the old symbol to the current one, so
   the company keeps one continuous identity and no spurious trade appears at the rename.
3. Acquired, merged or bankrupt: matched by company name (Wikipedia's index-change table)
   against every name the SEC has on file, current and former. These usually have SEC
   fundamentals but no free price history; the coverage report counts them.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CIK_LOOKUP_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

_SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LLC", "LP",
    "HOLDINGS", "HOLDING", "GROUP", "THE", "NV", "SA", "AG", "TRUST", "DE", "NEW", "CLASS", "A", "B",
}


def norm_name(name: str) -> str:
    s = re.sub(r"/[A-Z]{2,3}/?", " ", str(name).upper())          # SEC state tags like /NJ/ or /DE
    s = re.sub(r"[^A-Z0-9 ]", " ", s.replace("&", " AND "))
    words = [w for w in s.split() if w not in _SUFFIXES]
    return " ".join(words)


def sorted_key(name: str) -> str:
    """Word-order-free key: the SEC often files names inverted ('BARD C R INC' for C. R. Bard)."""
    return "~" + " ".join(sorted(norm_name(name).split()))


def parse_cik_lookup(text: str) -> dict[str, set[int]]:
    """SEC cik-lookup-data.txt ('NAME:CIK:' per line, every current and former name) -> name index.
    Each name is indexed both as written and word-order-free."""
    idx: dict[str, set[int]] = {}
    for line in text.splitlines():
        parts = line.rstrip().rsplit(":", 2)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            continue
        key = norm_name(parts[0])
        if key:
            cik = int(parts[1])
            idx.setdefault(key, set()).add(cik)
            idx.setdefault(sorted_key(parts[0]), set()).add(cik)
    return idx


def lookup_name(name: str, idx: dict[str, set[int]]) -> set[int]:
    return idx.get(norm_name(name)) or idx.get(sorted_key(name)) or set()


def load_names(path: str | Path) -> tuple[dict[str, str], dict[str, int]]:
    """Returns (symbol -> company name, symbol -> pinned CIK where the file gives one)."""
    p = Path(path)
    if not p.exists():
        return {}, {}
    df = pd.read_csv(p, comment="#", dtype=str)
    sym = df["symbol"].str.upper().str.replace(".", "-", regex=False)
    names = dict(zip(sym, df["name"]))
    pinned = {s: int(c) for s, c in zip(sym, df.get("cik", pd.Series(index=df.index, dtype=str))) if isinstance(c, str) and c.strip().isdigit()}
    return names, pinned


def load_aliases(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p, comment="#")
    return {str(o).upper().replace(".", "-"): str(n).upper().replace(".", "-") for o, n in zip(df["old"], df["new"])}


def resolve(
    symbols: list[str],
    current: set[str],
    sec_map: pd.DataFrame,
    aliases: dict[str, str],
    change_names: dict[str, str] | None = None,
    name_index: dict[str, set[int]] | None = None,
    choose=None,
    pinned: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Return one row per symbol: symbol, canonical, cik, name, method, check_reuse.

    canonical is the identifier used for prices and fundamentals; None means unresolved.
    choose(symbol, ciks) picks one CIK when several SEC registrants share a name (or returns None).
    """
    m = sec_map.set_index("ticker")
    change_names = change_names or {}
    name_index = name_index or {}
    pinned = pinned or {}
    rows = []
    for s in symbols:
        if s in pinned and s not in m.index:
            rows.append((s, s, int(pinned[s]), change_names.get(s), "name_match", False))
        elif s in aliases and aliases[s] in m.index:
            new = aliases[s]
            rows.append((s, new, int(m.at[new, "cik"]), m.at[new, "name"], "renamed", False))
        elif s in m.index:
            rows.append((s, s, int(m.at[s, "cik"]), m.at[s, "name"], "sec_ticker", s not in current))
        elif s in change_names and lookup_name(change_names[s], name_index):
            ciks = lookup_name(change_names[s], name_index)
            pick = next(iter(ciks)) if len(ciks) == 1 else (choose(s, sorted(ciks)) if choose else None)
            if pick is not None:
                rows.append((s, s, int(pick), change_names[s], "name_match", False))
            else:
                rows.append((s, None, None, change_names[s], "unresolved", False))
        else:
            rows.append((s, None, None, change_names.get(s), "unresolved", False))
    df = pd.DataFrame(rows, columns=["symbol", "canonical", "cik", "name", "method", "check_reuse"])
    # Two symbols resolving to the same company (e.g. an alias plus a stray current-list hit):
    # keep one canonical per CIK so the company isn't counted twice.
    first = df.dropna(subset=["cik"]).groupby("cik")["canonical"].first()
    df.loc[df["cik"].notna(), "canonical"] = df.loc[df["cik"].notna(), "cik"].map(first)
    return df


def first_member_dates(membership, symbols) -> dict[str, pd.Timestamp]:
    out: dict[str, pd.Timestamp] = {}
    if not membership.snapshots:
        return out
    for d, snap in membership.snapshots:
        for s in snap:
            out.setdefault(s, d)
    return out


def reject_reused(res: pd.DataFrame, facts: pd.DataFrame, first_dates: dict, backtest_start) -> pd.DataFrame:
    """Drop current-ticker matches for former members when the company behind today's ticker
    wasn't filing with the SEC while the symbol was in the index (the ticker was reused)."""
    if facts.empty:
        return res
    earliest = facts.groupby("ticker")["end"].min()
    res = res.copy()
    for i, r in res[res["check_reuse"]].iterrows():
        need = max(pd.Timestamp(first_dates.get(r["symbol"], backtest_start)), pd.Timestamp(backtest_start))
        e = earliest.get(r["canonical"])
        if e is None or e > need + pd.Timedelta(days=400):
            res.at[i, "canonical"] = None
            res.at[i, "method"] = "rejected_reused_ticker"
    return res


# --- sectors for former members (today's GICS labels only cover current members) ---------

def sic_to_sector(sic) -> str:
    """Approximate GICS sector from an SEC SIC code."""
    try:
        c = int(sic)
    except (TypeError, ValueError):
        return "Unknown"
    rules = [
        (100, 999, "Consumer Staples"), (1000, 1099, "Materials"), (1200, 1399, "Energy"), (1400, 1499, "Materials"),
        (1500, 1799, "Industrials"), (2000, 2199, "Consumer Staples"), (2200, 2399, "Consumer Discretionary"),
        (2400, 2499, "Materials"), (2500, 2599, "Consumer Discretionary"), (2600, 2699, "Materials"),
        (2700, 2799, "Communication Services"), (2830, 2836, "Health Care"), (2840, 2844, "Consumer Staples"),
        (2800, 2899, "Materials"), (2900, 2999, "Energy"), (3020, 3021, "Consumer Discretionary"), (3000, 3099, "Materials"),
        (3100, 3199, "Consumer Discretionary"), (3200, 3399, "Materials"), (3400, 3499, "Industrials"),
        (3570, 3579, "Information Technology"), (3532, 3533, "Energy"), (3500, 3599, "Industrials"), (3630, 3639, "Consumer Discretionary"),
        (3650, 3699, "Information Technology"), (3600, 3649, "Industrials"), (3710, 3716, "Consumer Discretionary"),
        (3750, 3751, "Consumer Discretionary"), (3700, 3799, "Industrials"), (3840, 3851, "Health Care"),
        (3800, 3899, "Information Technology"), (3900, 3999, "Consumer Discretionary"),
        (4950, 4959, "Industrials"), (4610, 4619, "Energy"), (4000, 4799, "Industrials"), (4800, 4899, "Communication Services"),
        (4920, 4923, "Energy"), (4900, 4999, "Utilities"), (5122, 5122, "Health Care"), (5140, 5149, "Consumer Staples"),
        (5000, 5199, "Industrials"), (5400, 5499, "Consumer Staples"), (5912, 5912, "Consumer Staples"),
        (5200, 5999, "Consumer Discretionary"), (6500, 6553, "Real Estate"), (6798, 6798, "Real Estate"),
        (6000, 6799, "Financials"), (7000, 7299, "Consumer Discretionary"), (7310, 7319, "Communication Services"),
        (7370, 7379, "Information Technology"), (7300, 7399, "Industrials"), (7900, 7999, "Consumer Discretionary"),
        (7800, 7899, "Communication Services"), (8000, 8099, "Health Care"), (8731, 8731, "Health Care"),
        (8100, 8999, "Industrials"),
    ]
    for lo, hi, sector in rules:
        if lo <= c <= hi:
            return sector
    return "Unknown"


def make_chooser(client, first_dates: dict, start):
    """When several SEC registrants share a company name (holding companies, old shells),
    pick the one that was actually filing financial statements while the symbol was in the index."""
    def choose(symbol, ciks):
        when = max(pd.Timestamp(first_dates.get(symbol, start)), pd.Timestamp(start))
        best, best_n = None, 0
        for cik in ciks[:6]:
            try:
                facts = client.company_facts(int(cik))
            except Exception:
                continue
            gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
            n = 0
            for node in gaap.values():
                for f in node.get("units", {}).get("USD", []):
                    if f.get("form", "").startswith("10-") and abs((pd.Timestamp(f.get("end")) - when).days) < 730:
                        n += 1
            if n > best_n:
                best, best_n = cik, n
        return best
    return choose
