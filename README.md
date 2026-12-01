# Quantamental Screener

A two-stage equity research pipeline: a **quantitative screen** with point-in-time data, sector-neutral scoring and risk-aware sizing, then a **fundamental gatekeeper** whose discretionary calls are logged and measured. It ships with an interactive web front end.

The design question behind it is the one a PM interviewer asks: *does this add anything beyond buying a quality or value ETF, and how would you know?* So the project does more than rank stocks. It backtests honestly, decomposes returns into factor exposure and residual alpha, and measures whether the judgment layer helps.

## What's in it

| Stage | What it does | Why it matters |
|---|---|---|
| Point-in-time data | SEC EDGAR XBRL facts keyed by **filing date**; first-reported values only; Q2–Q4 derived from year-to-date and annual filings; trailing-twelve-month flows | No look-ahead or restatement leakage, from free data |
| Universe | S&P 500, market-cap and dollar-volume floors, financials and REITs excluded | ROIC, FCF and leverage don't describe banks or REITs |
| Factors | **Quality**: ROIC, accruals, net debt/EBITDA. **Value**: FCF yield, EBIT/EV. **Momentum**: 12-1 price momentum, YoY operating-margin change | Momentum is the standard value-trap guard |
| Scoring | Universe-level winsorizing; sector-neutral z-scores **shrunk toward the universe** for small sectors; missing data never treated as average | Stable scores in 15-name sectors; no silent bias |
| Gatekeeper | Red flags (receivables vs revenue, dilution, accruals, cash gap, negative EBITDA) plus dated manual overrides in `overrides.csv` | Judgment becomes measurable: the backtest runs gated and ungated books side by side |
| Sizing | Score-tilted inverse volatility with exact cap water-filling and sector caps (benchmark + band); optional mean-variance with Ledoit-Wolf covariance, Grinold alphas and a turnover cap | Constraints are enforced and checked for feasibility |
| Backtest | Monthly walk-forward rebalancing, drifted weights, turnover costs, ICs, quintile spreads, cap- and equal-weighted benchmarks | Evidence, not anecdotes |
| Attribution | Regression on Fama-French 5 + momentum with Newey-West t-stats | Separates alpha from factor beta |

## Rate a portfolio

The site's **Rate a portfolio** tab scores an uploaded portfolio on this methodology. Upload a CSV or Excel export from a broker (including the HTML-table ".xls" files some platforms produce), or paste tickers with values or weights. Everything runs in the browser, and holdings are never uploaded.

* **True exposure:** each recognised US stock ETF (about 140, listed in `data/rating_etfs.csv`) is broken into its latest SEC N-PORT holdings. A stock held directly and the same stock inside funds count as one exposure.
* **Broader coverage:** besides the S&P 500, about 650 more US-listed companies above $1B market cap are scored against the S&P 500's sector distributions, so all scores share one scale.
* **Output:** a grade versus the cap-weighted S&P 500 (excluding financials and real estate), pillar scores, sector mix, estimated volatility, concentration, fund overlap, red flags, the biggest drags and lifts, and every unrated position with the reason (bonds, commodities, crypto, international, leveraged/derivative funds, financials, foreign filers, small caps).
* **Caveat:** a grade describes how this methodology sees the holdings. The methodology's own backtest evidence is weak, so it isn't a forecast or advice.

## Quick start

```bash
pip install -e ".[live,dev]"
pytest                                   # 18 tests: point-in-time data and membership, constraints, ticker resolution
qscreen demo                             # synthetic market, no network: writes web/data/screener_output.json
python -m http.server -d web 8000        # open http://localhost:8000
```

Live run (S&P 500, SEC EDGAR, yfinance, Ken French factors):

```bash
export SEC_USER_AGENT="Your Name you@example.com"   # SEC requires a real contact
qscreen run --config config.toml
```

The first run downloads about 500 companyfacts files (cached in `.cache/`) and a decade of prices. Expect 10–20 minutes, mostly backtest compute.

## Deploying the site

`web/` is a static site: `index.html` reads `data/screener_output.json`.

* **Netlify**: connect this repo. `netlify.toml` publishes `web/` with no build step.
* **Monthly refresh**: `.github/workflows/refresh.yml` runs the live pipeline on the 2nd of each month and commits fresh output, and Netlify redeploys. Add a repo secret `SEC_USER_AGENT` (Settings → Secrets and variables → Actions). Run it any time from the Actions tab.

## Known limitations, stated plainly

* **Survivorship bias, mostly fixed.** Each month's universe is the actual S&P 500 membership on that date (`data/sp500_membership.csv`, built from the MIT-licensed [fja05680/sp500](https://github.com/fja05680/sp500) dataset and refreshed by the workflow). Former members are resolved to SEC records three ways: still-listed tickers (checked for ticker reuse), renames via `data/ticker_aliases.csv` (FB → META), and acquired or delisted companies by company name. What remains: free yfinance prices mostly lack acquired and bankrupt companies, so those can't be traded in the backtest. The site reports coverage by month and lists every former member. Closing the gap fully needs paid data that includes delisted names (Norgate, Sharadar, CRSP).
* **Membership after the dataset's last update** uses today's Wikipedia list, so changes in the last few months may be approximate.
* **Sector labels** come from today's GICS classification on Wikipedia; former members get an approximate sector from their SEC industry (SIC) code.
* **XBRL tags vary** across companies and years. The tag fallbacks in `qscreen/data/edgar.py` cover most large caps, but expect a few percent missing coverage for some metrics.
* **No analyst-estimate data** (revisions, SUE): those require paid feeds. Margin-change momentum is the free proxy.
* **The demo data is synthetic.** Its small built-in premia exist to exercise the tooling and say nothing about real markets.

## Layout

```
qscreen/
  data/edgar.py        SEC companyfacts client and parser
  data/prices.py       yfinance / CSV price loaders
  data/universe.py     S&P 500 membership, point-in-time when a history file is given
  data/famafrench.py   Ken French factor library
  fundamentals.py      PIT table, TTM derivation, as-of snapshots
  factors.py           metric definitions
  scoring.py           winsorize, shrunk sector z-scores, pillars, composite
  gatekeeper.py        red flags, override log
  risk.py              Ledoit-Wolf covariance, statistical factor model, risk contributions
  sizing.py            water-filling caps, sector projection, mean-variance optimizer
  engine.py            one point-in-time pass
  backtest.py          walk-forward backtest
  attribution.py       Newey-West factor regression
  export.py            JSON for the front end
  demo.py              synthetic market (fictional companies)
web/index.html         the front end (no build step)
config.toml            every research choice in one place
overrides.csv          your dated discretionary calls
```
