# papertrade

A paper-trading platform you own: stocks, multi-leg options and futures with play money, plus
strategy backtesting. You use it from a web dashboard and, mainly, from Claude through its MCP
endpoint. Claude can look up quotes and option chains, place and manage orders, review accounts
and run backtests from any Claude app, without a browser session that expires.

No real money and no broker connection. Educational use only; nothing here is investment advice.

## What it does

- **Accounts:** any number per user, cash or margin, each with its own starting cash. Reset or
  archive at will.
- **Stocks and ETFs:** fractional shares; market, limit, stop and stop-limit orders; day or
  GTC. Market orders fill at the delayed last price ± 2 bps (Yahoo's stock bid/ask is shown
  but not used: see below). Market-on-open (`tif=opg`) and market-on-close
  (`tif=cls`) orders fill at the official open/close from the daily bar. Every fill records
  its `price_source`: `bid_ask`, `last`, `open` or `close`.
- **Options:** OCC symbols such as `AAPL261218C00150000`, up to four legs per order (verticals,
  straddles, iron condors, calendars). Net debit/credit limits. Expiry processing after the
  close: exercise and assignment for equity options, cash settlement for index options (SPX,
  NDX, RUT, XSP, VIX). Greeks and IV from Black-Scholes.
- **Futures:** 18 contracts (ES, MES, NQ, MNQ, YM, MYM, RTY, M2K, CL, MCL, NG, GC, MGC, SI, ZN,
  ZB, 6E, BTC). Symbols are `/ESH27` for a contract and `/ES` for the front month. Daily
  variation margin, initial and maintenance margins, and cash settlement at expiry.
- **Margin:** Reg T-style requirements: 50% initial and 25% maintenance for long stock (30% for
  short); recognised covered calls and same-expiry verticals; the standard naked-option formula;
  cash-secured puts in cash accounts. Orders that would exceed buying power are rejected with a
  reason. Margin calls are flagged.
- **Engine:** resting orders are checked every 20 s during the session. End-of-day jobs expire
  day orders, process option expiry, settle futures and snapshot equity.
- **Calendar:** NYSE holidays and early closes (13:00 ET: the day after Thanksgiving, July 3
  when July 4 falls on a Tuesday to Friday, December 24 when it is not the observed holiday).
  The `market_clock` tool says whether equities or futures are open and when they next open
  and close. Futures keep normal Globex hours on NYSE half days (CME's early halts are not
  modelled).
- **Backtests:** daily bars, with fills at the next open. Built-in strategies: buy-and-hold,
  SMA crossover, RSI mean reversion, momentum rotation, covered call, the wheel, futures
  trend and close-to-open (overnight holding: buy at the close, sell at the next open; with the
  intraday-only and buy-and-hold curves for comparison; stocks and ETFs only, since Yahoo's
  futures daily bars are Globex sessions). Parameter sweeps run up to 40 combinations. Metrics: CAGR, volatility, Sharpe,
  Sortino, max drawdown, Calmar, win rate, profit factor, and alpha/beta against a benchmark.

## Model assumptions (read these before trusting a number)

- **Market data** comes from Yahoo Finance (`yfinance`). Quotes are delayed about 15 minutes.
  Stock, ETF and futures quotes (bid, ask, sizes, last, quote time) come from Yahoo's batch
  quote endpoint (`/v7/finance/quote`, the one `Ticker.info` uses); option quotes come from
  the chain. Yahoo's stock/ETF/futures bid/ask is a single venue's, often much wider than the
  real market (seen: NVDA 130.00/132.67 with the last at 132.39) and sometimes stale (QQQ
  717.24/717.49 with the last at 645.33). So `get_quotes` shows it as `bid_ask: "indicative"`,
  and fills, `mid` and valuations use the last price. A bid/ask the last price is more than
  1% outside is dropped. `bid_ask: "unavailable"` (bid and ask null) means there is no usable
  two-sided quote right now: Yahoo sends none (often outside hours), it was dropped, or the
  quote endpoint failed and the app fell back to `fast_info` (last price only). It does not
  mean the market is closed: use `market_clock`. `ts` is Yahoo's quote time.
  Option bid/ask can be zero outside market hours; the last price is used then.
- **Opening/closing prices:** `tif=opg` fills at the session's official open from the daily
  bar; if there is still no bar at 09:31 ET, at the quote's last price (`price_source: last`).
  `tif=cls` fills at the official close from the daily bar 5 minutes after the close, or at the
  last quote 10 minutes after it. Market-on-close orders are refused in the last 10 minutes
  before the close; placed after the close they target the next session. Unfilled opg/cls
  orders expire with the day orders.
- **Futures** are priced from Yahoo's continuous front-month series (`ES=F`) for every listed
  month. Backtests on `/ES1` ignore roll costs.
- **Option backtests** do not use historical option quotes, which aren't freely available.
  Options are priced with Black-Scholes from the underlying's 30-day realized volatility (closes
  before the trade date only) × `iv_premium` (default 1.2), with a linear `skew` (default 0.8)
  in log-moneyness, minus a 3% half-spread. Selling premium therefore looks better or worse
  depending on these two knobs. Treat covered-call and wheel results as a model, not a record.
- **Commissions:** $0 for stock, $0.65 per option contract, $2.25 per futures contract.
  Backtests add 2 bps of slippage.

## Use it from Claude

Add a custom connector in Claude (Settings → Connectors) with the URL
`https://papertrade.app.ekkylab.uk/mcp`. For Claude Code:

```bash
claude mcp add --transport http papertrade https://papertrade.app.ekkylab.uk/mcp
```

Sign-in goes through the platform's Pocket ID with your passkey. Claude identifies itself with
its Client ID Metadata Document (no client registration). The server accepts only tokens whose
audience is its `/mcp` URL, from members of `platform-admins`.

## Run locally

```bash
mise install
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
DEV_USER=me MARKET_DATA=synthetic .venv/bin/papertrade      # http://localhost:8080
```

- `DEV_USER` turns sign-in off (only allowed on localhost). MCP then accepts `Bearer dev-<user>`.
- `MARKET_DATA=synthetic` uses deterministic generated prices (offline). `yahoo` is the default.
- SQLite by default. Set `DATABASE_URL` for Postgres and run `papertrade --migrate` first.
- Backtest from the terminal:
  `.venv/bin/papertrade backtest covered_call SPY --start 2018-01-02 --param otm_pct=0.05`
- Tests: `.venv/bin/pytest`. Set `PAPERTRADE_PG_OWNER_URL` and `PAPERTRADE_PG_RUNTIME_URL` to
  also run the Postgres role-split test.

## Configuration

| Variable | Meaning |
|----------|---------|
| `APP_URL` | Public URL (the MCP resource is `$APP_URL/mcp`) |
| `DATABASE_URL`, `DATABASE_RUNTIME_ROLE` | Postgres (runtime role gets DML grants on `--migrate`) |
| `OIDC_ISSUER`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET` | Pocket ID client for the dashboard |
| `SESSION_SECRET` | Cookie signing key |
| `ALLOWED_GROUPS` | Groups allowed in (default `platform-admins`) |
| `PLATFORM_CA_FILE` | Extra CA to trust (local cluster) |
| `MARKET_DATA` | `yahoo` or `synthetic` |
| `ENGINE`, `ENGINE_INTERVAL` | Order engine on/off and its interval in seconds |
| `MCP_EXTRA_AUDIENCES` | Additional token audiences to accept (fallback, normally empty) |

## Deployment

On [platform v2](https://github.com/eklavyamirani/app-platform) (`gitops/apps/papertrade`).
`platform-images.yml` builds and attests the image on every push to `main`. The platform pins
a release by digest with `scripts/promote`. The image runs as uid 10001 with a read-only root
filesystem; only `/tmp` is writable.

## Layout

| Module | |
|--------|--|
| `core.py` | The `Book` (positions, cash, margin, expiry, futures settlement) and fill rules, shared by the broker and the backtester |
| `broker.py` | Accounts and orders on the database |
| `backtest.py` | The backtest engine, strategies and metrics |
| `instruments.py`, `pricing.py`, `clock.py` | Symbols and contract specs, Black-Scholes/Black-76, the NYSE and Globex calendars |
| `marketdata.py` | Yahoo and synthetic providers |
| `mcp_tools.py` | The MCP server's tools |
| `web.py`, `auth.py` | Dashboard, sign-in and token verification |
