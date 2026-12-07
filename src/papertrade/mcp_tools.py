"""The MCP server Claude connects to (``/mcp``): market data, paper trading and
backtesting tools, scoped to the signed-in user's accounts."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from typing import Annotated, Any, Literal

import anyio
import pandas as pd
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from . import backtest as bt
from . import clock
from . import instruments as ins
from .broker import Broker, BrokerError
from .core import Leg, OrderSpec, OrderType, Side
from .instruments import SymbolError
from .marketdata import MarketDataError, Provider
from .pricing import black76_price, bs_greeks, year_fraction
from .store import BacktestStore

INSTRUCTIONS = """\
papertrade is a paper-trading simulator (no real money) for US stocks/ETFs, equity and index
options, and futures, plus a daily backtester. Quotes are delayed ~15 minutes (Yahoo).

Symbols: stocks AAPL; options in OCC form AAPL260116C00150000 (get them from get_option_chain);
futures /ESH27 (root + month code + yy) or /ES for the front month; backtests use continuous
futures like /ES1.

Typical flow: list_accounts (create_account if none) -> market_clock -> get_quotes /
get_option_chain -> preview_order -> place_order -> get_account. Orders fill against live quotes
while the market is open (stocks/options 9:30-16:00 ET, 13:00 on NYSE early-close days; futures
Globex hours) and rest otherwise. tif=opg / tif=cls fill stocks at the official open / close.
Use market_clock (not missing bid/ask) to tell whether a market is open. For research,
list_strategies -> run_backtest (and sweep_backtest, mindful of overfitting).

This is an educational tool. Do not present results as financial advice.
"""


class LegIn(BaseModel):
    symbol: str = Field(description="AAPL, AAPL260116C00150000 or /ESH27")
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0, description="shares, or contracts for options/futures")


def _user() -> str:
    tok = get_access_token()
    if tok is None or not tok.subject:
        raise ToolError("not signed in")
    return tok.subject


def _tool_errors(fn: Callable) -> Callable:
    @wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except (BrokerError, SymbolError, MarketDataError, ValueError, KeyError) as e:
            raise ToolError(str(e) or e.__class__.__name__) from e
    return wrapper


def _date(s: str | None, default: date | None = None) -> date:
    if not s:
        if default is None:
            raise ValueError("date required (YYYY-MM-DD)")
        return default
    return date.fromisoformat(s)


def build_mcp(broker: Broker, provider: Provider, store: BacktestStore, *, app_url: str,
              issuer: str | None, token_verifier: Any) -> MCPServer:
    auth = AuthSettings(issuer_url=issuer or app_url, resource_server_url=app_url + "/mcp",
                        required_scopes=["openid", "groups"], validate_token_resource=False)
    mcp = MCPServer(name="papertrade", title="Paper trading", instructions=INSTRUCTIONS, website_url=app_url,
                    token_verifier=token_verifier, auth=auth)
    RO = ToolAnnotations(read_only_hint=True, open_world_hint=True)
    WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)

    def run(fn, *a, **kw):
        return anyio.to_thread.run_sync(lambda: fn(*a, **kw))

    # --------------------------------------------------------------- market
    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_quotes(symbols: Annotated[list[str], Field(max_length=25)]) -> dict:
        """Latest quotes (delayed) for stocks, options (OCC) or futures. `ts` is the quote
        time (ISO, UTC). `bid_ask`: "available" (options: fills use it), "indicative" (stocks,
        ETFs, futures: Yahoo's single-venue bid/ask, often wider than the real market; shown
        only, fills and `mid` use the last price) or "unavailable" (no two-sided quote right
        now, or one inconsistent with the last trade). Unavailable does not mean the market is
        closed; use market_clock for that."""
        parsed = [ins.parse(s).symbol for s in symbols]
        qs = await run(provider.quotes, parsed)
        return {"quotes": [{"symbol": s, "bid": q.bid, "ask": q.ask, "bid_size": q.bid_size, "ask_size": q.ask_size,
                            "last": q.last, "mid": q.mid,
                            "bid_ask": ("unavailable" if not q.has_bid_ask else
                                        "indicative" if q.indicative else "available"),
                            "ts": datetime.fromtimestamp(q.ts, UTC).isoformat(timespec="seconds") if q.ts else None,
                            "source": q.source}
                           for s, q in qs.items()],
                "missing": [s for s in parsed if s not in qs]}

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    @_tool_errors
    async def market_clock(symbol: str | None = None) -> dict:
        """Is the market open now, and when does it next open and close (ET)? For a stock,
        ETF or option: the NYSE session, with `early_close` true on 13:00 ET half days. For a
        future (/ES, /CLF27): the CME Globex session. Returns now_et, is_open, session_date
        (the session an order placed now belongs to), next_open and next_close; both markets
        when no symbol is given."""
        if symbol:
            return clock.market_clock(futures=ins.parse(symbol).is_future)
        return {"equities": clock.market_clock(False), "futures": clock.market_clock(True)}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_price_history(symbol: str, start: str | None = None, end: str | None = None,
                                max_rows: Annotated[int, Field(ge=10, le=1000)] = 260) -> dict:
        """Daily OHLCV (split/dividend adjusted) for a stock, ETF or future root (/ES1).
        Dates YYYY-MM-DD; default the last year. Rows are evenly thinned to max_rows."""
        e = _date(end, date.today())
        s = _date(start, e - timedelta(days=365))
        df = await run(provider.bars, symbol, s, e)
        step = max(1, len(df) // max_rows)
        thin = df.iloc[::step]
        if thin.index[-1] != df.index[-1]:
            thin = pd.concat([thin, df.iloc[[-1]]])
        return {"symbol": symbol, "rows": len(df), "step": step,
                "bars": [{"day": i.date().isoformat(), "open": round(r.open, 4), "high": round(r.high, 4),
                          "low": round(r.low, 4), "close": round(r.close, 4), "volume": int(r.volume)}
                         for i, r in thin.iterrows()]}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_option_expirations(underlying: str) -> dict:
        """Listed option expiration dates for an underlying (e.g. SPY, AAPL, SPX)."""
        exps = await run(provider.expirations, underlying.upper())
        return {"underlying": underlying.upper(), "expirations": [d.isoformat() for d in exps]}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_option_chain(underlying: str, expiration: str, strikes_around: Annotated[int, Field(ge=1, le=50)] = 8,
                               right: Literal["both", "call", "put"] = "both") -> dict:
        """Option chain for one expiration with bid/ask/last, volume, open interest, implied
        volatility and greeks (delta, gamma, theta/day, vega/vol point). Returns the
        `strikes_around` strikes nearest the underlying price."""
        und_px, rows = await run(provider.chain, underlying.upper(), date.fromisoformat(expiration))
        if right != "both":
            rows = [r for r in rows if r.right == right[0].upper()]
        if und_px:
            strikes = sorted({r.strike for r in rows}, key=lambda k: abs(k - und_px))[: strikes_around * 2]
            rows = [r for r in rows if r.strike in strikes]
        rows.sort(key=lambda r: (r.strike, r.right))
        return {"underlying": underlying.upper(), "underlying_price": und_px, "expiration": expiration,
                "contracts": [r.as_dict() for r in rows]}

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    @_tool_errors
    async def price_option(spot: float, strike: float, days_to_expiry: float, volatility: float,
                           right: Literal["call", "put"], rate: float = 0.04, dividend_yield: float = 0.0,
                           on_futures: bool = False) -> dict:
        """Theoretical price and greeks: Black-Scholes (stock/index), or Black-76 when
        on_futures. volatility and rates are decimals (0.25 = 25%)."""
        t = year_fraction(days_to_expiry)
        if on_futures:
            return {"model": "black76", "price": round(black76_price(spot, strike, t, volatility, right == "call", rate), 4)}
        g = bs_greeks(spot, strike, t, volatility, right == "call", rate, dividend_yield)
        return {"model": "black-scholes", **g.as_dict()}

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    @_tool_errors
    async def list_futures() -> dict:
        """Supported futures roots with contract specs, margins (approximate) and the next
        listed contracts."""
        today = date.today()
        return {"futures": [
            {"root": f.root, "name": f.name, "exchange": f.exchange, "multiplier": f.multiplier, "tick": f.tick,
             "tick_value": round(f.tick_value, 4), "initial_margin": f.initial_margin,
             "maintenance_margin": f.maintenance_margin,
             "contracts": [{"symbol": c.symbol, "last_trading_day": c.expiry.isoformat()}
                           for c in ins.listed_contracts(f, today, 3)]}
            for f in ins.FUTURES.values()],
            "note": "Quotes for every month of a root come from the front-month continuous series."}

    # ------------------------------------------------------------- accounts
    @mcp.tool(annotations=RO)
    @_tool_errors
    async def list_accounts() -> dict:
        """Your paper accounts."""
        return {"accounts": await run(broker.list_accounts, _user())}

    @mcp.tool(annotations=WRITE)
    @_tool_errors
    async def create_account(name: str, kind: Literal["cash", "margin"] = "margin",
                             starting_cash: Annotated[float, Field(ge=1000, le=100_000_000)] = 100_000) -> dict:
        """Create a paper account. Margin accounts allow shorting, naked options and futures
        (Reg T style requirements); cash accounts allow stock, long options, covered calls,
        cash-secured puts and defined-risk spreads."""
        return await run(broker.create_account, _user(), name, kind, starting_cash)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
    @_tool_errors
    async def reset_account(account: str, starting_cash: float | None = None) -> dict:
        """Erase an account's positions, orders and history and start again with fresh cash."""
        u = _user()
        return await run(broker.reset_account, u, broker.resolve_account(u, account), starting_cash)

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_account(account: str | None = None) -> dict:
        """Balances, equity, P&L, margin requirement, buying power, positions (with live
        prices) and open orders. `account` is an id or name (default: your first)."""
        u = _user()
        return await run(broker.summary, u, broker.resolve_account(u, account))

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_orders(account: str | None = None,
                         status: Literal["open", "filled", "cancelled", "rejected", "expired"] | None = None,
                         limit: Annotated[int, Field(ge=1, le=200)] = 30) -> dict:
        """Orders, newest first."""
        u = _user()
        return {"orders": await run(broker.orders, u, broker.resolve_account(u, account), status, limit)}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_activity(account: str | None = None, limit: Annotated[int, Field(ge=1, le=200)] = 30) -> dict:
        """Fills, commissions, futures variation margin, exercises/assignments/expirations,
        newest first."""
        u = _user()
        return {"activity": await run(broker.activity, u, broker.resolve_account(u, account), limit)}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_performance(account: str | None = None) -> dict:
        """Daily end-of-day equity history of an account, with return and drawdown."""
        u = _user()
        snaps = await run(broker.snapshots, u, broker.resolve_account(u, account))
        out: dict[str, Any] = {"snapshots": snaps}
        if len(snaps) >= 2:
            eq = [s["equity"] for s in snaps]
            peak, dd = eq[0], 0.0
            for v in eq:
                peak = max(peak, v)
                dd = min(dd, v / peak - 1)
            out["return_pct"] = round((eq[-1] / eq[0] - 1) * 100, 2)
            out["max_drawdown_pct"] = round(dd * 100, 2)
        return out

    # ---------------------------------------------------------------- orders
    def _spec(legs: list[LegIn], order_type: str, limit_price: float | None, stop_price: float | None,
              tif: str) -> OrderSpec:
        return OrderSpec([Leg(ins.parse(l.symbol).symbol, Side(l.side), l.quantity) for l in legs],
                         OrderType(order_type), limit_price, stop_price, tif)

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def preview_order(legs: Annotated[list[LegIn], Field(min_length=1, max_length=4)],
                            account: str | None = None,
                            order_type: Literal["market", "limit", "stop", "stop_limit"] = "market",
                            limit_price: float | None = None, stop_price: float | None = None,
                            tif: Literal["day", "gtc", "opg", "cls"] = "day") -> dict:
        """Estimate an order without placing it: current bid/ask per leg, net price,
        commission, cash change and the margin requirement / excess liquidity before and
        after. `accepted` says whether place_order would accept it now.
        legs: 1 leg for stock/option/future orders; 2-4 option legs (optionally with the
        underlying stock) for spreads, straddles, condors, collars, buy-writes.
        order_type: market | limit | stop | stop_limit (multi-leg: market or limit).
        limit_price: single leg = price per share/contract; multi-leg = NET price per spread
        unit (legs divided by their common quantity): positive = you pay a debit, negative =
        you receive a credit. tif: day (expires at the close), gtc, opg (market-on-open: fills
        at the official open of the next session, from the daily bar) or cls (market-on-close:
        fills at the official close of today's session, or of the next one once today's has
        passed; refused in the last 10 minutes before the close). opg/cls: stocks and ETFs,
        market orders only. Other option fills take the ask (buy) / bid (sell); stock and
        futures fills take the last price +/- 2 bps; `price_source` says which."""
        u = _user()
        return await run(broker.preview, u, broker.resolve_account(u, account),
                         _spec(legs, order_type, limit_price, stop_price, tif))

    @mcp.tool(annotations=WRITE)
    @_tool_errors
    async def place_order(legs: Annotated[list[LegIn], Field(min_length=1, max_length=4)],
                          account: str | None = None,
                          order_type: Literal["market", "limit", "stop", "stop_limit"] = "market",
                          limit_price: float | None = None, stop_price: float | None = None,
                          tif: Literal["day", "gtc", "opg", "cls"] = "day", note: str | None = None) -> dict:
        """Place a paper order. Fills immediately if marketable and the market is open,
        else rests (status open) until it can fill, expires (day) or is cancelled. Fills
        are all-or-none at the bid/ask. Rejected orders explain why (buying power, cash
        account rules). `note` is kept with the order (e.g. your thesis).
        legs: 1 leg for stock/option/future orders; 2-4 option legs (optionally with the
        underlying stock) for spreads, straddles, condors, collars, buy-writes.
        order_type: market | limit | stop | stop_limit (multi-leg: market or limit).
        limit_price: single leg = price per share/contract; multi-leg = NET price per spread
        unit (legs divided by their common quantity): positive = you pay a debit, negative =
        you receive a credit. tif: day (expires at the close), gtc, opg (market-on-open: fills
        at the official open of the next session, from the daily bar) or cls (market-on-close:
        fills at the official close of today's session, or of the next one once today's has
        passed; refused in the last 10 minutes before the close). opg/cls: stocks and ETFs,
        market orders only. Other option fills take the ask (buy) / bid (sell); stock and
        futures fills take the last price +/- 2 bps; `price_source` says which."""
        u = _user()
        return await run(broker.place, u, broker.resolve_account(u, account),
                         _spec(legs, order_type, limit_price, stop_price, tif), "mcp", note)

    @mcp.tool(annotations=WRITE)
    @_tool_errors
    async def cancel_order(order_id: str) -> dict:
        """Cancel an open order."""
        return await run(broker.cancel, _user(), order_id)

    # -------------------------------------------------------------- backtests
    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    @_tool_errors
    async def list_strategies() -> dict:
        """Built-in backtest strategies with their parameters and defaults."""
        return {"strategies": [s.schema() for s in bt.STRATEGIES.values()],
                "model_notes": "Daily bars; market orders fill at the next open (+2 bps slippage); options are "
                               "priced with Black-Scholes from 30-day realized vol x iv_premium with a skew; "
                               "futures use continuous series (/ES1) without roll costs."}

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
    @_tool_errors
    async def run_backtest(strategy: str, symbols: Annotated[list[str], Field(min_length=1, max_length=20)],
                           start: str, end: str | None = None, params: dict[str, Any] | None = None,
                           initial_cash: Annotated[float, Field(ge=1000, le=100_000_000)] = 100_000,
                           account_kind: Literal["cash", "margin"] = "margin",
                           iv_premium: Annotated[float, Field(ge=0.5, le=3)] = 1.2,
                           skew: Annotated[float, Field(ge=0, le=3)] = 0.8) -> dict:
        """Backtest a built-in strategy on daily data (dates YYYY-MM-DD) and save the run.
        Returns metrics (CAGR, Sharpe, Sortino, max drawdown, win rate, benchmark, alpha/beta),
        a thinned equity curve, recent trades and the dashboard link. iv_premium and skew
        shape modelled option prices (ignored by stock/futures strategies)."""
        u = _user()
        s, e = _date(start), _date(end, date.today())
        result = await run(bt.run_strategy, provider, strategy, symbols, s, e, params or {}, initial_cash,
                           account_kind, iv_premium=iv_premium, skew=skew)
        run_id = await run(store.save, u, strategy, params or {}, symbols, s, e, initial_cash, result)
        return {"id": run_id, "url": f"{app_url}/backtests/{run_id}", "metrics": result.metrics,
                "equity_curve": result.curve(60), "trades": [t.as_dict() for t in result.trades[-25:]],
                "trade_count": len(result.trades), "rejected": result.rejected[:10], "log": result.logs[:20],
                "assumptions": ({"iv_premium": iv_premium, "skew": skew,
                                 "note": "option prices are modelled, not historical quotes"}
                                if strategy in ("covered_call", "wheel") else None)}

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
    @_tool_errors
    async def sweep_backtest(strategy: str, symbols: Annotated[list[str], Field(min_length=1, max_length=10)],
                             start: str, grid: dict[str, list[Any]], end: str | None = None,
                             initial_cash: float = 100_000) -> dict:
        """Run a strategy over every combination of parameter values (at most 40), sorted by
        Sharpe. The top in-sample row is usually overfit: confirm it on a later period."""
        s, e = _date(start), _date(end, date.today())
        rows = await run(bt.sweep, provider, strategy, symbols, s, e, grid, initial_cash)
        return {"results": rows, "warning": "In-sample results; validate the winner out of sample."}

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def get_backtest(backtest_id: str) -> dict:
        """A saved backtest run: parameters, metrics, equity curve and trades."""
        return await run(store.get, _user(), backtest_id)

    @mcp.tool(annotations=RO)
    @_tool_errors
    async def list_backtests(limit: Annotated[int, Field(ge=1, le=100)] = 20) -> dict:
        """Your saved backtest runs, newest first."""
        return {"backtests": await run(store.list, _user(), limit)}

    return mcp
