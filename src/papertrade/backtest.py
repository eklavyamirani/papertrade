"""Event-driven daily backtester.

Each trading day:
1. orders placed yesterday fill against today's bar: market orders at the open (plus
   slippage), limit and stop orders when the bar's range reaches them;
2. options expiring today are exercised/assigned/expired at the close, futures are
   marked to the close (variation margin), as in live trading (``core.Book``);
3. the strategy's ``on_bar`` sees data up to today's close and may place orders for
   tomorrow (no look-ahead);
4. equity is recorded at the close.

Options: free historical option prices do not exist, so backtests price options with
Black-Scholes from the underlying's price and its 30-day realized volatility times
``iv_premium`` (implied volatility is usually above realized), bent by a linear
``skew`` in log-moneyness (out-of-the-money puts dearer, calls cheaper), with a
bid/ask spread.
Treat option backtests as a model, not a replay of the market.

Futures: use continuous symbols (``/ES1``): one series, no rolls, no roll cost.
Stocks: prices are split- and dividend-adjusted (dividends reinvested in the price).

Strategies that trade at the close (``close_to_open``) cannot run in this engine, whose
market orders fill at the next open: they compute their daily returns from the bars
directly (``vector_strategy``) and return the same ``Result``.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from . import instruments as ins
from .core import AccountKind, Book, Commissions, Event
from .instruments import Instrument, Right
from .marketdata import Provider
from .pricing import bs_greeks, bs_price, year_fraction

RISK_FREE = 0.04
TRADING_DAYS = 252


# ------------------------------------------------------------------ orders
@dataclass
class BtOrder:
    symbol: str
    qty: float  # signed
    limit: float | None = None
    stop: float | None = None
    tag: str = ""
    placed: date | None = None


@dataclass
class Trade:
    day: date
    symbol: str
    qty: float
    price: float
    commission: float
    realized: float
    kind: str
    tag: str = ""

    def as_dict(self) -> dict:
        return {"day": self.day.isoformat(), "symbol": self.symbol, "qty": self.qty, "price": round(self.price, 4),
                "commission": round(self.commission, 2), "realized_pnl": round(self.realized, 2), "kind": self.kind,
                "tag": self.tag}


class Context:
    """What a strategy sees and does on each bar."""

    def __init__(self, engine: Backtest):
        self._e = engine
        self.state: dict[str, Any] = {}  # free storage for the strategy

    @property
    def day(self) -> date:
        return self._e.day

    @property
    def symbols(self) -> list[str]:
        return list(self._e.symbols)

    def price(self, symbol: str) -> float:
        return self._e.price(symbol)

    def history(self, symbol: str, n: int | None = None) -> pd.DataFrame:
        df = self._e.data[symbol]
        df = df[df.index <= pd.Timestamp(self.day)]
        return df if n is None else df.iloc[-n:]

    def closes(self, symbol: str, n: int | None = None) -> pd.Series:
        return self.history(symbol, n)["close"]

    def position(self, symbol: str) -> float:
        p = self._e.book.positions.get(symbol)
        return p.qty if p else 0.0

    def positions(self) -> dict[str, float]:
        return {s: p.qty for s, p in self._e.book.positions.items()}

    @property
    def cash(self) -> float:
        return self._e.book.cash

    @property
    def equity(self) -> float:
        return self._e.equity()

    def order(self, symbol: str, qty: float, limit: float | None = None, stop: float | None = None, tag: str = "") -> None:
        if qty:
            self._e.pending.append(BtOrder(symbol, qty, limit, stop, tag, self.day))

    def order_target_qty(self, symbol: str, target: float, tag: str = "") -> None:
        pending = sum(o.qty for o in self._e.pending if o.symbol == symbol)
        self.order(symbol, target - self.position(symbol) - pending, tag=tag)

    def order_target_percent(self, symbol: str, pct: float, tag: str = "") -> None:
        """Hold ``pct`` of equity in ``symbol`` (stocks/ETFs; whole shares)."""
        px = self.price(symbol)
        target = math.floor(self.equity * pct / px) if pct >= 0 else -math.floor(self.equity * -pct / px)
        self.order_target_qty(symbol, target, tag)

    def close(self, symbol: str, tag: str = "") -> None:
        self.order_target_qty(symbol, 0, tag)

    def cancel_all(self) -> None:
        self._e.pending.clear()

    def option(self, underlying: str, right: str, days: int, strike: float | None = None,
               otm_pct: float | None = None, delta: float | None = None) -> str:
        """The OCC symbol of a (modelled) option: expiry = the first Friday at least
        ``days`` away; strike = given, or ``otm_pct`` out of the money, or the strike
        closest to ``delta`` (absolute, e.g. 0.3)."""
        spot = self.price(underlying)
        target = self.day + timedelta(days=days)
        expiry = target + timedelta(days=(4 - target.weekday()) % 7)
        step = 1 if spot < 50 else 2.5 if spot < 150 else 5 if spot < 500 else 10
        is_call = right.upper().startswith("C")
        if strike is None and delta is not None:
            sigma = self._e.vol(underlying)
            t = year_fraction((expiry - self.day).days)
            best, best_d = spot, 9.0
            for i in range(-40, 41):
                k = round(spot / step) * step + i * step
                if k <= 0:
                    continue
                d = abs(bs_greeks(spot, k, t, sigma, is_call, RISK_FREE).delta)
                if abs(d - abs(delta)) < best_d:
                    best, best_d = k, abs(d - abs(delta))
            strike = best
        if strike is None:
            pct = otm_pct or 0.0
            raw = spot * (1 + pct) if is_call else spot * (1 - pct)
            strike = round(raw / step) * step
        return ins.occ_symbol(underlying, expiry, "C" if is_call else "P", strike)

    def log(self, msg: str) -> None:
        if len(self._e.logs) < 500:
            self._e.logs.append(f"{self.day}: {msg}")


# --------------------------------------------------------------- strategy
@dataclass
class StrategySpec:
    name: str
    description: str
    fn: Callable[..., Any]
    params: dict[str, Any]  # defaults
    min_symbols: int = 1
    max_symbols: int = 20
    notes: str = ""
    vectorized: bool = False  # fn(provider, symbols, start, end, initial_cash, **params) -> Result

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "params": self.params,
                "symbols": f"{self.min_symbols}-{self.max_symbols}", "notes": self.notes}


STRATEGIES: dict[str, StrategySpec] = {}


def strategy(name: str, description: str, min_symbols: int = 1, max_symbols: int = 20, notes: str = ""):
    """Register ``fn(ctx, **params)``: called on every bar after the warm-up."""
    def wrap(fn):
        sig = inspect.signature(fn)
        defaults = {k: v.default for k, v in list(sig.parameters.items())[1:]}
        STRATEGIES[name] = StrategySpec(name, description, fn, defaults, min_symbols, max_symbols, notes)
        return fn
    return wrap


def vector_strategy(name: str, description: str, min_symbols: int = 1, max_symbols: int = 20, notes: str = ""):
    """Register ``fn(provider, symbols, start, end, initial_cash, **params) -> Result``: a
    strategy computed from the bars directly instead of through the event engine."""
    def wrap(fn):
        sig = inspect.signature(fn)
        defaults = {k: v.default for k, v in list(sig.parameters.items())[5:]}
        STRATEGIES[name] = StrategySpec(name, description, fn, defaults, min_symbols, max_symbols, notes, True)
        return fn
    return wrap


# --------------------------------------------------------------- engine
@dataclass
class Result:
    metrics: dict
    equity: pd.Series
    benchmark: pd.Series | None
    trades: list[Trade]
    logs: list[str]
    rejected: list[str] = field(default_factory=list)
    extra: dict[str, pd.Series] = field(default_factory=dict)  # more comparison curves, same index

    def curve(self, points: int = 300) -> list[dict]:
        eq = self.equity
        step = max(1, len(eq) // points)
        idx = list(range(0, len(eq), step))
        if idx[-1] != len(eq) - 1:
            idx.append(len(eq) - 1)
        bench = self.benchmark
        out = []
        for i in idx:
            row = {"day": eq.index[i].date().isoformat(), "equity": round(float(eq.iloc[i]), 2)}
            if bench is not None:
                row["benchmark"] = round(float(bench.iloc[i]), 2)
            for k, series in self.extra.items():
                row[k] = round(float(series.iloc[i]), 2)
            out.append(row)
        return out


class Backtest:
    def __init__(self, provider: Provider, symbols: list[str], start: date, end: date,
                 initial_cash: float = 100_000, account: AccountKind = AccountKind.MARGIN,
                 commissions: Commissions | None = None, slippage_bps: float = 2.0,
                 iv_premium: float = 1.2, skew: float = 0.8, option_spread_pct: float = 0.03,
                 benchmark: str | None = "SPY"):
        if end <= start:
            raise ValueError("end must be after start")
        if (end - start).days > 365 * 30:
            raise ValueError("at most 30 years")
        self.provider = provider
        self.symbols = [ins.parse(s).symbol for s in symbols]
        for s in self.symbols:
            inst = ins.parse(s)
            if inst.is_option:
                raise ValueError(f"{s}: backtest symbols are stocks, ETFs or continuous futures (/ES1); "
                                 "strategies trade options on them with ctx.option(...)")
            if inst.is_future and inst.expiry is not None:
                raise ValueError(f"{s}: use the continuous series /{inst.underlying}1 in backtests")
        self.start, self.end = start, end
        self.book = Book(initial_cash, account)
        self.initial_cash = initial_cash
        self.commissions = commissions or Commissions()
        self.slippage = slippage_bps / 10_000
        self.iv_premium, self.skew, self.option_spread = iv_premium, skew, option_spread_pct
        self.pending: list[BtOrder] = []
        self.trades: list[Trade] = []
        self.logs: list[str] = []
        self.rejected: list[str] = []
        warmup_start = start - timedelta(days=420)  # history for indicators (~280 trading days)
        self.data: dict[str, pd.DataFrame] = {s: provider.bars(s, warmup_start, end) for s in self.symbols}
        self.benchmark_symbol = benchmark if benchmark and benchmark not in self.symbols else None
        if self.benchmark_symbol:
            try:
                self.data[self.benchmark_symbol] = provider.bars(self.benchmark_symbol, warmup_start, end)
            except Exception:  # noqa: BLE001 - the benchmark is optional
                self.benchmark_symbol = None
        idx = None
        for s in self.symbols:
            i = self.data[s].index
            idx = i if idx is None else idx.intersection(i)
        days = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))] if idx is not None else []
        if len(days) < 2:
            raise ValueError("not enough overlapping trading days for these symbols in that range")
        self.days = days
        self.day: date = days[0].date()
        self._vol_cache: dict[tuple[str, date], float] = {}

    # prices -----------------------------------------------------------
    def _bar(self, symbol: str, day: date) -> pd.Series | None:
        df = self.data.get(symbol)
        if df is None:
            return None
        ts = pd.Timestamp(day)
        return df.loc[ts] if ts in df.index else None

    def vol(self, underlying: str) -> float:
        key = (underlying, self.day)
        if key not in self._vol_cache:
            closes = self.data[underlying]["close"]
            # closes strictly before today: options trade at the open, before today's close exists
            closes = closes[closes.index < pd.Timestamp(self.day)].iloc[-31:]
            rets = np.log(closes).diff().dropna()
            rv = float(rets.std() * math.sqrt(TRADING_DAYS)) if len(rets) > 5 else 0.25
            self._vol_cache[key] = max(rv, 0.05) * self.iv_premium
        return self._vol_cache[key]

    def _option_value(self, inst: Instrument, underlying_px: float) -> float:
        t = year_fraction((inst.expiry - self.day).days + 0.5) if inst.expiry else 0.0  # type: ignore[operator]
        k = inst.strike or 0.0
        return bs_price(underlying_px, k, t, self.smile(inst.underlying or "", underlying_px, k),
                        inst.right is Right.CALL, RISK_FREE)

    def smile(self, underlying: str, spot: float, strike: float) -> float:
        """Equity-index style skew: lower strikes carry higher implied volatility."""
        base = self.vol(underlying)
        if spot <= 0 or strike <= 0:
            return base
        return max(base * (1 - self.skew * math.log(strike / spot)), 0.03)

    def price(self, symbol: str, field_: str = "close") -> float:
        inst = ins.parse(symbol)
        if inst.is_option:
            und = inst.underlying or ""
            if und not in self.data:
                raise ValueError(f"{und} is not in this backtest's symbols")
            bar = self._bar(und, self.day)
            u = float(bar[field_]) if bar is not None else float(self.data[und]["close"][:pd.Timestamp(self.day)].iloc[-1])
            return self._option_value(inst, u)
        bar = self._bar(symbol, self.day)
        if bar is None:
            return float(self.data[symbol]["close"][:pd.Timestamp(self.day)].iloc[-1])
        return float(bar[field_])

    def prices(self) -> dict[str, float]:
        out = {s: self.price(s) for s in self.symbols}
        for s in self.book.positions:
            if s not in out:
                out[s] = self.price(s)
        return out

    def equity(self) -> float:
        return self.book.equity(self.prices())

    # fills ------------------------------------------------------------
    def _fill_price(self, o: BtOrder) -> float | None:
        inst = ins.parse(o.symbol)
        buy = o.qty > 0
        if inst.is_option:
            mid = self.price(o.symbol, "open")
            half = max(mid * self.option_spread / 2, 0.01)
            px = mid + half if buy else max(mid - half, 0.0)
            if o.limit is not None and ((buy and px > o.limit) or (not buy and px < o.limit)):
                return None
            return px
        bar = self._bar(o.symbol, self.day)
        if bar is None:
            return None
        op, hi, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
        slip = op * self.slippage
        if o.stop is not None:
            if buy and hi >= o.stop:
                base = max(op, o.stop)
            elif not buy and lo <= o.stop:
                base = min(op, o.stop)
            else:
                return None
            return base + slip if buy else base - slip
        if o.limit is not None:
            if buy and lo <= o.limit:
                return min(op, o.limit)
            if not buy and hi >= o.limit:
                return max(op, o.limit)
            return None
        return op + slip if buy else op - slip

    def _execute(self, orders: list[BtOrder]) -> None:
        keep: list[BtOrder] = []
        for o in orders:
            px = self._fill_price(o)
            if px is None:
                if o.limit is not None or o.stop is not None:
                    keep.append(o)  # good-till-cancelled in backtests
                continue
            inst = ins.parse(o.symbol)
            commission = self.commissions.for_leg(inst, o.qty)
            prices = self.prices()
            before, req_before = self.book.excess(prices)
            trial = copy.deepcopy(self.book)
            events = trial.apply_fill(inst, o.qty, px, commission)
            prices[o.symbol] = px
            after, req_after = trial.excess(prices)
            new_v = [v for v in req_after.violations if v not in req_before.violations]
            if new_v or (after < 0 and after < before):
                if len(self.rejected) < 200:
                    self.rejected.append(f"{self.day}: {o.symbol} {o.qty:+g} rejected: "
                                         f"{'; '.join(new_v) or f'insufficient buying power ({after:,.0f})'}")
                continue
            self.book = trial
            self._log_events(events, o.tag)
        self.pending = keep

    def _log_events(self, events: list[Event], tag: str = "") -> None:
        commission = sum(-e.cash for e in events if e.kind == "commission")
        for e in events:
            if e.kind in ("commission", "variation"):
                continue
            self.trades.append(Trade(self.day, e.symbol or "", e.qty, e.price, commission, e.realized, e.kind,
                                     tag or e.note))
            commission = 0.0

    def _end_of_day(self) -> None:
        closes = self.prices()
        und_closes = {s: closes[s] for s in self.symbols}
        events = self.book.expire(self.day, und_closes)
        self._log_events(events)
        futs = {s: p for s, p in closes.items() if ins.parse(s).is_future}
        self.book.settle_futures(futs)

    def run(self, fn: Callable[..., Any], params: dict[str, Any] | None = None, warmup: int = 0) -> Result:
        ctx = Context(self)
        params = params or {}
        values: list[float] = []
        for i, ts in enumerate(self.days):
            self.day = ts.date()
            self._execute(self.pending)
            self._end_of_day()
            if i >= warmup:
                fn(ctx, **params)
            values.append(self.equity())
        eq = pd.Series(values, index=self.days)
        bench = None
        bsym = self.benchmark_symbol or (self.symbols[0] if not ins.parse(self.symbols[0]).is_future else None)
        if bsym:
            closes = self.data[bsym]["close"].reindex(self.days).ffill()
            bench = closes / closes.iloc[0] * self.initial_cash
        metrics = compute_metrics(eq, bench, self.trades, self.initial_cash)
        metrics["benchmark_symbol"] = bsym
        metrics["rejected_orders"] = len(self.rejected)
        return Result(metrics, eq, bench, self.trades, self.logs, self.rejected)


def compute_metrics(eq: pd.Series, bench: pd.Series | None, trades: list[Trade], initial: float) -> dict:
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1 / 365.25)
    total = eq.iloc[-1] / initial - 1
    cagr = (eq.iloc[-1] / initial) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = float(rets.std() * math.sqrt(TRADING_DAYS)) if len(rets) > 1 else 0.0
    excess = rets - RISK_FREE / TRADING_DAYS
    sharpe = float(excess.mean() / rets.std() * math.sqrt(TRADING_DAYS)) if rets.std() > 0 else 0.0
    downside = rets[rets < 0]
    sortino = float(excess.mean() / downside.std() * math.sqrt(TRADING_DAYS)) if len(downside) > 1 and downside.std() > 0 else 0.0
    peak = eq.cummax()
    dd = eq / peak - 1
    max_dd = float(dd.min())
    # longest stretch under a previous peak, in calendar days
    under = dd < 0
    longest, start = 0, None
    for ts, u in under.items():
        if u and start is None:
            start = ts
        elif not u and start is not None:
            longest = max(longest, (ts - start).days)
            start = None
    if start is not None:
        longest = max(longest, (eq.index[-1] - start).days)
    closing = [t for t in trades if t.realized != 0]
    wins = [t.realized for t in closing if t.realized > 0]
    losses = [t.realized for t in closing if t.realized < 0]
    m = {
        "start": eq.index[0].date().isoformat(), "end": eq.index[-1].date().isoformat(),
        "initial_equity": round(initial, 2), "final_equity": round(float(eq.iloc[-1]), 2),
        "total_return_pct": round(total * 100, 2), "cagr_pct": round(cagr * 100, 2),
        "volatility_pct": round(vol * 100, 2), "sharpe": round(sharpe, 2), "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_dd * 100, 2), "longest_drawdown_days": longest,
        "calmar": round(cagr / abs(max_dd), 2) if max_dd < 0 else None,
        "fills": len(trades), "closing_fills": len(closing),
        "win_rate_pct": round(len(wins) / len(closing) * 100, 1) if closing else None,
        "avg_win": round(float(np.mean(wins)), 2) if wins else None,
        "avg_loss": round(float(np.mean(losses)), 2) if losses else None,
        "profit_factor": round(sum(wins) / -sum(losses), 2) if losses and wins else None,
        "commissions": round(sum(t.commission for t in trades), 2),
        "years": round(years, 2),
    }
    if bench is not None and len(bench) == len(eq):
        brets = bench.pct_change().dropna()
        btotal = bench.iloc[-1] / bench.iloc[0] - 1
        m["benchmark_return_pct"] = round(float(btotal) * 100, 2)
        bpeak = bench.cummax()
        m["benchmark_max_drawdown_pct"] = round(float((bench / bpeak - 1).min()) * 100, 2)
        if len(brets) > 2 and brets.var() > 0:
            aligned = pd.concat([rets, brets], axis=1).dropna()
            beta = float(np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1] / aligned.iloc[:, 1].var())
            alpha = (rets.mean() - beta * brets.mean()) * TRADING_DAYS
            m["beta"] = round(beta, 2)
            m["alpha_pct"] = round(float(alpha) * 100, 2)
    return m


# -------------------------------------------------------- built-in strategies
def _rsi(closes: pd.Series, period: int) -> float:
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    if loss.iloc[-1] == 0:
        return 100.0
    rs = gain.iloc[-1] / loss.iloc[-1]
    return float(100 - 100 / (1 + rs))


@strategy("buy_and_hold", "Buy equal weights of every symbol on day one and hold.")
def buy_and_hold(ctx: Context) -> None:
    if not ctx.state.get("bought"):
        for s in ctx.symbols:
            ctx.order_target_percent(s, 0.99 / len(ctx.symbols), tag="initial buy")
        ctx.state["bought"] = True


@strategy("sma_crossover", "Hold each symbol (equal weight) while its fast moving average is above its slow one; "
          "optionally short when below.", notes="Classic trend following; try fast=50, slow=200 (the 'golden cross').")
def sma_crossover(ctx: Context, fast: int = 50, slow: int = 200, allow_short: bool = False) -> None:
    w = 0.99 / len(ctx.symbols)
    for s in ctx.symbols:
        c = ctx.closes(s, slow + 1)
        if len(c) < slow:
            continue
        up = c.iloc[-fast:].mean() > c.iloc[-slow:].mean()
        target = w if up else (-w if allow_short else 0.0)
        cur = ctx.position(s)
        want_sign = 1 if target > 0 else -1 if target < 0 else 0
        have_sign = 1 if cur > 0 else -1 if cur < 0 else 0
        if want_sign != have_sign:
            ctx.order_target_percent(s, target, tag="fast above slow" if up else "fast below slow")


@strategy("rsi_mean_reversion", "Buy a symbol when its RSI drops below `buy_below`, sell when it rises above `sell_above`.",
          notes="Mean reversion works best on broad index ETFs; compare SPY vs single stocks.")
def rsi_mean_reversion(ctx: Context, period: int = 14, buy_below: float = 30, sell_above: float = 55,
                       trend_filter: int = 200) -> None:
    w = 0.99 / len(ctx.symbols)
    for s in ctx.symbols:
        c = ctx.closes(s, max(trend_filter, period * 5) + 1)
        if len(c) < period * 3:
            continue
        r = _rsi(c, period)
        in_trend = trend_filter <= 0 or c.iloc[-1] > c.iloc[-trend_filter:].mean()
        if ctx.position(s) == 0 and r < buy_below and in_trend:
            ctx.order_target_percent(s, w, tag=f"RSI {r:.0f} < {buy_below}")
        elif ctx.position(s) > 0 and r > sell_above:
            ctx.close(s, tag=f"RSI {r:.0f} > {sell_above}")


@strategy("momentum_rotation", "Every `rebalance_days`, hold the `top_n` symbols with the best `lookback` return "
          "(and above zero, else cash).", min_symbols=2,
          notes="Dual momentum style. Try SPY, EFA, IEF, GLD with lookback 126.")
def momentum_rotation(ctx: Context, lookback: int = 126, top_n: int = 1, rebalance_days: int = 21,
                      absolute_filter: bool = True) -> None:
    n = ctx.state.get("n", 0)
    ctx.state["n"] = n + 1
    if n % rebalance_days:
        return
    scores = {}
    for s in ctx.symbols:
        c = ctx.closes(s, lookback + 1)
        if len(c) > lookback:
            scores[s] = c.iloc[-1] / c.iloc[0] - 1
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_n]  # type: ignore[arg-type]
    if absolute_filter:
        ranked = [s for s in ranked if scores[s] > 0]
    for s in ctx.symbols:
        if s not in ranked and ctx.position(s):
            ctx.close(s, tag="rotated out")
    for s in ranked:
        ctx.order_target_percent(s, 0.98 / max(len(ranked), 1), tag=f"{lookback}d return {scores[s]:+.1%}")


@strategy("covered_call", "Own the stock in 100-share lots and sell a call against every lot, rolling at expiry.",
          max_symbols=1, notes="Options are modelled with Black-Scholes (see docs). Compare with buy_and_hold.")
def covered_call(ctx: Context, otm_pct: float = 0.05, days: int = 30, delta: float = 0.0) -> None:
    s = ctx.symbols[0]
    lots = math.floor(ctx.equity * 0.98 / ctx.price(s) / 100)
    if lots == 0 and not ctx.state.get("warned"):
        ctx.log(f"cannot afford 100 shares of {s} at {ctx.price(s):.2f}: raise initial_cash")
        ctx.state["warned"] = True
    shares = ctx.position(s)
    if shares < lots * 100 and not ctx.state.get("buying"):
        ctx.order_target_qty(s, lots * 100, tag="buy lots")
        ctx.state["buying"] = True
        return
    ctx.state["buying"] = False
    short_calls = {sym: q for sym, q in ctx.positions().items() if sym != s and q < 0}
    covered = int(shares // 100)
    if not short_calls and covered > 0:
        sym = ctx.option(s, "C", days, delta=delta or None, otm_pct=otm_pct)
        ctx.order(sym, -covered, tag="sell covered calls")


@strategy("wheel", "Sell cash-secured puts; if assigned, sell covered calls on the shares; repeat.", max_symbols=1,
          notes="Options are modelled with Black-Scholes (see docs).")
def wheel(ctx: Context, put_otm_pct: float = 0.05, call_otm_pct: float = 0.05, days: int = 30) -> None:
    s = ctx.symbols[0]
    opts = {sym: q for sym, q in ctx.positions().items() if sym != s}
    if opts:
        return
    shares = ctx.position(s)
    if shares >= 100:
        ctx.order(ctx.option(s, "C", days, otm_pct=call_otm_pct), -int(shares // 100), tag="sell calls on shares")
    else:
        if shares > 0:
            ctx.close(s, tag="odd lot")
        n = math.floor(ctx.cash * 0.95 / (ctx.price(s) * (1 - put_otm_pct) * 100))
        if n > 0:
            ctx.order(ctx.option(s, "P", days, otm_pct=put_otm_pct), -n, tag="sell cash-secured puts")


@strategy("futures_trend", "Long (or short) a continuous futures series while its fast average is above (below) "
          "its slow one. Symbol like /ES1, /MES1, /GC1, /CL1.", max_symbols=1,
          notes="Futures are leveraged: watch max drawdown. Uses whole contracts.")
def futures_trend(ctx: Context, fast: int = 20, slow: int = 100, contracts: int = 1, allow_short: bool = True) -> None:
    s = ctx.symbols[0]
    c = ctx.closes(s, slow + 1)
    if len(c) < slow:
        return
    up = c.iloc[-fast:].mean() > c.iloc[-slow:].mean()
    target = contracts if up else (-contracts if allow_short else 0)
    if ctx.position(s) != target:
        ctx.order_target_qty(s, target, tag="trend up" if up else "trend down")


_WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}


@vector_strategy(
    "close_to_open", "Overnight holding: buy every symbol (equal weight) at the regular-session close and sell at "
    "the next regular-session open, every trading day; flat during the session.",
    notes="Return per night = open[t+1] / close[t] - 1 - 2 x slippage_bps. weekdays = days whose close you buy "
          "(e.g. 'mon,tue,wed,thu'); skip_after_down_close skips nights after a lower close. Also reports the "
          "intraday-only (open -> close, same leverage and slippage) and buy-and-hold curves. Stocks and ETFs only: "
          "Yahoo's futures daily bars are Globex sessions, whose open is about the previous close. Leverage has no "
          "financing cost.")
def close_to_open(provider: Provider, symbols: list[str], start: date, end: date, initial_cash: float,
                  slippage_bps: float = 2.0, weekdays: str = "mon,tue,wed,thu,fri", skip_after_down_close: bool = False,
                  leverage: float = 1.0) -> Result:
    syms = [ins.parse(s).symbol for s in symbols]
    for sym in syms:
        inst = ins.parse(sym)
        if inst.is_future or inst.is_option:
            raise ValueError(f"{sym}: close_to_open takes stocks and ETFs; futures daily bars are Globex sessions "
                             "(the open is about the previous close), so close-to-open on them is meaningless")
    if not 0 < leverage <= 4:
        raise ValueError("leverage must be above 0 and at most 4")
    if not 0 <= slippage_bps <= 100:
        raise ValueError("slippage_bps must be between 0 and 100")
    try:
        days_in = {_WEEKDAYS[w.strip().lower()[:3]] for w in str(weekdays).split(",") if w.strip()}
    except KeyError as e:
        raise ValueError(f"weekdays: comma separated mon,tue,wed,thu,fri (got {weekdays!r})") from e
    if not days_in:
        raise ValueError("weekdays: at least one day")
    if (end - start).days > 365 * 30:
        raise ValueError("at most 30 years")
    bars = {s: provider.bars(s, start - timedelta(days=10), end) for s in syms}
    idx = None
    for df in bars.values():
        idx = df.index if idx is None else idx.intersection(df.index)
    opens = pd.DataFrame({s: bars[s]["open"].reindex(idx) for s in syms})
    closes = pd.DataFrame({s: bars[s]["close"].reindex(idx) for s in syms})
    in_range = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    if in_range.sum() < 2:
        raise ValueError("not enough overlapping trading days for these symbols in that range")
    slip = slippage_bps / 10_000
    prev_close = closes.shift(1)
    night = opens / prev_close - 1 - 2 * slip  # held from yesterday's close to today's open
    entry_day = pd.Series(idx, index=idx).shift(1)  # the night's entry (close) day
    ok_day = entry_day.map(lambda d: pd.notna(d) and d.weekday() in days_in).astype(bool)
    entered = pd.DataFrame({s: ok_day for s in syms}, index=idx)
    if skip_after_down_close:
        entered &= ~(prev_close < closes.shift(2)).astype(bool)
    entered &= prev_close.notna() & opens.notna()
    first = idx[in_range][0]
    entered.loc[idx <= first] = False  # the run starts at the first day's close
    night_r = (night.where(entered, 0.0)).mean(axis=1) * leverage
    intraday_r = (closes / opens - 1 - 2 * slip).mean(axis=1) * leverage
    hold_r = (closes / prev_close - 1).mean(axis=1)
    days = idx[in_range]
    first_mask = days == first

    def curve(r: pd.Series) -> pd.Series:
        r = r.reindex(days).fillna(0.0)
        r[first_mask] = 0.0
        return (1 + r).cumprod() * initial_cash

    eq, intraday, hold = curve(night_r), curve(intraday_r), curve(hold_r)
    trades: list[Trade] = []
    alloc = eq.shift(1) * leverage / len(syms)
    for i, ts in enumerate(days[1:], start=1):
        prev = days[i - 1]
        for s in syms:
            if not entered.at[ts, s]:
                continue
            c, o = float(closes.at[prev, s]), float(opens.at[ts, s])
            qty = float(alloc.iloc[i]) / c
            trades.append(Trade(prev.date(), s, round(qty, 4), c, 0.0, 0.0, "trade", "buy at close"))
            trades.append(Trade(ts.date(), s, -round(qty, 4), o, 0.0, float(alloc.iloc[i]) * float(night.at[ts, s]),
                                "trade", f"sell at open (net of {2 * slippage_bps:g} bps slippage)"))
    metrics = compute_metrics(eq, hold, trades, initial_cash)
    metrics["benchmark_symbol"] = f"buy and hold {','.join(syms)}"
    metrics["rejected_orders"] = 0
    metrics["nights_held"] = len(trades) // 2
    comparison = {}
    for name, series in (("intraday", intraday), ("buy_and_hold", hold)):
        m = compute_metrics(series, None, [], initial_cash)
        comparison[name] = {k: m[k] for k in ("total_return_pct", "cagr_pct", "volatility_pct", "sharpe",
                                              "max_drawdown_pct")}
    metrics["comparison"] = comparison
    return Result(metrics, eq, hold, trades, [], [], {"intraday": intraday})


def _coerce(default: Any, value: Any) -> Any:
    """Cast a parameter to the type of its default (MCP and forms send strings/floats)."""
    if isinstance(default, bool):
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(float(value))
    if isinstance(default, float):
        return float(value)
    return value


def run_strategy(provider: Provider, name: str, symbols: list[str], start: date, end: date,
                 params: dict | None = None, initial_cash: float = 100_000, account: str = "margin",
                 **engine_kw) -> Result:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; available: {', '.join(sorted(STRATEGIES))}")
    spec = STRATEGIES[name]
    if not spec.min_symbols <= len(symbols) <= spec.max_symbols:
        raise ValueError(f"{name} takes {spec.min_symbols}-{spec.max_symbols} symbols")
    params = dict(params or {})
    unknown = set(params) - set(spec.params)
    if unknown:
        raise ValueError(f"unknown params for {name}: {', '.join(sorted(unknown))}; "
                         f"allowed: {', '.join(spec.params)}")
    merged = {**spec.params, **{k: _coerce(spec.params[k], v) for k, v in params.items()}}
    if spec.vectorized:
        return spec.fn(provider, symbols, start, end, initial_cash, **merged)
    bt = Backtest(provider, symbols, start, end, initial_cash, AccountKind(account), **engine_kw)
    return bt.run(spec.fn, merged)


def sweep(provider: Provider, name: str, symbols: list[str], start: date, end: date, grid: dict[str, list],
          initial_cash: float = 100_000, max_runs: int = 40) -> list[dict]:
    """Run every combination of ``grid`` values. Beware: the best in-sample row is
    usually overfit; check it on a later period."""
    import itertools

    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    if len(combos) > max_runs:
        raise ValueError(f"{len(combos)} combinations; at most {max_runs}")
    rows = []
    for combo in combos:
        params = dict(zip(keys, combo))
        r = run_strategy(provider, name, symbols, start, end, params, initial_cash)
        m = r.metrics
        rows.append({"params": params, **{k: m.get(k) for k in ("total_return_pct", "cagr_pct", "sharpe",
                                                                "max_drawdown_pct", "fills", "win_rate_pct")}})
    return sorted(rows, key=lambda r: r["sharpe"] or -99, reverse=True)
