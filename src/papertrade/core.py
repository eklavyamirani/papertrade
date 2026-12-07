"""The portfolio core shared by live paper trading and the backtester.

A ``Book`` holds cash and positions. It applies fills, values the portfolio, computes
margin requirements, settles futures daily and expires options. It has no I/O: the
live broker loads a Book from the database and saves it back; the backtester keeps
one in memory.

Conventions
- Quantities are signed: long > 0, short < 0. Options and futures count contracts.
- Equity and option fills move cash by ``qty * price * multiplier``.
- Futures move no cash when opened. Profit and loss reaches cash through daily
  variation settlement against ``Position.mark`` (the last settlement price).
- ``equity`` (net liquidation) = cash + stock/option market value + futures P&L since
  the last settlement. An order is accepted when equity covers the initial margin
  requirement of the portfolio as it would be after the fill.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from . import instruments as ins
from .instruments import AssetClass, Instrument, Right


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class AccountKind(StrEnum):
    CASH = "cash"  # no borrowing, no naked short options, no shorting stock, no futures
    MARGIN = "margin"  # Reg T style margin, naked options, futures


@dataclass
class Commissions:
    per_share: float = 0.0
    per_option_contract: float = 0.65
    per_future_contract: float = 2.25
    min_per_order: float = 0.0

    def for_leg(self, inst: Instrument, qty: float) -> float:
        q = abs(qty)
        if inst.is_option:
            return q * self.per_option_contract
        if inst.is_future:
            return q * self.per_future_contract
        return q * self.per_share


@dataclass
class Position:
    symbol: str
    asset_class: AssetClass
    multiplier: float
    qty: float = 0.0
    avg_price: float = 0.0
    mark: float | None = None  # futures: settlement basis
    realized_pnl: float = 0.0

    @property
    def instrument(self) -> Instrument:
        return ins.parse(self.symbol)


@dataclass
class Event:
    """Something that changed cash or positions (for ledgers and activity feeds)."""
    kind: str  # trade | commission | variation | exercise | assignment | expiration | settlement
    symbol: str | None
    qty: float
    price: float
    cash: float
    realized: float = 0.0
    note: str = ""


@dataclass
class Requirement:
    initial: float
    maintenance: float
    violations: list[str] = field(default_factory=list)


class Book:
    def __init__(self, cash: float, kind: AccountKind = AccountKind.MARGIN,
                 positions: dict[str, Position] | None = None):
        self.cash = float(cash)
        self.kind = AccountKind(kind)
        self.positions: dict[str, Position] = positions or {}

    # ---------------------------------------------------------------- fills
    def apply_fill(self, inst: Instrument, qty: float, price: float, commission: float = 0.0,
                   kind: str = "trade") -> list[Event]:
        """Apply a signed fill. Returns the events it caused."""
        if qty == 0:
            return []
        pos = self.positions.get(inst.symbol)
        if pos is None:
            pos = Position(inst.symbol, inst.asset_class, inst.multiplier)
            self.positions[inst.symbol] = pos
        m = inst.multiplier
        events: list[Event] = []
        realized = 0.0
        cash = 0.0
        if pos.qty == 0 or math.copysign(1, pos.qty) == math.copysign(1, qty):
            new_qty = pos.qty + qty
            pos.avg_price = (pos.qty * pos.avg_price + qty * price) / new_qty
            if inst.is_future:
                pos.mark = price if pos.mark is None or pos.qty == 0 else (pos.qty * pos.mark + qty * price) / new_qty
            pos.qty = new_qty
            closing = 0.0
        else:
            closing = min(abs(qty), abs(pos.qty))
            direction = math.copysign(1, pos.qty)
            realized = (price - pos.avg_price) * closing * direction * m
            if inst.is_future:
                cash += (price - (pos.mark if pos.mark is not None else pos.avg_price)) * closing * direction * m
            remainder = qty + closing * direction  # what is left after closing
            pos.qty += -closing * direction
            if abs(pos.qty) < 1e-9:
                pos.qty = 0.0
            if remainder != 0 and pos.qty == 0:  # flipped through zero
                pos.qty = remainder
                pos.avg_price = price
                pos.mark = price if inst.is_future else None
            elif pos.qty == 0:
                pos.avg_price = 0.0
                pos.mark = None
        if not inst.is_future:
            cash -= qty * price * m
        pos.realized_pnl += realized
        self.cash += cash - commission
        events.append(Event(kind, inst.symbol, qty, price, cash, realized,
                            "closing" if closing else "opening"))
        if commission:
            events.append(Event("commission", inst.symbol, 0, 0, -commission))
        if pos.qty == 0:
            del self.positions[inst.symbol]
        return events

    # ------------------------------------------------------------- valuation
    def market_value(self, pos: Position, price: float) -> float:
        if pos.asset_class is AssetClass.FUTURE:
            return 0.0
        return pos.qty * price * pos.multiplier

    def unrealized(self, pos: Position, price: float) -> float:
        basis = pos.mark if pos.asset_class is AssetClass.FUTURE and pos.mark is not None else pos.avg_price
        return (price - basis) * pos.qty * pos.multiplier

    def equity(self, prices: dict[str, float]) -> float:
        total = self.cash
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is None:
                px = p.mark if p.asset_class is AssetClass.FUTURE and p.mark is not None else p.avg_price
            if p.asset_class is AssetClass.FUTURE:
                total += self.unrealized(p, px)
            else:
                total += self.market_value(p, px)
        return total

    # ---------------------------------------------------------------- margin
    def requirement(self, prices: dict[str, float]) -> Requirement:
        """Initial and maintenance requirement for the whole book (see module doc)."""
        margin = self.kind is AccountKind.MARGIN
        init = maint = 0.0
        violations: list[str] = []

        def px(sym: str, fallback: float) -> float:
            return prices.get(sym, fallback)

        stocks: dict[str, float] = {}
        options: list[tuple[Instrument, Position]] = []
        for p in self.positions.values():
            if p.asset_class is AssetClass.EQUITY:
                stocks[p.symbol] = p.qty
                value = abs(p.qty * px(p.symbol, p.avg_price))
                if p.qty > 0:
                    init += value * (0.5 if margin else 1.0)
                    maint += value * (0.25 if margin else 1.0)
                else:
                    if not margin:
                        violations.append(f"short stock ({p.symbol}) needs a margin account")
                    init += value * 0.5
                    maint += value * 0.3
            elif p.asset_class is AssetClass.FUTURE:
                spec = ins.FUTURES.get(p.instrument.underlying or "")
                if not margin:
                    violations.append(f"futures ({p.symbol}) need a margin account")
                if spec:
                    init += abs(p.qty) * spec.initial_margin
                    maint += abs(p.qty) * spec.maintenance_margin
            else:
                options.append((p.instrument, p))

        by_underlying: dict[str, list[tuple[Instrument, Position]]] = defaultdict(list)
        for inst, p in options:
            by_underlying[inst.underlying or ""].append((inst, p))

        for und, legs in by_underlying.items():
            und_px = prices.get(ins.INDEX_UNDERLYING_QUOTE.get(und, und), prices.get(und))
            opt_value = {inst.symbol: px(inst.symbol, p.avg_price) * 100 for inst, p in legs}
            remaining = {inst.symbol: p.qty for inst, p in legs}
            inst_of = {inst.symbol: inst for inst, _ in legs}
            # 1. covered calls against long stock
            shares = max(stocks.get(und, 0.0), 0.0)
            for sym in sorted((s for s in remaining if inst_of[s].right is Right.CALL and remaining[s] < 0),
                              key=lambda s: inst_of[s].strike or 0):
                cover = min(-remaining[sym], math.floor(shares / 100))
                if cover > 0:
                    remaining[sym] += cover
                    shares -= cover * 100
            # 2. same-expiry verticals
            for sym in [s for s in remaining if remaining[s] < 0]:
                short = inst_of[sym]
                longs = [s for s in remaining if remaining[s] > 0 and inst_of[s].right is short.right
                         and inst_of[s].expiry == short.expiry]
                for lsym in sorted(longs, key=lambda s: self._spread_risk(short, inst_of[s])):
                    n = min(-remaining[sym], remaining[lsym])
                    if n <= 0:
                        continue
                    width_risk = self._spread_risk(short, inst_of[lsym])  # per spread, dollars
                    net = (opt_value[lsym] - opt_value[sym]) * n
                    req = net if width_risk == 0 else width_risk * n + net
                    init += max(req, 0.0)
                    maint += max(req, 0.0)
                    remaining[sym] += n
                    remaining[lsym] -= n
                    if remaining[sym] >= 0:
                        break
            # 3. what is left: naked shorts and plain longs
            for sym, q in remaining.items():
                if q == 0:
                    continue
                inst = inst_of[sym]
                value = opt_value[sym] * abs(q)
                if q > 0:
                    init += value
                    maint += value
                    continue
                k = inst.strike or 0.0
                if und_px is None:
                    und_px = k
                if inst.right is Right.PUT and not margin:
                    req = k * 100 * abs(q)  # cash-secured put; its premium is already in cash
                    init += req - value
                    maint += req - value
                    continue
                if not margin:
                    violations.append(f"uncovered short call {sym} needs a margin account")
                pct = 0.15 if und in ins.CASH_SETTLED_ROOTS else 0.20
                otm = max(0.0, k - und_px) if inst.right is Right.CALL else max(0.0, und_px - k)
                floor_base = und_px if inst.right is Right.CALL else k
                per = max(pct * und_px - otm, 0.10 * floor_base) * 100
                init += per * abs(q) + value
                maint += per * abs(q) + value
        return Requirement(init, maint, violations)

    @staticmethod
    def _spread_risk(short: Instrument, long: Instrument) -> float:
        """Max loss at expiry per vertical spread (0 when the long leg covers the short)."""
        ks, kl = short.strike or 0.0, long.strike or 0.0
        if short.right is Right.CALL:
            return max(0.0, kl - ks) * 100
        return max(0.0, ks - kl) * 100

    def excess(self, prices: dict[str, float]) -> tuple[float, Requirement]:
        req = self.requirement(prices)
        return self.equity(prices) - req.initial, req

    # ---------------------------------------------------------- lifecycle
    def settle_futures(self, settles: dict[str, float]) -> list[Event]:
        """Daily variation margin: move futures P&L since the last mark into cash."""
        events = []
        for p in list(self.positions.values()):
            if p.asset_class is not AssetClass.FUTURE or p.symbol not in settles:
                continue
            price = settles[p.symbol]
            basis = p.mark if p.mark is not None else p.avg_price
            amount = (price - basis) * p.qty * p.multiplier
            p.mark = price
            if amount:
                self.cash += amount
                events.append(Event("variation", p.symbol, 0, price, amount, note="daily settlement"))
        return events

    def expire(self, today: date, underlying_prices: dict[str, float],
               final_futures: dict[str, float] | None = None) -> list[Event]:
        """Expire options and futures whose last trading day is on or before ``today``.

        Options at least $0.01 in the money are exercised (long) or assigned (short):
        equity options deliver 100 shares per contract at the strike, index options
        settle the intrinsic value in cash. Out-of-the-money options expire worthless.
        Futures settle in cash at the final price (no physical delivery here).
        """
        events: list[Event] = []
        for p in list(self.positions.values()):
            inst = p.instrument
            if inst.expiry is None or inst.expiry > today:
                continue
            if inst.is_future:
                final = (final_futures or {}).get(p.symbol)
                if final is None:
                    continue
                for e in self.apply_fill(inst, -p.qty, final, 0.0, kind="settlement"):
                    e.note = "final settlement at expiry"
                    events.append(e)
                continue
            und = inst.underlying or ""
            u = underlying_prices.get(ins.INDEX_UNDERLYING_QUOTE.get(und, und), underlying_prices.get(und))
            if u is None:
                continue
            intrinsic = inst.intrinsic(u)
            qty = p.qty
            if intrinsic < 0.01:
                for e in self.apply_fill(inst, -qty, 0.0, 0.0, kind="expiration"):
                    e.note = f"expired worthless ({und} {u:.2f})"
                    events.append(e)
                continue
            if inst.cash_settled:
                for e in self.apply_fill(inst, -qty, intrinsic, 0.0, kind="exercise" if qty > 0 else "assignment"):
                    e.note = f"cash-settled at intrinsic {intrinsic:.2f} ({und} {u:.2f})"
                    events.append(e)
                continue
            # physical delivery: close the option at zero, trade stock at the strike
            kind = "exercise" if qty > 0 else "assignment"
            for e in self.apply_fill(inst, -qty, 0.0, 0.0, kind=kind):
                e.note = f"{kind} at {inst.strike:g} ({und} {u:.2f})"
                events.append(e)
            shares = 100 * qty * (1 if inst.right is Right.CALL else -1)
            stock = ins.parse(und)
            for e in self.apply_fill(stock, shares, inst.strike or 0.0, 0.0, kind=kind):
                e.note = f"{'bought' if shares > 0 else 'sold'} {abs(shares):g} {und} at {inst.strike:g} by {kind}"
                events.append(e)
        return events


# ------------------------------------------------------------------ orders
@dataclass
class Leg:
    symbol: str
    side: Side
    quantity: float

    def instrument(self) -> Instrument:
        return ins.parse(self.symbol)

    @property
    def signed_qty(self) -> float:
        return self.side.sign * self.quantity


TIFS = ("day", "gtc", "opg", "cls")
AUCTION_TIFS = {"opg": "open", "cls": "close"}  # tif -> the official price it fills at


@dataclass
class OrderSpec:
    legs: list[Leg]
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None  # single leg: price; multi-leg: net per spread unit, debit > 0, credit < 0
    stop_price: float | None = None
    tif: str = "day"  # day | gtc | opg (market-on-open) | cls (market-on-close)

    def validate(self) -> list[Instrument]:
        if not self.legs:
            raise ValueError("an order needs at least one leg")
        if len(self.legs) > 4:
            raise ValueError("at most 4 legs")
        insts = []
        for leg in self.legs:
            inst = leg.instrument()
            if leg.quantity <= 0:
                raise ValueError(f"{leg.symbol}: quantity must be positive")
            if inst.asset_class is not AssetClass.EQUITY and leg.quantity != int(leg.quantity):
                raise ValueError(f"{leg.symbol}: options and futures trade in whole contracts")
            insts.append(inst)
        if len({i.symbol for i in insts}) != len(insts):
            raise ValueError("each leg needs a different symbol")
        if len(self.legs) > 1:
            if self.order_type not in (OrderType.MARKET, OrderType.LIMIT):
                raise ValueError("multi-leg orders are market or limit")
            if any(i.is_future for i in insts):
                raise ValueError("multi-leg orders are for options (and stock with options)")
        if self.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT) and self.limit_price is None:
            raise ValueError("limit_price is required")
        if self.order_type in (OrderType.STOP, OrderType.STOP_LIMIT) and self.stop_price is None:
            raise ValueError("stop_price is required")
        if self.tif not in TIFS:
            raise ValueError("tif is day, gtc, opg (market-on-open) or cls (market-on-close)")
        if self.tif in AUCTION_TIFS:
            if self.order_type is not OrderType.MARKET:
                raise ValueError(f"tif={self.tif} is a market-on-{AUCTION_TIFS[self.tif]} order: use order_type market")
            if any(i.asset_class is not AssetClass.EQUITY for i in insts):
                raise ValueError(f"tif={self.tif} is for stocks and ETFs (the NYSE/Nasdaq "
                                 f"{'opening' if self.tif == 'opg' else 'closing'} auction)")
        return insts

    def unit(self) -> float:
        """Spread units: the gcd of leg quantities (1 for single legs is the quantity)."""
        g = 0
        for leg in self.legs:
            g = math.gcd(g, int(round(leg.quantity)))
        return float(g or 1)


@dataclass
class Quote:
    symbol: str
    bid: float | None
    ask: float | None
    last: float | None
    ts: float = 0.0  # quote time (epoch seconds): the exchange time when the feed gives one
    source: str = ""
    bid_size: float | None = None
    ask_size: float | None = None
    # Indicative bid/ask are shown but never priced from (Yahoo's stock/futures bid/ask: a
    # single venue, often wide or stale): mid, fills and valuation use the last price.
    indicative: bool = False

    @property
    def has_bid_ask(self) -> bool:
        return bool(self.bid and self.ask and self.ask >= self.bid > 0)

    @property
    def mid(self) -> float | None:
        if not self.indicative and self.has_bid_ask:
            return (self.bid + self.ask) / 2  # type: ignore[operator]
        return self.last

    def natural(self, side: Side, slippage_bps: float = 2.0) -> float | None:
        """The price a marketable order would get: the ask to buy, the bid to sell (the last
        price +/- slippage when there is no firm bid/ask)."""
        if side is Side.BUY and self.ask and self.ask > 0 and not self.indicative:
            return self.ask
        if side is Side.SELL and self.bid and self.bid > 0 and not self.indicative:
            return self.bid
        if self.last is None:
            return None
        adj = self.last * slippage_bps / 10_000
        return self.last + adj if side is Side.BUY else max(self.last - adj, 0.0)

    def natural_source(self, side: Side) -> str | None:
        """Where ``natural`` takes its price from: ask, bid, or last (with slippage)."""
        if side is Side.BUY and self.ask and self.ask > 0 and not self.indicative:
            return "ask"
        if side is Side.SELL and self.bid and self.bid > 0 and not self.indicative:
            return "bid"
        return "last" if self.last is not None else None


@dataclass
class FillPlan:
    prices: dict[str, float]  # per leg symbol
    net_unit: float  # debit > 0, credit < 0, per spread unit


def plan_fill(spec: OrderSpec, quotes: dict[str, Quote], stop_triggered: bool = False) -> tuple[FillPlan | None, bool]:
    """Decide whether an order fills against current quotes.

    Returns (plan or None, stop_triggered). Market orders take the natural price
    (buy at ask, sell at bid). Limit orders fill when the natural price is at least as
    good as the limit, at the natural price. Stops trigger on the last trade (or mid)
    crossing the stop; then they act as market (stop) or limit (stop-limit) orders.
    """
    prices: dict[str, float] = {}
    for leg in spec.legs:
        q = quotes.get(leg.symbol)
        p = q.natural(leg.side) if q else None
        if p is None:
            return None, stop_triggered
        prices[leg.symbol] = p
    unit = spec.unit()
    net = sum(leg.side.sign * prices[leg.symbol] * (leg.quantity / unit) for leg in spec.legs)

    if spec.order_type in (OrderType.STOP, OrderType.STOP_LIMIT) and not stop_triggered:
        leg = spec.legs[0]
        q = quotes[leg.symbol]
        ref = q.last if q.last is not None else q.mid
        if ref is None:
            return None, False
        hit = ref >= spec.stop_price if leg.side is Side.BUY else ref <= spec.stop_price  # type: ignore[operator]
        if not hit:
            return None, False
        stop_triggered = True
    if spec.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT):
        lim = spec.limit_price
        if len(spec.legs) == 1:
            leg = spec.legs[0]
            p = prices[leg.symbol]
            ok = p <= lim if leg.side is Side.BUY else p >= lim  # type: ignore[operator]
        else:
            ok = net <= lim + 1e-9  # type: ignore[operator]
        if not ok:
            return None, stop_triggered
    return FillPlan(prices, net), stop_triggered


def required_quote_symbols(spec_or_positions: list[str]) -> set[str]:
    """Symbols whose prices are needed to value positions (underlyings for options)."""
    out: set[str] = set()
    for sym in spec_or_positions:
        out.add(sym)
        inst = ins.parse(sym)
        if inst.is_option and inst.underlying:
            out.add(ins.INDEX_UNDERLYING_QUOTE.get(inst.underlying, inst.underlying))
    return out
