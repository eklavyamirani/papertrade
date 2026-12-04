"""The live paper broker: accounts, orders, fills and end-of-day processing, stored in
the database. All portfolio arithmetic lives in ``core.Book``."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from . import clock
from . import db
from . import instruments as ins
from .core import (AccountKind, Book, Commissions, Event, Leg, OrderSpec, OrderType, Position, Quote, Side,
                   plan_fill, required_quote_symbols)
from .instruments import AssetClass
from .marketdata import Provider

log = logging.getLogger(__name__)


class BrokerError(ValueError):
    """A user-facing refusal (bad input, not found, not allowed)."""


@dataclass
class Prices:
    quotes: dict[str, Quote]

    def last(self) -> dict[str, float]:
        out = {}
        for s, q in self.quotes.items():
            px = q.mid if q.mid is not None else q.last
            if px is not None:
                out[s] = px
        return out


def _r(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


class Broker:
    def __init__(self, sessions: sessionmaker, provider: Provider, commissions: Commissions | None = None,
                 now=clock.now_et):
        self.sessions = sessions
        self.provider = provider
        self.commissions = commissions or Commissions()
        self.now = now

    # ------------------------------------------------------------ accounts
    def create_account(self, owner: str, name: str, kind: str = "margin", cash: float = 100_000) -> dict:
        if kind not in ("cash", "margin"):
            raise BrokerError("kind is cash or margin")
        if not 1_000 <= cash <= 100_000_000:
            raise BrokerError("starting cash must be between 1,000 and 100,000,000")
        name = (name or "").strip()[:80] or "Paper account"
        with self.sessions.begin() as s:
            if s.scalar(select(db.Account).where(db.Account.owner == owner, db.Account.name == name,
                                                 db.Account.archived.is_(False))):
                raise BrokerError(f"you already have an account named {name!r}")
            a = db.Account(owner=owner, name=name, kind=kind, starting_cash=cash, cash=cash)
            s.add(a)
            s.flush()
            s.add(db.Activity(account_id=a.id, kind="deposit", cash=cash, note="starting cash"))
            return self._account_row(a)

    def list_accounts(self, owner: str) -> list[dict]:
        with self.sessions() as s:
            rows = s.scalars(select(db.Account).where(db.Account.owner == owner, db.Account.archived.is_(False))
                             .order_by(db.Account.created_at)).all()
            return [self._account_row(a) for a in rows]

    def resolve_account(self, owner: str, account: str | None) -> str:
        """Accept an account id or name; default to the only/first account."""
        accts = self.list_accounts(owner)
        if not accts:
            raise BrokerError("no accounts yet: create one first (create_account)")
        if not account:
            return accts[0]["id"]
        for a in accts:
            if account in (a["id"], a["name"]):
                return a["id"]
        names = ", ".join(f"{a['name']} ({a['id']})" for a in accts)
        raise BrokerError(f"no account {account!r}; yours: {names}")

    def reset_account(self, owner: str, account_id: str, cash: float | None = None) -> dict:
        with self.sessions.begin() as s:
            a = self._owned(s, owner, account_id, lock=True)
            for model in (db.Position, db.Order, db.Activity, db.Snapshot):
                for row in s.scalars(select(model).where(model.account_id == a.id)).all():
                    s.delete(row)
            a.starting_cash = cash or a.starting_cash
            a.cash = a.starting_cash
            a.margin_call = False
            s.add(db.Activity(account_id=a.id, kind="deposit", cash=a.cash, note="account reset"))
            return self._account_row(a)

    def archive_account(self, owner: str, account_id: str) -> dict:
        with self.sessions.begin() as s:
            a = self._owned(s, owner, account_id)
            a.archived = True
            return self._account_row(a)

    @staticmethod
    def _account_row(a: db.Account) -> dict:
        return {"id": a.id, "name": a.name, "kind": a.kind, "starting_cash": a.starting_cash,
                "created_at": a.created_at.isoformat() if a.created_at else None}

    def _owned(self, s: Session, owner: str, account_id: str, lock: bool = False) -> db.Account:
        stmt = select(db.Account).where(db.Account.id == account_id, db.Account.owner == owner,
                                        db.Account.archived.is_(False))
        if lock:
            stmt = stmt.with_for_update()
        a = s.scalar(stmt)
        if a is None:
            raise BrokerError(f"no account {account_id}")
        return a

    # --------------------------------------------------------------- books
    @staticmethod
    def _load_book(s: Session, a: db.Account) -> Book:
        rows = s.scalars(select(db.Position).where(db.Position.account_id == a.id)).all()
        positions = {r.symbol: Position(r.symbol, AssetClass(r.asset_class), r.multiplier, r.qty, r.avg_price,
                                        r.mark, r.realized_pnl) for r in rows}
        return Book(a.cash, AccountKind(a.kind), positions)

    @staticmethod
    def _save_book(s: Session, a: db.Account, book: Book) -> None:
        a.cash = round(book.cash, 6)
        rows = {r.symbol: r for r in s.scalars(select(db.Position).where(db.Position.account_id == a.id)).all()}
        for sym, p in book.positions.items():
            r = rows.pop(sym, None)
            if r is None:
                r = db.Position(account_id=a.id, symbol=sym, asset_class=p.asset_class.value, multiplier=p.multiplier)
                s.add(r)
            r.qty, r.avg_price, r.mark, r.realized_pnl = p.qty, p.avg_price, p.mark, p.realized_pnl
        for r in rows.values():
            s.delete(r)

    @staticmethod
    def _record(s: Session, account_id: str, events: list[Event], order_id: str | None = None) -> None:
        for e in events:
            s.add(db.Activity(account_id=account_id, kind=e.kind, symbol=e.symbol, qty=e.qty, price=e.price,
                              cash=round(e.cash, 6), realized=round(e.realized, 6), order_id=order_id, note=e.note))

    def prices(self, symbols: set[str]) -> Prices:
        return Prices(self.provider.quotes(sorted(symbols)))

    # ------------------------------------------------------------ summary
    def summary(self, owner: str, account_id: str) -> dict:
        with self.sessions() as s:
            a = self._owned(s, owner, account_id)
            book = self._load_book(s, a)
            open_orders = s.scalars(select(db.Order).where(db.Order.account_id == a.id, db.Order.status == "open")
                                    .order_by(db.Order.created_at)).all()
            row = self._account_row(a)
            margin_call = a.margin_call
        prices = self.prices(required_quote_symbols(list(book.positions))).last()
        return self._summarize(row, book, prices, margin_call, [self._order_row(o) for o in open_orders])

    def _summarize(self, row: dict, book: Book, prices: dict[str, float], margin_call: bool,
                   open_orders: list[dict]) -> dict:
        req = book.requirement(prices)
        equity = book.equity(prices)
        positions = []
        for p in sorted(book.positions.values(), key=lambda p: (p.asset_class.value, p.symbol)):
            inst = p.instrument
            px = prices.get(p.symbol)
            positions.append({
                "symbol": p.symbol, "description": inst.describe(), "asset_class": p.asset_class.value,
                "qty": p.qty, "avg_price": _r(p.avg_price, 4), "price": _r(px, 4),
                "market_value": _r(book.market_value(p, px)) if px is not None and not inst.is_future else None,
                "notional": _r(abs(p.qty) * (px or p.avg_price) * p.multiplier),
                "unrealized_pnl": _r(((px - p.avg_price) * p.qty * p.multiplier) if px is not None else None),
                "realized_pnl": _r(p.realized_pnl), "multiplier": p.multiplier,
                "expiry": inst.expiry.isoformat() if inst.expiry else None,
                "priced": px is not None,
            })
        excess = equity - req.initial
        bp_stock = excess * (2 if book.kind is AccountKind.MARGIN else 1)
        return {**row, "cash": _r(book.cash), "equity": _r(equity),
                "pnl_total": _r(equity - row["starting_cash"]),
                "pnl_total_pct": _r((equity / row["starting_cash"] - 1) * 100, 3),
                "margin_requirement": _r(req.initial), "maintenance_requirement": _r(req.maintenance),
                "excess_liquidity": _r(excess), "stock_buying_power": _r(max(bp_stock, 0.0)),
                "margin_call": margin_call or equity < req.maintenance,
                "warnings": req.violations, "positions": positions, "open_orders": open_orders,
                "market": {"equities_open": clock.equity_session_open(self.now()),
                           "futures_open": clock.futures_session_open(self.now()),
                           "data": f"{self.provider.name} (delayed quotes)" if self.provider.name == "yahoo" else self.provider.name}}

    # -------------------------------------------------------------- orders
    def _session_open_for(self, insts: list[ins.Instrument], at: datetime) -> bool:
        if any(i.is_future for i in insts):
            return clock.futures_session_open(at)
        return clock.equity_session_open(at)

    def _session_date_for(self, insts: list[ins.Instrument], at: datetime) -> date:
        at = at.astimezone(clock.ET)
        if any(i.is_future for i in insts):
            # the futures trading day rolls at 18:00 ET
            d = at.date() + (timedelta(days=1) if at.time() >= time(18, 0) else timedelta(0))
            return d if clock.is_trading_day(d) else clock.next_trading_day(d)
        d = at.date()
        if clock.is_trading_day(d) and at.time() < clock.EQUITY_CLOSE:
            return d
        return clock.next_trading_day(d)

    def _check_instruments(self, insts: list[ins.Instrument], at: datetime) -> None:
        today = at.astimezone(clock.ET).date()
        for i in insts:
            if i.expiry and i.expiry < today:
                raise BrokerError(f"{i.symbol} expired on {i.expiry}")

    def preview(self, owner: str, account_id: str, spec: OrderSpec) -> dict:
        """What the order would cost now and what it does to margin, without placing it."""
        try:
            insts = spec.validate()
        except (ValueError, ins.SymbolError) as e:
            raise BrokerError(str(e)) from e
        now = self.now()
        self._check_instruments(insts, now)
        with self.sessions() as s:
            a = self._owned(s, owner, account_id)
            book = self._load_book(s, a)
        symbols = required_quote_symbols(list(book.positions) + [l.symbol for l in spec.legs])
        prices = self.prices(symbols)
        return self._evaluate(book, spec, insts, prices)

    def _evaluate(self, book: Book, spec: OrderSpec, insts: list[ins.Instrument], prices: Prices) -> dict:
        missing = [l.symbol for l in spec.legs if l.symbol not in prices.quotes]
        if missing:
            raise BrokerError(f"no quote for {', '.join(missing)}: check the symbol (options must be listed)")
        natural = {l.symbol: prices.quotes[l.symbol].natural(l.side) for l in spec.legs}
        if any(v is None for v in natural.values()):
            raise BrokerError("no usable price for one of the legs right now")
        # value the fill at the limit for limit orders, else at the natural price
        fill_px = dict(natural)
        if spec.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT) and len(spec.legs) == 1:
            fill_px[spec.legs[0].symbol] = spec.limit_price  # type: ignore[assignment]
        last = prices.last()
        before, req_before = book.excess(last)
        after_book = copy.deepcopy(book)
        commission = 0.0
        for leg, inst in zip(spec.legs, insts):
            c = self.commissions.for_leg(inst, leg.quantity)
            commission += c
            after_book.apply_fill(inst, leg.signed_qty, fill_px[leg.symbol], c)
        after, req_after = after_book.excess(last)
        unit = spec.unit()
        net = sum(l.side.sign * natural[l.symbol] * (l.quantity / unit) for l in spec.legs)  # type: ignore[operator]
        new_violations = [v for v in req_after.violations if v not in req_before.violations]
        ok = not new_violations and (after >= 0 or after >= before)
        cash_change = 0.0
        for leg, inst in zip(spec.legs, insts):
            if not inst.is_future:
                cash_change -= leg.signed_qty * fill_px[leg.symbol] * inst.multiplier  # type: ignore[operator]
        return {
            "legs": [{"symbol": l.symbol, "description": i.describe(), "side": l.side.value, "quantity": l.quantity,
                      "bid": prices.quotes[l.symbol].bid, "ask": prices.quotes[l.symbol].ask,
                      "last": prices.quotes[l.symbol].last, "natural_price": _r(natural[l.symbol], 4)}
                     for l, i in zip(spec.legs, insts)],
            "net_price_per_unit": _r(net, 4), "units": unit,
            "estimated_cash_change": _r(cash_change - commission), "commission": _r(commission),
            "margin_requirement_before": _r(req_before.initial), "margin_requirement_after": _r(req_after.initial),
            "excess_liquidity_before": _r(before), "excess_liquidity_after": _r(after),
            "accepted": ok,
            "reason": None if ok else ("; ".join(new_violations) or
                                       f"insufficient buying power: excess liquidity would be {after:,.2f}"),
        }

    def place(self, owner: str, account_id: str, spec: OrderSpec, source: str = "web", note: str | None = None) -> dict:
        try:
            insts = spec.validate()
        except (ValueError, ins.SymbolError) as e:
            raise BrokerError(str(e)) from e
        now = self.now()
        self._check_instruments(insts, now)
        with self.sessions.begin() as s:
            a = self._owned(s, owner, account_id, lock=True)
            book = self._load_book(s, a)
            prices = self.prices(required_quote_symbols(list(book.positions) + [l.symbol for l in spec.legs]))
            ev = self._evaluate(book, spec, insts, prices)
            o = db.Order(account_id=a.id, order_type=spec.order_type.value, tif=spec.tif,
                         legs=[{"symbol": l.symbol, "side": l.side.value, "quantity": l.quantity} for l in spec.legs],
                         limit_price=spec.limit_price, stop_price=spec.stop_price,
                         session_date=self._session_date_for(insts, now), source=source, note=note,
                         status="open")
            if not ev["accepted"]:
                o.status, o.reason = "rejected", ev["reason"]
                s.add(o)
                s.flush()
                return {**self._order_row(o), "preview": ev}
            s.add(o)
            s.flush()
            if self._session_open_for(insts, now):
                self._try_fill(s, a, book, o, prices, now)
            row = self._order_row(o)
            if o.status == "open" and not self._session_open_for(insts, now):
                row["message"] = "market closed: the order rests until the session opens"
            return {**row, "preview": ev}

    def cancel(self, owner: str, order_id: str) -> dict:
        with self.sessions.begin() as s:
            o = s.get(db.Order, order_id)
            if o is None:
                raise BrokerError(f"no order {order_id}")
            self._owned(s, owner, o.account_id, lock=True)
            if o.status != "open":
                raise BrokerError(f"order {order_id} is {o.status}, not open")
            o.status, o.reason = "cancelled", "cancelled by you"
            return self._order_row(o)

    def orders(self, owner: str, account_id: str, status: str | None = None, limit: int = 50) -> list[dict]:
        with self.sessions() as s:
            self._owned(s, owner, account_id)
            stmt = select(db.Order).where(db.Order.account_id == account_id)
            if status:
                stmt = stmt.where(db.Order.status == status)
            rows = s.scalars(stmt.order_by(db.Order.created_at.desc()).limit(min(limit, 500))).all()
            return [self._order_row(o) for o in rows]

    def activity(self, owner: str, account_id: str, limit: int = 50) -> list[dict]:
        with self.sessions() as s:
            self._owned(s, owner, account_id)
            rows = s.scalars(select(db.Activity).where(db.Activity.account_id == account_id)
                             .order_by(db.Activity.ts.desc()).limit(min(limit, 500))).all()
            return [{"ts": r.ts.isoformat(), "kind": r.kind, "symbol": r.symbol, "qty": r.qty, "price": _r(r.price, 4),
                     "cash": _r(r.cash), "realized_pnl": _r(r.realized), "order_id": r.order_id, "note": r.note}
                    for r in rows]

    def snapshots(self, owner: str, account_id: str) -> list[dict]:
        with self.sessions() as s:
            self._owned(s, owner, account_id)
            rows = s.scalars(select(db.Snapshot).where(db.Snapshot.account_id == account_id)
                             .order_by(db.Snapshot.day)).all()
            return [{"day": r.day.isoformat(), "equity": _r(r.equity), "cash": _r(r.cash)} for r in rows]

    @staticmethod
    def _order_row(o: db.Order) -> dict:
        return {"id": o.id, "account_id": o.account_id, "status": o.status, "order_type": o.order_type,
                "tif": o.tif, "legs": o.legs, "limit_price": o.limit_price, "stop_price": o.stop_price,
                "stop_triggered": o.stop_triggered,
                "created_at": o.created_at.isoformat() if o.created_at else None,
                "filled_at": o.filled_at.isoformat() if o.filled_at else None,
                "fill_prices": o.fill_prices, "net_price": o.net_price, "commission": o.commission,
                "reason": o.reason, "note": o.note, "source": o.source,
                "session_date": o.session_date.isoformat() if o.session_date else None}

    @staticmethod
    def _spec(o: db.Order) -> OrderSpec:
        return OrderSpec([Leg(l["symbol"], Side(l["side"]), float(l["quantity"])) for l in o.legs],
                         OrderType(o.order_type), o.limit_price, o.stop_price, o.tif)

    def _try_fill(self, s: Session, a: db.Account, book: Book, o: db.Order, prices: Prices, now: datetime) -> bool:
        spec = self._spec(o)
        plan, triggered = plan_fill(spec, prices.quotes, o.stop_triggered)
        o.stop_triggered = triggered
        if plan is None:
            return False
        insts = [l.instrument() for l in spec.legs]
        last = prices.last()
        before, req_before = book.excess(last)
        trial = copy.deepcopy(book)
        events: list[Event] = []
        commission = 0.0
        for leg, inst in zip(spec.legs, insts):
            c = self.commissions.for_leg(inst, leg.quantity)
            commission += c
            events += trial.apply_fill(inst, leg.signed_qty, plan.prices[leg.symbol], c)
        after, req_after = trial.excess(last)
        new_violations = [v for v in req_after.violations if v not in req_before.violations]
        if new_violations or (after < 0 and after < before):
            o.status = "rejected"
            o.reason = "; ".join(new_violations) or f"insufficient buying power at fill time (excess would be {after:,.2f})"
            return False
        book.cash, book.positions = trial.cash, trial.positions
        self._save_book(s, a, book)
        self._record(s, a.id, events, o.id)
        o.status, o.filled_at = "filled", now
        o.fill_prices = {k: round(v, 4) for k, v in plan.prices.items()}
        o.net_price, o.commission = round(plan.net_unit, 4), round(commission, 2)
        return True

    # -------------------------------------------------------- engine loop
    def process_open_orders(self) -> int:
        """Try to fill every open order whose market is open. Returns fills."""
        now = self.now()
        with self.sessions() as s:
            open_orders = s.scalars(select(db.Order).where(db.Order.status == "open")).all()
            by_account: dict[str, list[str]] = {}
            symbols: set[str] = set()
            for o in open_orders:
                insts = [ins.parse(l["symbol"]) for l in o.legs]
                if not self._session_open_for(insts, now):
                    continue
                by_account.setdefault(o.account_id, []).append(o.id)
                symbols |= {l["symbol"] for l in o.legs}
            for acct in by_account:
                symbols |= set(s.scalars(select(db.Position.symbol).where(db.Position.account_id == acct)).all())
        if not by_account:
            return 0
        prices = self.prices(required_quote_symbols(sorted(symbols)))
        fills = 0
        for acct, order_ids in by_account.items():
            with self.sessions.begin() as s:
                a = s.scalar(select(db.Account).where(db.Account.id == acct).with_for_update())
                if a is None:
                    continue
                book = self._load_book(s, a)
                for oid in order_ids:
                    o = s.get(db.Order, oid)
                    if o is None or o.status != "open":
                        continue
                    if self._try_fill(s, a, book, o, prices, now):
                        fills += 1
        return fills

    def end_of_day(self, day: date | None = None) -> dict:
        """Run the daily jobs that are due. Safe to call repeatedly (each job runs once a day).

        - after 16:15 ET: expire day orders for stocks/options, exercise/assign/expire
          options expiring today, snapshot equity, flag margin calls
        - after 17:15 ET: settle futures (variation margin), expire futures day orders,
          cash-settle expiring futures
        """
        now = self.now().astimezone(clock.ET)
        day = day or now.date()
        if not clock.is_trading_day(day):
            return {}
        done: dict[str, str] = {}
        if now.date() > day or now.time() >= time(16, 15):
            done["equities"] = self._once("equities", day, lambda: self._eod_equities(day))
        if now.date() > day or now.time() >= time(17, 15):
            done["futures"] = self._once("futures", day, lambda: self._eod_futures(day))
        return {k: v for k, v in done.items() if v}

    def _once(self, job: str, day: date, fn) -> str | None:
        with self.sessions() as s:
            if s.get(db.DailyRun, (job, day)):
                return None
        summary = fn()
        with self.sessions.begin() as s:
            if not s.get(db.DailyRun, (job, day)):
                s.add(db.DailyRun(job=job, day=day, summary=summary))
        log.info("end of day %s %s: %s", job, day, summary)
        return summary

    def _eod_equities(self, day: date) -> str:
        expired_orders = 0
        with self.sessions.begin() as s:
            for o in s.scalars(select(db.Order).where(db.Order.status == "open", db.Order.tif == "day",
                                                      db.Order.session_date <= day)).all():
                if any(ins.parse(l["symbol"]).is_future for l in o.legs):
                    continue
                o.status, o.reason = "expired", f"day order not filled by the close of {day}"
                expired_orders += 1
        exercised = 0
        with self.sessions() as s:
            account_ids = s.scalars(select(db.Account.id).where(db.Account.archived.is_(False))).all()
        for acct in account_ids:
            with self.sessions.begin() as s:
                a = s.scalar(select(db.Account).where(db.Account.id == acct).with_for_update())
                book = self._load_book(s, a)
                expiring = [p for p in book.positions.values()
                            if p.asset_class is AssetClass.OPTION and p.instrument.expiry and p.instrument.expiry <= day]
                symbols = required_quote_symbols(list(book.positions))
                prices = self.prices(symbols).last() if book.positions else {}
                if expiring:
                    events = book.expire(day, prices)
                    exercised += len([e for e in events if e.kind in ("exercise", "assignment", "expiration")])
                    self._save_book(s, a, book)
                    self._record(s, a.id, events)
                    prices = self.prices(required_quote_symbols(list(book.positions))).last() if book.positions else {}
                equity = book.equity(prices)
                req = book.requirement(prices)
                a.margin_call = equity < req.maintenance
                snap = s.get(db.Snapshot, (a.id, day))
                if snap is None:
                    s.add(db.Snapshot(account_id=a.id, day=day, equity=round(equity, 2), cash=round(book.cash, 2)))
                else:
                    snap.equity, snap.cash = round(equity, 2), round(book.cash, 2)
        return f"{expired_orders} day orders expired, {exercised} option events, {len(account_ids)} snapshots"

    def _eod_futures(self, day: date) -> str:
        expired_orders = 0
        with self.sessions.begin() as s:
            for o in s.scalars(select(db.Order).where(db.Order.status == "open", db.Order.tif == "day",
                                                      db.Order.session_date <= day)).all():
                if any(ins.parse(l["symbol"]).is_future for l in o.legs):
                    o.status, o.reason = "expired", f"day order not filled by the {day} settlement"
                    expired_orders += 1
        settled = 0
        with self.sessions() as s:
            account_ids = s.scalars(select(db.Position.account_id)
                                    .where(db.Position.asset_class == AssetClass.FUTURE.value).distinct()).all()
        for acct in account_ids:
            with self.sessions.begin() as s:
                a = s.scalar(select(db.Account).where(db.Account.id == acct).with_for_update())
                book = self._load_book(s, a)
                futs = [p.symbol for p in book.positions.values() if p.asset_class is AssetClass.FUTURE]
                prices = self.prices(set(futs)).last()
                events = book.settle_futures(prices)
                events += book.expire(day, {}, final_futures=prices)
                settled += len(events)
                self._save_book(s, a, book)
                self._record(s, a.id, events)
        return f"{expired_orders} futures day orders expired, {settled} settlement events"
