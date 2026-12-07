import math
from datetime import date, datetime

import pytest

from papertrade import instruments as ins
from papertrade.clock import ET, equity_session_open, futures_session_open, is_trading_day, nyse_holidays
from papertrade.core import (AccountKind, Book, Leg, OrderSpec, OrderType, Quote, Side, plan_fill)
from papertrade.pricing import bs_greeks, bs_price, implied_vol


# ------------------------------------------------------------- instruments
def test_parse_equity_option_future():
    assert ins.parse("aapl").symbol == "AAPL"
    o = ins.parse("AAPL  260116C00150000")
    assert (o.underlying, o.expiry, o.strike, o.right, o.multiplier) == ("AAPL", date(2026, 1, 16), 150.0, ins.Right.CALL, 100)
    assert o.symbol == "AAPL260116C00150000"
    f = ins.parse("/ESH27")
    assert f.is_future and f.multiplier == 50 and f.expiry == date(2027, 3, 19)
    front = ins.parse("/ES", today=date(2026, 12, 4))
    assert front.symbol == "/ESZ26" and front.expiry == date(2026, 12, 18)
    after = ins.parse("/ES", today=date(2026, 12, 19))
    assert after.symbol == "/ESH27"
    with pytest.raises(ins.SymbolError):
        ins.parse("/ESF27")  # ES lists H M U Z only
    with pytest.raises(ins.SymbolError):
        ins.parse("not a symbol!")


def test_energy_contract_expires_month_before():
    cl = ins.parse("/CLF27")
    assert cl.expiry.year == 2026 and cl.expiry.month == 12
    assert ins.parse("/CL", today=date(2026, 12, 4)).symbol == "/CLF27"


# ----------------------------------------------------------------- pricing
def test_put_call_parity_and_iv_roundtrip():
    s, k, t, r, v = 100.0, 105.0, 0.5, 0.04, 0.3
    c, p = bs_price(s, k, t, v, True, r), bs_price(s, k, t, v, False, r)
    assert math.isclose(c - p, s - k * math.exp(-r * t), rel_tol=1e-9)
    assert math.isclose(implied_vol(c, s, k, t, True, r), v, rel_tol=1e-4)
    g = bs_greeks(s, k, t, v, True, r)
    assert 0 < g.delta < 1 and g.gamma > 0 and g.theta < 0 and g.vega > 0


# ------------------------------------------------------------------ clock
def test_calendar():
    assert date(2026, 11, 26) in nyse_holidays(2026)  # Thanksgiving
    assert date(2026, 4, 3) in nyse_holidays(2026)  # Good Friday
    assert date(2026, 7, 3) in nyse_holidays(2026)  # July 4 observed (Saturday)
    assert not is_trading_day(date(2026, 12, 25))
    assert equity_session_open(datetime(2026, 12, 3, 10, 0, tzinfo=ET))
    assert not equity_session_open(datetime(2026, 12, 3, 16, 0, tzinfo=ET))
    assert futures_session_open(datetime(2026, 12, 3, 20, 0, tzinfo=ET))
    assert not futures_session_open(datetime(2026, 12, 3, 17, 30, tzinfo=ET))
    assert not futures_session_open(datetime(2026, 12, 5, 12, 0, tzinfo=ET))  # Saturday
    assert futures_session_open(datetime(2026, 12, 6, 18, 30, tzinfo=ET))  # Sunday evening


# ------------------------------------------------------------------- book
def test_stock_round_trip_and_short():
    b = Book(10_000, AccountKind.MARGIN)
    aapl = ins.parse("AAPL")
    b.apply_fill(aapl, 10, 100.0, 1.0)
    b.apply_fill(aapl, 10, 110.0)
    assert b.positions["AAPL"].avg_price == 105.0
    assert b.cash == 10_000 - 2100 - 1
    ev = b.apply_fill(aapl, -25, 120.0)
    assert ev[0].realized == pytest.approx(20 * 15)
    assert b.positions["AAPL"].qty == -5 and b.positions["AAPL"].avg_price == 120.0
    assert b.equity({"AAPL": 120.0}) == pytest.approx(10_000 - 1 + 300)


def test_futures_variation_and_close():
    b = Book(50_000)
    es = ins.parse("/ESH27")
    b.apply_fill(es, 2, 6000.0, 4.5)
    assert b.cash == 50_000 - 4.5  # no cash moves on open
    assert b.equity({es.symbol: 6010.0}) == pytest.approx(50_000 - 4.5 + 2 * 10 * 50)
    b.settle_futures({es.symbol: 6010.0})
    assert b.cash == pytest.approx(50_000 - 4.5 + 1000)
    b.apply_fill(es, -2, 6020.0)
    assert b.cash == pytest.approx(50_000 - 4.5 + 1000 + 1000)
    assert "/ESH27" not in b.positions


def test_option_expiry_physical_and_cash():
    b = Book(100_000)
    call = ins.parse("AAPL260116C00150000")
    put = ins.parse("AAPL260116P00140000")
    spx = ins.parse("SPX260116C06000000")
    b.apply_fill(call, 2, 5.0)
    b.apply_fill(put, -1, 3.0)
    b.apply_fill(spx, 1, 50.0)
    cash0 = b.cash
    events = b.expire(date(2026, 1, 16), {"AAPL": 160.0, "^SPX": 6100.0})
    assert b.positions["AAPL"].qty == 200  # long calls exercised
    assert b.positions["AAPL"].avg_price == 150.0
    assert "AAPL260116P00140000" not in b.positions  # OTM put expired
    assert b.cash == pytest.approx(cash0 - 200 * 150 + 100 * 100)  # SPX cash-settles 100 points
    kinds = {e.kind for e in events}
    assert {"exercise", "expiration"} <= kinds


def test_requirements_cash_vs_margin():
    prices = {"AAPL": 100.0, "AAPL260116C00110000": 2.0, "AAPL260116C00120000": 1.0,
              "AAPL260116P00090000": 1.5}
    cash = Book(100_000, AccountKind.CASH)
    cash.apply_fill(ins.parse("AAPL"), 100, 100.0)
    cash.apply_fill(ins.parse("AAPL260116C00110000"), -1, 2.0)  # covered call
    req = cash.requirement(prices)
    assert not req.violations
    assert req.initial == pytest.approx(10_000)  # stock in full, call covered
    cash.apply_fill(ins.parse("AAPL260116P00090000"), -1, 1.5)  # cash-secured put
    assert cash.requirement(prices).initial == pytest.approx(10_000 + 9000 - 150)

    m = Book(100_000, AccountKind.MARGIN)
    m.apply_fill(ins.parse("AAPL260116C00110000"), -1, 2.0)
    m.apply_fill(ins.parse("AAPL260116C00120000"), 1, 1.0)  # bear call spread, width 10
    req = m.requirement(prices).initial
    assert req == pytest.approx(1000 - 100)  # width minus credit
    naked = Book(100_000, AccountKind.MARGIN)
    naked.apply_fill(ins.parse("AAPL260116C00110000"), -1, 2.0)
    # max(20% * 100 - 10 OTM, 10% * 100) * 100 + 200 premium
    assert naked.requirement(prices).initial == pytest.approx(1000 + 200)
    bad = Book(100_000, AccountKind.CASH)
    bad.apply_fill(ins.parse("AAPL260116C00110000"), -1, 2.0)
    assert bad.requirement(prices).violations


# ------------------------------------------------------------------ fills
def q(sym, bid, ask, last=None):
    return Quote(sym, bid, ask, last if last is not None else (bid + ask) / 2)


def test_plan_fill_market_limit_stop():
    spec = OrderSpec([Leg("AAPL", Side.BUY, 10)])
    plan, _ = plan_fill(spec, {"AAPL": q("AAPL", 99.9, 100.1)})
    assert plan.prices["AAPL"] == 100.1
    lim = OrderSpec([Leg("AAPL", Side.BUY, 10)], OrderType.LIMIT, limit_price=100.0)
    assert plan_fill(lim, {"AAPL": q("AAPL", 99.9, 100.1)})[0] is None
    assert plan_fill(lim, {"AAPL": q("AAPL", 99.8, 99.95)})[0].prices["AAPL"] == 99.95
    stop = OrderSpec([Leg("AAPL", Side.SELL, 10)], OrderType.STOP, stop_price=95.0)
    assert plan_fill(stop, {"AAPL": q("AAPL", 96, 96.1)}) == (None, False)
    plan, trig = plan_fill(stop, {"AAPL": q("AAPL", 94.9, 95.0, 94.95)})
    assert trig and plan.prices["AAPL"] == 94.9


def test_plan_fill_spread_credit():
    legs = [Leg("AAPL260116C00110000", Side.SELL, 2), Leg("AAPL260116C00120000", Side.BUY, 2)]
    quotes = {"AAPL260116C00110000": q("AAPL260116C00110000", 2.0, 2.1),
              "AAPL260116C00120000": q("AAPL260116C00120000", 0.9, 1.0)}
    spec = OrderSpec(legs, OrderType.LIMIT, limit_price=-1.0)  # want at least 1.00 credit
    plan, _ = plan_fill(spec, quotes)
    assert plan.net_unit == pytest.approx(-1.0)
    spec.limit_price = -1.05
    assert plan_fill(spec, quotes)[0] is None


def test_order_validation():
    with pytest.raises(ValueError):
        OrderSpec([Leg("/ESH27", Side.BUY, 1.5)]).validate()
    with pytest.raises(ValueError):
        OrderSpec([Leg("AAPL", Side.BUY, 1)], OrderType.LIMIT).validate()
    OrderSpec([Leg("AAPL", Side.BUY, 0.5)]).validate()  # fractional shares are fine


# ---------------------------------------------------------- early closes (#4)
@pytest.mark.parametrize("year,expected", [
    # NYSE's published calendar (nyse.com/markets/hours-calendars) for 2026-2028
    (2026, {date(2026, 11, 27), date(2026, 12, 24)}),  # July 4 on a Saturday: no July 2/3 half day
    (2027, {date(2027, 11, 26)}),  # Dec 24, 2027 is the observed Christmas holiday
    (2028, {date(2028, 7, 3), date(2028, 11, 24)}),  # July 4 on a Tuesday
    (2025, {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}),
    (2023, {date(2023, 7, 3), date(2023, 11, 24)}),  # Dec 24, 2023 is a Sunday
    (2021, {date(2021, 11, 26)}),  # Dec 24, 2021 observed Christmas; July 4 a Sunday
])
def test_early_close_rules(year, expected):
    from papertrade.clock import nyse_early_closes
    assert set(nyse_early_closes(year)) == expected


def test_early_close_session():
    from papertrade.clock import equity_session_date, market_clock
    assert not equity_session_open(datetime(2026, 12, 24, 14, 0, tzinfo=ET))
    assert equity_session_open(datetime(2026, 12, 24, 12, 59, tzinfo=ET))
    assert not equity_session_open(datetime(2026, 12, 24, 13, 0, tzinfo=ET))
    assert equity_session_date(datetime(2026, 12, 24, 13, 30, tzinfo=ET)) == date(2026, 12, 28)
    assert equity_session_date(datetime(2026, 12, 24, 12, 30, tzinfo=ET)) == date(2026, 12, 24)
    m = market_clock(False, datetime(2026, 12, 24, 12, 0, tzinfo=ET))
    assert m["is_open"] and m["early_close"]
    assert m["next_close"] == "2026-12-24T13:00-05:00" and m["next_open"] == "2026-12-28T09:30-05:00"
    m = market_clock(False, datetime(2026, 12, 5, 12, 0, tzinfo=ET))  # Saturday
    assert not m["is_open"] and m["session_date"] == "2026-12-07"
    assert m["next_open"] == "2026-12-07T09:30-05:00" and m["next_close"] == "2026-12-07T16:00-05:00"
    f = market_clock(True, datetime(2026, 12, 5, 12, 0, tzinfo=ET))
    assert not f["is_open"] and f["next_open"] == "2026-12-06T18:00-05:00" and f["next_close"] == "2026-12-07T17:00-05:00"
    f = market_clock(True, datetime(2026, 12, 3, 10, 0, tzinfo=ET))
    assert f["is_open"] and f["next_close"] == "2026-12-03T17:00-05:00" and f["next_open"] == "2026-12-03T18:00-05:00"


def test_auction_tifs_validate():
    assert OrderSpec([Leg("SPY", Side.SELL, 10)], tif="opg").validate()
    with pytest.raises(ValueError, match="market"):
        OrderSpec([Leg("SPY", Side.SELL, 10)], OrderType.LIMIT, limit_price=1, tif="cls").validate()
    with pytest.raises(ValueError, match="stocks and ETFs"):
        OrderSpec([Leg("/ESH27", Side.BUY, 1)], tif="opg").validate()
    with pytest.raises(ValueError, match="tif"):
        OrderSpec([Leg("SPY", Side.BUY, 1)], tif="ioc").validate()
