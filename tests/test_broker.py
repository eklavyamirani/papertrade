from datetime import date, datetime

import pytest

from papertrade import db
from papertrade.broker import Broker, BrokerError
from papertrade.clock import ET
from papertrade.core import Leg, OrderSpec, OrderType, Side
from papertrade.marketdata import SyntheticProvider


class Clock:
    def __init__(self, at: datetime):
        self.at = at

    def __call__(self):
        return self.at


@pytest.fixture
def env(tmp_path):
    engine = db.make_engine(f"sqlite:///{tmp_path}/t.db")
    db.migrate(engine)
    clk = Clock(datetime(2026, 12, 3, 11, 0, tzinfo=ET))  # Thursday, market open
    provider = SyntheticProvider(today=date(2026, 12, 3))
    return Broker(db.make_sessionmaker(engine), provider, now=clk), clk, provider


def test_market_order_fills_and_summary(env):
    b, _, provider = env
    acct = b.create_account("alice", "Main", "margin", 100_000)
    o = b.place("alice", acct["id"], OrderSpec([Leg("AAPL", Side.BUY, 10)]))
    assert o["status"] == "filled"
    ask = provider.quote("AAPL").ask
    assert o["fill_prices"]["AAPL"] == pytest.approx(ask)
    s = b.summary("alice", acct["id"])
    assert s["positions"][0]["qty"] == 10
    assert s["cash"] == pytest.approx(100_000 - 10 * ask)
    assert [a["kind"] for a in b.activity("alice", acct["id"])][:1] == ["trade"]


def test_other_users_cannot_see_account(env):
    b, _, _ = env
    acct = b.create_account("alice", "Main")
    with pytest.raises(BrokerError):
        b.summary("mallory", acct["id"])
    with pytest.raises(BrokerError):
        b.place("mallory", acct["id"], OrderSpec([Leg("AAPL", Side.BUY, 1)]))


def test_limit_order_rests_then_cancels(env):
    b, _, provider = env
    acct = b.create_account("alice", "Main")
    px = provider.quote("MSFT").last
    o = b.place("alice", acct["id"], OrderSpec([Leg("MSFT", Side.BUY, 5)], OrderType.LIMIT, limit_price=round(px * 0.5, 2)))
    assert o["status"] == "open"
    assert b.process_open_orders() == 0
    assert b.cancel("alice", o["id"])["status"] == "cancelled"


def test_rejects_without_buying_power_and_cash_account_rules(env):
    b, _, _ = env
    acct = b.create_account("alice", "Small", "cash", 1_000)
    o = b.place("alice", acct["id"], OrderSpec([Leg("SPY", Side.BUY, 1000)]))
    assert o["status"] == "rejected" and "buying power" in o["reason"]
    o = b.place("alice", acct["id"], OrderSpec([Leg("SPY", Side.SELL, 1)]))
    assert o["status"] == "rejected" and "margin account" in o["reason"]
    o = b.place("alice", acct["id"], OrderSpec([Leg("/MESH27", Side.BUY, 1)]))
    assert o["status"] == "rejected" and "margin account" in o["reason"]


def test_orders_rest_when_closed_and_fill_at_open(env):
    b, clk, _ = env
    clk.at = datetime(2026, 12, 5, 12, 0, tzinfo=ET)  # Saturday
    acct = b.create_account("alice", "Main")
    o = b.place("alice", acct["id"], OrderSpec([Leg("AAPL", Side.BUY, 1)]))
    assert o["status"] == "open" and "closed" in o["message"]
    assert o["session_date"] == "2026-12-07"
    clk.at = datetime(2026, 12, 7, 9, 31, tzinfo=ET)
    assert b.process_open_orders() == 1


def test_option_spread_and_expiry(env):
    b, clk, provider = env
    acct = b.create_account("alice", "Options", "margin", 100_000)
    exp = date(2026, 12, 18)
    spot, chain = provider.chain("AAPL", exp)
    calls = sorted((r for r in chain if r.right == "C"), key=lambda r: r.strike)
    atm = min(calls, key=lambda r: abs(r.strike - spot))
    higher = next(r for r in calls if r.strike > atm.strike)
    spec = OrderSpec([Leg(atm.symbol, Side.BUY, 1), Leg(higher.symbol, Side.SELL, 1)], OrderType.MARKET)
    o = b.place("alice", acct["id"], spec)
    assert o["status"] == "filled", o
    assert o["net_price"] > 0  # debit spread
    s = b.summary("alice", acct["id"])
    assert len(s["positions"]) == 2
    # at expiry the long call is in or out of the money; either way both legs leave the book
    clk.at = datetime(2026, 12, 18, 16, 30, tzinfo=ET)
    provider._today = date(2026, 12, 18)
    out = b.end_of_day()
    assert "equities" in out
    s = b.summary("alice", acct["id"])
    assert all(p["asset_class"] != "option" for p in s["positions"])
    assert b.end_of_day() == {}  # idempotent
    assert b.snapshots("alice", acct["id"])[-1]["day"] == "2026-12-18"


def test_futures_settlement(env):
    b, clk, provider = env
    clk.at = datetime(2026, 12, 3, 20, 0, tzinfo=ET)  # Globex evening session
    acct = b.create_account("alice", "Futures", "margin", 100_000)
    o = b.place("alice", acct["id"], OrderSpec([Leg("/MESH27", Side.BUY, 2)]))
    assert o["status"] == "filled", o
    fill = o["fill_prices"]["/MESH27"]
    clk.at = datetime(2026, 12, 4, 17, 20, tzinfo=ET)
    provider._today = date(2026, 12, 4)  # the next day's price
    settle = provider.quote("/MESH27").mid
    out = b.end_of_day()
    assert "futures" in out
    variation = [a for a in b.activity("alice", acct["id"]) if a["kind"] == "variation"]
    assert len(variation) == 1
    assert variation[0]["cash"] == pytest.approx((settle - fill) * 2 * 5, abs=0.01)


# ------------------------------------------------- market-on-open / close (#3)
def _bar(provider, sym, day):
    return provider.bars(sym, day, day).loc[str(day)]


def test_opg_placed_after_close_fills_at_next_official_open(env):
    b, clk, provider = env
    acct = b.create_account("alice", "Overnight")
    assert b.place("alice", acct["id"], OrderSpec([Leg("QQQ", Side.BUY, 10)]))["status"] == "filled"
    clk.at = datetime(2026, 12, 3, 16, 10, tzinfo=ET)
    pv = b.preview("alice", acct["id"], OrderSpec([Leg("QQQ", Side.SELL, 10)], tif="opg"))
    assert pv["session_date"] == "2026-12-04" and pv["fill_price_source"].startswith("open")
    o = b.place("alice", acct["id"], OrderSpec([Leg("QQQ", Side.SELL, 10)], tif="opg"))
    assert o["status"] == "open" and o["session_date"] == "2026-12-04" and "official open" in o["message"]
    clk.at = datetime(2026, 12, 4, 9, 0, tzinfo=ET)  # pre-market: not due
    provider._today = date(2026, 12, 4)
    assert b.process_open_orders() == 0
    clk.at = datetime(2026, 12, 4, 9, 30, 20, tzinfo=ET)
    assert b.process_open_orders() == 1
    filled = b.orders("alice", acct["id"], "filled")[0]
    official_open = float(_bar(provider, "QQQ", date(2026, 12, 4))["open"])
    assert filled["fill_prices"]["QQQ"] == pytest.approx(official_open, abs=1e-4)
    assert filled["price_source"] == "open"
    assert provider.quote("QQQ").last != pytest.approx(official_open)  # not the quote


def test_opg_falls_back_to_last_quote_when_no_bar(env, monkeypatch):
    b, clk, provider = env
    acct = b.create_account("alice", "Main")
    clk.at = datetime(2026, 12, 3, 17, 0, tzinfo=ET)
    b.place("alice", acct["id"], OrderSpec([Leg("SPY", Side.BUY, 1)], tif="opg"))
    provider._today = date(2026, 12, 4)

    def no_bars(*a, **k):
        raise RuntimeError("no bar yet")

    monkeypatch.setattr(provider, "bars", no_bars)
    clk.at = datetime(2026, 12, 4, 9, 30, 30, tzinfo=ET)
    assert b.process_open_orders() == 0  # waits for the bar until 09:31
    clk.at = datetime(2026, 12, 4, 9, 31, tzinfo=ET)
    assert b.process_open_orders() == 1
    o = b.orders("alice", acct["id"], "filled")[0]
    assert o["price_source"] == "last" and o["fill_prices"]["SPY"] == pytest.approx(provider.quote("SPY").last)


def test_cls_fills_at_official_close_and_cutoff(env):
    b, clk, provider = env
    acct = b.create_account("alice", "Main")
    clk.at = datetime(2026, 12, 3, 15, 55, tzinfo=ET)
    with pytest.raises(BrokerError, match="too late"):
        b.place("alice", acct["id"], OrderSpec([Leg("QQQ", Side.BUY, 5)], tif="cls"))
    clk.at = datetime(2026, 12, 3, 11, 0, tzinfo=ET)
    o = b.place("alice", acct["id"], OrderSpec([Leg("QQQ", Side.BUY, 5)], tif="cls"))
    assert o["status"] == "open" and o["session_date"] == "2026-12-03"
    clk.at = datetime(2026, 12, 3, 15, 59, tzinfo=ET)
    assert b.process_open_orders() == 0
    clk.at = datetime(2026, 12, 3, 16, 5, tzinfo=ET)
    assert b.process_open_orders() == 1
    o = b.orders("alice", acct["id"], "filled")[0]
    assert o["price_source"] == "close"
    assert o["fill_prices"]["QQQ"] == pytest.approx(float(_bar(provider, "QQQ", date(2026, 12, 3))["close"]), abs=1e-4)


def test_regular_fill_records_bid_ask_source(env):
    b, _, _ = env
    acct = b.create_account("alice", "Main")
    o = b.place("alice", acct["id"], OrderSpec([Leg("AAPL", Side.BUY, 1)]))
    assert o["price_source"] == "bid_ask" and o["preview"]["legs"][0]["price_source"] == "ask"


# ------------------------------------------------------------ early close (#4)
def test_early_close_day_orders_expire_at_1315(env):
    b, clk, provider = env
    acct = b.create_account("alice", "Main")
    clk.at = datetime(2026, 12, 24, 12, 0, tzinfo=ET)
    provider._today = date(2026, 12, 24)
    px = provider.quote("MSFT").last
    o = b.place("alice", acct["id"], OrderSpec([Leg("MSFT", Side.BUY, 1)], OrderType.LIMIT, limit_price=round(px * 0.5, 2)))
    assert o["session_date"] == "2026-12-24"
    clk.at = datetime(2026, 12, 24, 14, 0, tzinfo=ET)  # NYSE closed at 13:00
    late = b.place("alice", acct["id"], OrderSpec([Leg("MSFT", Side.BUY, 1)]))
    assert late["status"] == "open" and late["session_date"] == "2026-12-28"
    assert b.process_open_orders() == 0  # no fills at the stale 13:00 price
    assert "equities" in b.end_of_day()
    assert b.orders("alice", acct["id"], "expired")[0]["id"] == o["id"]
    assert b.orders("alice", acct["id"], "open")[0]["id"] == late["id"]


def test_migrate_adds_price_source_to_existing_orders_table(tmp_path):
    from sqlalchemy import inspect, text
    engine = db.make_engine(f"sqlite:///{tmp_path}/old.db")
    db.migrate(engine)
    with engine.begin() as c:
        c.execute(text("alter table orders drop column price_source"))
    assert "price_source" not in {c["name"] for c in inspect(engine).get_columns("orders")}
    assert "added orders.price_source" in db.migrate(engine)
    assert "price_source" in {c["name"] for c in inspect(engine).get_columns("orders")}
    assert "added orders.price_source" not in db.migrate(engine)  # idempotent
