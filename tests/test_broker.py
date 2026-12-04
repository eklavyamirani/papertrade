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
