"""YahooProvider quotes with a mocked yfinance: stock/ETF/futures bid/ask (issue #5)."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from papertrade.marketdata import YahooProvider

ROWS = {
    "MSFT": {"symbol": "MSFT", "regularMarketPrice": 412.30, "bid": 412.25, "ask": 412.35, "bidSize": 3, "askSize": 4,
             "regularMarketTime": 1796656800},
    "NVDA": {"symbol": "NVDA", "regularMarketPrice": 181.02, "bid": 181.0, "ask": 181.04, "bidSize": 12, "askSize": 9,
             "regularMarketTime": 1796656801},
    "QQQ": {"symbol": "QQQ", "regularMarketPrice": 600.0, "bid": 0, "ask": 0, "regularMarketTime": 1796656802},
    # seen in production on 2026-12-07: a stale bid/ask 11% above the last trade, and a 2%-wide one
    "QQQX": {"symbol": "QQQX", "regularMarketPrice": 645.33, "bid": 717.24, "ask": 717.49, "bidSize": 1, "askSize": 1},
    "NVDX": {"symbol": "NVDX", "regularMarketPrice": 132.39, "bid": 130.0, "ask": 132.67, "bidSize": 1, "askSize": 4},
}


class FakeTicker:
    def __init__(self, sym):
        self.sym = sym
        self.fast_info = {"lastPrice": 99.5}
        self.options = ("2026-12-18",)

    def option_chain(self, expiry):
        cols = ["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"]
        df = pd.DataFrame([[410.0, 9.0, 9.4, 9.2, 10, 100, 0.25]], columns=cols)
        # the chain's underlying block has its own (different) bid/ask: it must not leak into get_quotes
        return SimpleNamespace(calls=df, puts=df, underlying={"regularMarketPrice": 413.0, "bid": 1.0, "ask": 999.0})


@pytest.fixture
def yahoo(monkeypatch):
    p = YahooProvider()
    calls = []

    def fetch(keys):
        calls.append(list(keys))
        return {k: ROWS[k] for k in keys if k in ROWS}

    monkeypatch.setattr(p, "_fetch_quotes", fetch)
    monkeypatch.setattr(p, "_yf", SimpleNamespace(Ticker=FakeTicker))
    p.calls = calls
    return p


def test_stock_quotes_carry_bid_ask_in_one_batch(yahoo):
    qs = yahoo.quotes(["MSFT", "NVDA"])
    for sym in ("MSFT", "NVDA"):
        q = qs[sym]
        assert q.bid is not None and q.ask is not None and q.bid < q.ask
        assert q.has_bid_ask
    assert qs["MSFT"].bid_size == 3 and qs["MSFT"].ask_size == 4
    assert qs["MSFT"].ts == 1796656800  # Yahoo's quote time, not the fetch time
    assert yahoo.calls == [["MSFT", "NVDA"]]  # one request for both
    yahoo.quotes(["MSFT"])
    assert len(yahoo.calls) == 1  # served from the 15 s cache


def test_option_chain_does_not_change_stock_quote(yahoo):
    before = yahoo.quote("MSFT")
    yahoo.chain("MSFT", date(2026, 12, 18))
    after = yahoo.quote("MSFT")
    assert (after.bid, after.ask, after.last) == (before.bid, before.ask, before.last) == (412.25, 412.35, 412.30)
    fresh = YahooProvider()
    fresh._fetch_quotes, fresh._yf = yahoo._fetch_quotes, yahoo._yf
    fresh.chain("MSFT", date(2026, 12, 18))  # chain first, on an empty cache
    q = fresh.quote("MSFT")
    assert (q.bid, q.ask) == (412.25, 412.35)


def test_zero_bid_ask_is_none_and_feed_failure_falls_back_to_last(yahoo, monkeypatch):
    q = yahoo.quote("QQQ")
    assert q.bid is None and q.ask is None and q.last == 600.0 and not q.has_bid_ask

    def down(keys):
        raise RuntimeError("yahoo is down")

    monkeypatch.setattr(yahoo, "_fetch_quotes", down)
    q = yahoo.quote("IWM")
    assert q.last == 99.5 and q.bid is None and "last only" in q.source


def test_futures_quote_uses_the_continuous_series(yahoo, monkeypatch):
    ROWS["ES=F"] = {"symbol": "ES=F", "regularMarketPrice": 6800.0, "bid": 6799.75, "ask": 6800.25}
    try:
        q = yahoo.quote("/ESH27")
        assert q.symbol == "/ESH27" and (q.bid, q.ask) == (6799.75, 6800.25)
    finally:
        del ROWS["ES=F"]


def test_synthetic_quotes_are_two_sided_at_any_time(monkeypatch):
    from datetime import datetime

    from papertrade import marketdata
    from papertrade.clock import ET
    from papertrade.marketdata import SyntheticProvider
    p = SyntheticProvider()
    for minute in range(0, 24 * 60, 7):  # the intraday wiggle moves prices through rounding edges
        monkeypatch.setattr(marketdata, "now_et", lambda m=minute: datetime(2026, 12, 7, m // 60, m % 60, tzinfo=ET))
        for sym in ("NVDA", "MSFT", "F", "SPY"):
            q = p.quote(sym)
            assert q.bid < q.ask, (minute, sym, q)


def test_yahoo_stock_bid_ask_is_indicative_and_never_priced_from(yahoo):
    from papertrade.core import Side
    stale = yahoo.quote("QQQX")
    assert stale.bid is None and stale.ask is None and stale.last == 645.33  # dropped: last 11% outside
    wide = yahoo.quote("NVDX")
    assert (wide.bid, wide.ask) == (130.0, 132.67) and wide.indicative and wide.has_bid_ask
    assert wide.mid == 132.39  # valuation uses the last price
    assert wide.natural(Side.BUY) == pytest.approx(132.39 * 1.0002)  # fills: last + 2 bps, not the ask
    assert wide.natural(Side.SELL) == pytest.approx(132.39 * 0.9998)
    assert wide.natural_source(Side.BUY) == "last"
    opt = yahoo.quote(yahoo.chain("MSFT", date(2026, 12, 18))[1][0].symbol)
    assert not opt.indicative and opt.natural(Side.BUY) == 9.4  # option fills still take the ask
