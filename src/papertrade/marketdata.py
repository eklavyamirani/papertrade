"""Market data providers.

- ``YahooProvider``: free, unofficial Yahoo Finance data via yfinance. Quotes are
  delayed (about 15 minutes for US equities). Stock, ETF and futures quotes (bid, ask,
  sizes, last, quote time) come from Yahoo's batch quote endpoint (``/v7/finance/quote``,
  the one ``Ticker.info`` uses); if it fails, from ``fast_info`` (last price only, bid/ask
  None). Option chains carry bid/ask during
  market hours (zero outside them, so fills fall back to the last price), and futures
  are quoted from Yahoo's continuous front-month series (``ES=F``): every listed month
  of a root is priced from the front month. Good for learning; not for real money.
- ``SyntheticProvider``: deterministic random-walk prices with Black-Scholes option
  chains. Used by tests, previews and offline development (``MARKET_DATA=synthetic``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import instruments as ins
from .clock import ET, now_et
from .core import Quote
from .instruments import AssetClass, Instrument, Right
from .pricing import bs_greeks, implied_vol, year_fraction

log = logging.getLogger(__name__)

RISK_FREE = 0.04
BID_ASK_TOLERANCE = 0.01  # drop a Yahoo bid/ask that the last price is more than 1% outside


@dataclass
class OptionRow:
    symbol: str
    underlying: str
    expiry: date
    strike: float
    right: str
    bid: float | None
    ask: float | None
    last: float | None
    volume: int
    open_interest: int
    iv: float | None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["expiry"] = self.expiry.isoformat()
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    def quote(self) -> Quote:
        return Quote(self.symbol, self.bid or None, self.ask or None, self.last, time.time(), "chain")


class MarketDataError(RuntimeError):
    pass


class Provider(ABC):
    name = "base"

    @abstractmethod
    def quote(self, symbol: str) -> Quote: ...

    @abstractmethod
    def bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Daily OHLCV, index = date (naive), columns open/high/low/close/volume.
        Prices are split- and dividend-adjusted."""

    @abstractmethod
    def expirations(self, underlying: str) -> list[date]: ...

    @abstractmethod
    def chain(self, underlying: str, expiry: date) -> tuple[float | None, list[OptionRow]]:
        """(underlying price, contracts) for one expiration."""

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        out: dict[str, Quote] = {}
        for s in symbols:
            try:
                out[s] = self.quote(s)
            except Exception as e:  # noqa: BLE001 - one bad symbol must not block the rest
                log.warning("quote %s failed: %s", s, e)
        return out

    def with_greeks(self, und_px: float | None, rows: list[OptionRow], today: date | None = None) -> list[OptionRow]:
        today = today or now_et().date()
        if not und_px:
            return rows
        for r in rows:
            t = year_fraction((r.expiry - today).days + 0.7)  # until the close on expiry day
            price = r.last if not (r.bid and r.ask) else (r.bid + r.ask) / 2
            iv = r.iv if r.iv and 0.01 < r.iv < 5 else (implied_vol(price, und_px, r.strike, t, r.right == "C", RISK_FREE)
                                                       if price else None)
            if iv:
                r.iv = iv
                g = bs_greeks(und_px, r.strike, t, iv, r.right == "C", RISK_FREE)
                r.delta, r.gamma, r.theta, r.vega = g.delta, g.gamma, g.theta, g.vega
        return rows


def _num(x) -> float | None:
    """A finite positive number, else None (Yahoo sends 0 for "no bid/ask")."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _quote_symbol(inst: Instrument) -> str:
    if inst.is_future:
        return inst.future_spec.yahoo  # type: ignore[union-attr]
    return inst.symbol


class _TTLCache:
    def __init__(self, ttl: float, maxsize: int = 2048):
        self.ttl, self.maxsize = ttl, maxsize
        self._d: dict = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            hit = self._d.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
        return None

    def put(self, key, value):
        with self._lock:
            if len(self._d) >= self.maxsize:
                for k in sorted(self._d, key=lambda k: self._d[k][0])[: self.maxsize // 4]:
                    del self._d[k]
            self._d[key] = (time.time(), value)


class YahooProvider(Provider):
    name = "yahoo"

    def __init__(self, quote_ttl: float = 15.0, chain_ttl: float = 30.0):
        import yfinance as yf  # imported lazily: heavy, and tests use the synthetic provider

        self._yf = yf
        self._quotes = _TTLCache(quote_ttl)
        self._chains = _TTLCache(chain_ttl, 256)
        self._exps = _TTLCache(3600, 512)
        self._bars = _TTLCache(6 * 3600, 256)
        self._recent_bars = _TTLCache(60, 256)  # ranges that reach today: today's bar is still forming
        self._batch_down_until = 0.0  # after a failed batch request, use fast_info for a minute

    def quote(self, symbol: str) -> Quote:
        q = self.quotes([symbol]).get(ins.parse(symbol).symbol)
        if q is None:
            raise MarketDataError(f"no price for {symbol}")
        return q

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        """Options come from their chain; everything else from one batch request (the only
        path that writes the stock/futures quote cache, so results never depend on whether a
        chain was fetched first)."""
        out: dict[str, Quote] = {}
        wanted: dict[str, list[str]] = {}  # yahoo symbol -> our symbols
        for s in symbols:
            try:
                inst = ins.parse(s)
                if inst.is_option:
                    out[inst.symbol] = self._option_quote(inst)
                    continue
            except Exception as e:  # noqa: BLE001 - one bad symbol must not block the rest
                log.warning("quote %s failed: %s", s, e)
                continue
            key = _quote_symbol(inst)
            hit = self._quotes.get(key)
            if hit:
                out[inst.symbol] = replace(hit, symbol=inst.symbol)
            else:
                wanted.setdefault(key, []).append(inst.symbol)
        keys = list(wanted)
        rows: dict[str, dict] = {}
        for i in range(0, len(keys), 50) if time.time() >= self._batch_down_until else ():
            try:
                rows.update(self._fetch_quotes(keys[i:i + 50]))
            except Exception as e:  # noqa: BLE001 - fall back to fast_info below
                log.warning("batch quote %s failed (fast_info for 60 s): %s", ",".join(keys[i:i + 50]), e)
                self._batch_down_until = time.time() + 60
                break
        for key, ours in wanted.items():
            q = self._from_row(key, rows.get(key)) or self._from_fast_info(key)
            if q is None:
                log.warning("quote %s failed: no price", key)
                continue
            self._quotes.put(key, q)
            for sym in ours:
                out[sym] = replace(q, symbol=sym)
        return out

    def _fetch_quotes(self, keys: list[str]) -> dict[str, dict]:
        """Yahoo's batch quote endpoint, through yfinance's session (cookie and crumb)."""
        from yfinance.const import _QUERY1_URL_
        from yfinance.data import YfData

        data = YfData().get_raw_json(f"{_QUERY1_URL_}/v7/finance/quote",
                                     params={"symbols": ",".join(keys), "formatted": "false"})
        result = ((data or {}).get("quoteResponse") or {}).get("result") or []
        return {r["symbol"]: r for r in result if r.get("symbol")}

    @staticmethod
    def _from_row(key: str, r: dict | None) -> Quote | None:
        if not r:
            return None
        last = _num(r.get("regularMarketPrice"))
        if last is None:
            return None
        bid, ask = _num(r.get("bid")), _num(r.get("ask"))
        if bid is None or ask is None or ask < bid:
            bid = ask = None
        elif not bid * (1 - BID_ASK_TOLERANCE) <= last <= ask * (1 + BID_ASK_TOLERANCE):
            bid = ask = None  # inconsistent with the last trade (seen live: QQQ last 645, bid/ask 717)
        ts = _num(r.get("regularMarketTime")) or time.time()
        return Quote(key, bid, ask, last, ts, "yahoo (delayed; bid/ask indicative)",
                     _num(r.get("bidSize")) if bid else None, _num(r.get("askSize")) if ask else None,
                     indicative=True)

    def _from_fast_info(self, key: str) -> Quote | None:
        try:
            last = _num(self._yf.Ticker(key).fast_info["lastPrice"])
        except Exception as e:  # noqa: BLE001
            log.warning("fast_info %s failed: %s", key, e)
            return None
        if last is None:
            return None
        return Quote(key, None, None, last, time.time(), "yahoo (delayed, last only)")

    def _option_quote(self, inst: Instrument) -> Quote:
        und_px, rows = self.chain(inst.underlying or "", inst.expiry)  # type: ignore[arg-type]
        for r in rows:
            if r.symbol == inst.symbol:
                return r.quote()
        raise MarketDataError(f"{inst.symbol} is not listed ({inst.describe()})")

    def bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        inst = ins.parse(symbol)
        key = (_quote_symbol(inst), start, end)
        cache = self._recent_bars if end >= now_et().date() else self._bars
        hit = cache.get(key)
        if hit is not None:
            return hit
        df = self._yf.Ticker(key[0]).history(start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                                              interval="1d", auto_adjust=True)
        if df is None or df.empty:
            raise MarketDataError(f"no history for {symbol} between {start} and {end}")
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
        cache.put(key, df)
        return df

    def _ticker_for_options(self, underlying: str) -> str:
        return ins.INDEX_UNDERLYING_QUOTE.get(underlying, underlying)

    def expirations(self, underlying: str) -> list[date]:
        und = underlying.upper()
        hit = self._exps.get(und)
        if hit is not None:
            return hit
        exps = [date.fromisoformat(x) for x in self._yf.Ticker(self._ticker_for_options(und)).options]
        if not exps:
            raise MarketDataError(f"no listed options for {und}")
        self._exps.put(und, exps)
        return exps

    def chain(self, underlying: str, expiry: date) -> tuple[float | None, list[OptionRow]]:
        und = underlying.upper()
        key = (und, expiry)
        hit = self._chains.get(key)
        if hit is not None:
            return hit
        oc = self._yf.Ticker(self._ticker_for_options(und)).option_chain(expiry.isoformat())
        meta = getattr(oc, "underlying", None) or {}
        und_px = meta.get("regularMarketPrice")
        rows: list[OptionRow] = []
        for right, df in (("C", oc.calls), ("P", oc.puts)):
            for rec in df.to_dict("records"):
                k = float(rec["strike"])
                sym = ins.occ_symbol(und, expiry, right, k)

                def f(x):
                    try:
                        v = float(x)
                    except (TypeError, ValueError):
                        return None
                    return v if math.isfinite(v) else None

                rows.append(OptionRow(sym, und, expiry, k, right, f(rec.get("bid")) or None, f(rec.get("ask")) or None,
                                      f(rec.get("lastPrice")), int(f(rec.get("volume")) or 0),
                                      int(f(rec.get("openInterest")) or 0), f(rec.get("impliedVolatility"))))
        und_px = float(und_px) if und_px else None
        result = (und_px, self.with_greeks(und_px, rows))
        self._chains.put(key, result)
        return result


class SyntheticProvider(Provider):
    """Deterministic prices: a seeded geometric random walk per symbol, plus a slow
    intraday wiggle so open orders can fill during tests and demos."""

    name = "synthetic"
    EPOCH = date(2015, 1, 2)

    def __init__(self, today: date | None = None):
        self._today = today

    def today(self) -> date:
        return self._today or now_et().date()

    @staticmethod
    def _seed(symbol: str) -> int:
        return int(hashlib.sha256(symbol.encode()).hexdigest()[:8], 16)

    def _series(self, root: str, end: date) -> pd.Series:
        seed = self._seed(root)
        rng = np.random.default_rng(seed)
        days = pd.bdate_range(self.EPOCH, end)
        start_px = 20 + seed % 480
        vol = 0.15 + (seed % 30) / 100
        drift = 0.06
        dt = 1 / 252
        rets = rng.normal((drift - 0.5 * vol * vol) * dt, vol * math.sqrt(dt), len(days))
        return pd.Series(start_px * np.exp(np.cumsum(rets)), index=days)

    def _root(self, inst: Instrument) -> tuple[str, float]:
        if inst.is_future:
            spec = inst.future_spec
            scale = {"ES": 15, "MES": 15, "NQ": 50, "MNQ": 50, "YM": 100, "MYM": 100}.get(spec.root, 1)  # type: ignore[union-attr]
            return spec.yahoo, scale  # type: ignore[union-attr]
        return inst.symbol, 1.0

    def bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        inst = ins.parse(symbol)
        if inst.is_option:
            raise MarketDataError("no option history; backtests price options with Black-Scholes")
        root, scale = self._root(inst)
        # Build the whole series from EPOCH, then slice: a day's bar must not depend on the range asked for.
        s = self._series(root, self.today()) * scale
        rng = np.random.default_rng(self._seed(root) + 1)
        noise = np.abs(rng.normal(0, 0.006, (len(s), 2)))
        close = s.values
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.002, len(s)))
        high = np.maximum(open_, close) * (1 + noise[:, 0])
        low = np.minimum(open_, close) * (1 - noise[:, 1])
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                           "volume": rng.integers(1e5, 5e6, len(s))}, index=s.index)
        df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        if df.empty:
            raise MarketDataError(f"no history for {symbol}")
        return df

    def _spot(self, inst: Instrument) -> float:
        root, scale = self._root(inst)
        base = float(self._series(root, self.today()).iloc[-1]) * scale
        minutes = now_et().hour * 60 + now_et().minute if self._today is None else 0
        return round(base * (1 + 0.004 * math.sin(minutes / 37.0 + self._seed(root) % 7)), 2)

    def quote(self, symbol: str) -> Quote:
        inst = ins.parse(symbol)
        if inst.is_option:
            _, rows = self.chain(inst.underlying or "", inst.expiry)  # type: ignore[arg-type]
            for r in rows:
                if r.symbol == inst.symbol:
                    return r.quote()
            # off-grid strike: price it directly
            und = self._spot(ins.parse(inst.underlying or ""))
            t = year_fraction((inst.expiry - self.today()).days + 0.7)  # type: ignore[operator]
            px = bs_greeks(und, inst.strike or 0, t, self._vol(inst.underlying or ""), inst.right is Right.CALL).price
            return Quote(inst.symbol, round(px * 0.98, 2), round(px * 1.02 + 0.01, 2), round(px, 2), time.time(), "synthetic")
        last = self._spot(inst)
        spread = max(0.01, round(last * 0.0002, 2))
        bid = round(last - spread / 2, 2)
        return Quote(inst.symbol, bid, round(bid + spread, 2), last, time.time(), "synthetic")  # ask > bid always

    def _vol(self, underlying: str) -> float:
        return 0.15 + (self._seed(underlying) % 30) / 100

    def expirations(self, underlying: str) -> list[date]:
        today = self.today()
        fridays = []
        d = today + timedelta(days=(4 - today.weekday()) % 7)
        while len(fridays) < 6:
            fridays.append(d)
            d += timedelta(days=7)
        monthlies = []
        y, m = today.year, today.month
        while len(monthlies) < 6:
            tf = ins.third_friday(y, m)
            if tf > fridays[-1]:
                monthlies.append(tf)
            m += 1
            if m == 13:
                y, m = y + 1, 1
        return sorted(set(fridays + monthlies))

    def chain(self, underlying: str, expiry: date) -> tuple[float | None, list[OptionRow]]:
        und = underlying.upper()
        spot = self._spot(ins.parse(und))
        vol = self._vol(und)
        t = year_fraction((expiry - self.today()).days + 0.7)
        step = 1 if spot < 50 else 2.5 if spot < 150 else 5 if spot < 500 else 10
        center = round(spot / step) * step
        rows = []
        for i in range(-12, 13):
            k = round(center + i * step, 2)
            if k <= 0:
                continue
            skew = vol * (1 + 0.6 * max(0.0, (spot - k) / spot))
            for right in ("C", "P"):
                g = bs_greeks(spot, k, t, skew, right == "C", RISK_FREE)
                px = max(g.price, 0.01)
                half = max(0.01, round(px * 0.02, 2))
                rows.append(OptionRow(ins.occ_symbol(und, expiry, right, k), und, expiry, k, right,
                                      round(max(px - half, 0.01), 2), round(px + half, 2), round(px, 2),
                                      100, 1000, skew, g.delta, g.gamma, g.theta, g.vega))
        return spot, rows


def make_provider(name: str) -> Provider:
    if name == "synthetic":
        return SyntheticProvider()
    if name == "yahoo":
        return YahooProvider()
    raise ValueError(f"unknown market data provider {name!r}")


def today_et() -> date:
    return datetime.now(tz=ET).date()
