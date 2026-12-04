"""Instruments: stocks/ETFs, equity options (OCC symbols) and futures contracts.

Symbol formats accepted everywhere (MCP, dashboard, backtester):

- Stock or ETF: ``AAPL``, ``SPY``, ``BRK-B``.
- Option (OCC): ``AAPL260116C00150000`` (root, YYMMDD, C/P, strike x 1000, 8 digits).
  Spaces in the padded OCC form (``AAPL  260116C00150000``) are accepted too.
- Future: ``/ESH27`` (root, month code, 2-digit year) or ``/ES`` for the front month.
  ``/ES1`` is the continuous front-month series, for backtests only.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum


class AssetClass(StrEnum):
    EQUITY = "equity"
    OPTION = "option"
    FUTURE = "future"


class Right(StrEnum):
    CALL = "C"
    PUT = "P"


MONTH_CODES = "FGHJKMNQUVXZ"  # Jan..Dec

# Index options settle in cash at expiry; equity and ETF options deliver shares.
CASH_SETTLED_ROOTS = {"SPX", "SPXW", "XSP", "NDX", "NDXP", "RUT", "RUTW", "VIX", "VIXW", "DJX"}
# Yahoo quotes index options' underlyings under these symbols.
INDEX_UNDERLYING_QUOTE = {"SPX": "^SPX", "SPXW": "^SPX", "XSP": "^XSP", "NDX": "^NDX", "NDXP": "^NDX",
                          "RUT": "^RUT", "RUTW": "^RUT", "VIX": "^VIX", "VIXW": "^VIX", "DJX": "^DJI"}


@dataclass(frozen=True)
class FutureSpec:
    root: str
    name: str
    exchange: str
    multiplier: float  # dollars per 1.00 move in the quoted price
    tick: float
    months: str  # listed contract months (month codes)
    expiry_rule: str  # third_friday | prior_month_25th | third_last_business_day | last_business_day_prior
    initial_margin: float  # per contract, approximate exchange figure; paper only
    maintenance_margin: float
    yahoo: str  # Yahoo's continuous front-month symbol

    @property
    def tick_value(self) -> float:
        return self.tick * self.multiplier


# Margins are rounded approximations of exchange maintenance levels and are only
# used to simulate buying power. Real brokers change them often; edit freely.
FUTURES: dict[str, FutureSpec] = {s.root: s for s in [
    FutureSpec("ES", "E-mini S&P 500", "CME", 50, 0.25, "HMUZ", "third_friday", 14_000, 12_700, "ES=F"),
    FutureSpec("MES", "Micro E-mini S&P 500", "CME", 5, 0.25, "HMUZ", "third_friday", 1_400, 1_270, "MES=F"),
    FutureSpec("NQ", "E-mini Nasdaq-100", "CME", 20, 0.25, "HMUZ", "third_friday", 21_000, 19_000, "NQ=F"),
    FutureSpec("MNQ", "Micro E-mini Nasdaq-100", "CME", 2, 0.25, "HMUZ", "third_friday", 2_100, 1_900, "MNQ=F"),
    FutureSpec("YM", "E-mini Dow", "CBOT", 5, 1.0, "HMUZ", "third_friday", 10_500, 9_500, "YM=F"),
    FutureSpec("MYM", "Micro E-mini Dow", "CBOT", 0.5, 1.0, "HMUZ", "third_friday", 1_050, 950, "MYM=F"),
    FutureSpec("RTY", "E-mini Russell 2000", "CME", 50, 0.1, "HMUZ", "third_friday", 7_500, 6_800, "RTY=F"),
    FutureSpec("M2K", "Micro E-mini Russell 2000", "CME", 5, 0.1, "HMUZ", "third_friday", 750, 680, "M2K=F"),
    FutureSpec("CL", "Crude Oil (WTI)", "NYMEX", 1000, 0.01, "FGHJKMNQUVXZ", "prior_month_25th", 6_500, 5_900, "CL=F"),
    FutureSpec("MCL", "Micro WTI Crude Oil", "NYMEX", 100, 0.01, "FGHJKMNQUVXZ", "prior_month_25th", 650, 590, "MCL=F"),
    FutureSpec("NG", "Henry Hub Natural Gas", "NYMEX", 10_000, 0.001, "FGHJKMNQUVXZ", "prior_month_25th", 4_500, 4_100, "NG=F"),
    FutureSpec("GC", "Gold", "COMEX", 100, 0.1, "GJMQVZ", "third_last_business_day", 17_000, 15_500, "GC=F"),
    FutureSpec("MGC", "Micro Gold", "COMEX", 10, 0.1, "GJMQVZ", "third_last_business_day", 1_700, 1_550, "MGC=F"),
    FutureSpec("SI", "Silver", "COMEX", 5000, 0.005, "HKNUZ", "third_last_business_day", 19_000, 17_000, "SI=F"),
    FutureSpec("ZN", "10-Year T-Note", "CBOT", 1000, 1 / 64, "HMUZ", "last_business_day_prior", 2_400, 2_200, "ZN=F"),
    FutureSpec("ZB", "U.S. Treasury Bond", "CBOT", 1000, 1 / 32, "HMUZ", "last_business_day_prior", 4_600, 4_200, "ZB=F"),
    FutureSpec("6E", "Euro FX", "CME", 125_000, 0.00005, "HMUZ", "third_friday", 2_900, 2_600, "6E=F"),
    FutureSpec("BTC", "Bitcoin", "CME", 5, 5.0, "FGHJKMNQUVXZ", "last_friday", 110_000, 100_000, "BTC=F"),
]}


@dataclass(frozen=True)
class Instrument:
    symbol: str  # canonical symbol
    asset_class: AssetClass
    multiplier: float
    underlying: str | None = None  # option: underlying stock; future: root
    expiry: date | None = None
    strike: float | None = None
    right: Right | None = None

    @property
    def is_option(self) -> bool:
        return self.asset_class is AssetClass.OPTION

    @property
    def is_future(self) -> bool:
        return self.asset_class is AssetClass.FUTURE

    @property
    def cash_settled(self) -> bool:
        if self.is_future:
            return True  # paper trading never takes delivery
        return self.is_option and (self.underlying or "") in CASH_SETTLED_ROOTS

    @property
    def future_spec(self) -> FutureSpec | None:
        return FUTURES.get(self.underlying or "") if self.is_future else None

    def intrinsic(self, underlying_price: float) -> float:
        if not self.is_option or self.strike is None:
            return 0.0
        if self.right is Right.CALL:
            return max(0.0, underlying_price - self.strike)
        return max(0.0, self.strike - underlying_price)

    def describe(self) -> str:
        if self.is_option:
            kind = "call" if self.right is Right.CALL else "put"
            return f"{self.underlying} {self.expiry:%Y-%m-%d} {self.strike:g} {kind}"
        if self.is_future:
            spec = self.future_spec
            return f"{spec.name if spec else self.underlying} {self.expiry:%b %Y}" if self.expiry else self.symbol
        return self.symbol


class SymbolError(ValueError):
    pass


_OCC = re.compile(r"^([A-Z]{1,6})\s*(\d{6})([CP])(\d{8})$")
_FUT = re.compile(r"^/([A-Z0-9]{1,4}?)([FGHJKMNQUVXZ])(\d{2})$")
_EQ = re.compile(r"^\^?[A-Z][A-Z0-9.\-]{0,9}$")


def occ_symbol(underlying: str, expiry: date, right: Right | str, strike: float) -> str:
    right = Right(right)
    return f"{underlying.upper()}{expiry:%y%m%d}{right.value}{round(strike * 1000):08d}"


def future_symbol(root: str, expiry_month: int, year: int) -> str:
    return f"/{root}{MONTH_CODES[expiry_month - 1]}{year % 100:02d}"


def parse(symbol: str, today: date | None = None) -> Instrument:
    """Parse a user-supplied symbol into an Instrument (raises SymbolError)."""
    s = symbol.strip().upper()
    if not s:
        raise SymbolError("empty symbol")
    if s.startswith("/"):
        return _parse_future(s, today or date.today())
    m = _OCC.match(s)
    if m:
        root, ymd, right, strike = m.groups()
        expiry = date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:]))
        k = int(strike) / 1000
        return Instrument(occ_symbol(root, expiry, right, k), AssetClass.OPTION, 100.0, root, expiry, k, Right(right))
    if _EQ.match(s):
        return Instrument(s, AssetClass.EQUITY, 1.0)
    raise SymbolError(f"unrecognised symbol {symbol!r}: use AAPL, AAPL260116C00150000 or /ESH27")


def _parse_future(s: str, today: date) -> Instrument:
    root = s[1:]
    if root.endswith("1") and root[:-1] in FUTURES:
        # Continuous front-month series (backtests): never expires, rolls implicitly.
        spec = FUTURES[root[:-1]]
        return Instrument(s, AssetClass.FUTURE, spec.multiplier, spec.root, None)
    if root in FUTURES:  # front month
        spec = FUTURES[root]
        expiry = front_expiry(spec, today)
        return Instrument(future_symbol(root, *_contract_month(spec, expiry)), AssetClass.FUTURE,
                          spec.multiplier, root, expiry)
    m = _FUT.match(s)
    if not m or m.group(1) not in FUTURES:
        known = ", ".join(sorted(FUTURES))
        raise SymbolError(f"unknown future {s!r}: use /<root><month code><yy> or /<root>; roots: {known}")
    root, code, yy = m.groups()
    spec = FUTURES[root]
    if code not in spec.months:
        raise SymbolError(f"{root} lists months {spec.months}, not {code}")
    month = MONTH_CODES.index(code) + 1
    year = 2000 + int(yy)
    return Instrument(s, AssetClass.FUTURE, spec.multiplier, root, contract_expiry(spec, year, month))


def _contract_month(spec: FutureSpec, expiry: date) -> tuple[int, int]:
    # Energy contracts expire in the month before their contract month.
    if spec.expiry_rule == "prior_month_25th":
        nxt = (expiry.replace(day=1) + timedelta(days=32)).replace(day=1)
        return nxt.month, nxt.year
    if spec.expiry_rule == "last_business_day_prior":
        # ZN/ZB: last trading day ~7 business days before the contract month's end;
        # we model it as the last business day of the month before, so the month after expiry is the contract.
        nxt = (expiry.replace(day=1) + timedelta(days=32)).replace(day=1)
        return nxt.month, nxt.year
    return expiry.month, expiry.year


def _business_days_back(d: date, n: int) -> date:
    while n > 0:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def contract_expiry(spec: FutureSpec, year: int, month: int) -> date:
    """Approximate last trading day for a contract month (holidays ignored)."""
    if spec.expiry_rule == "third_friday":
        return third_friday(year, month)
    if spec.expiry_rule == "last_friday":
        last = date(year, month, calendar.monthrange(year, month)[1])
        return last - timedelta(days=(last.weekday() - 4) % 7)
    if spec.expiry_rule == "prior_month_25th":
        prev = date(year, month, 1) - timedelta(days=1)
        d = prev.replace(day=25)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return _business_days_back(d, 3)
    if spec.expiry_rule == "third_last_business_day":
        last = date(year, month, calendar.monthrange(year, month)[1]) + timedelta(days=1)
        return _business_days_back(last, 3)
    if spec.expiry_rule == "last_business_day_prior":
        last = date(year, month, 1)
        return _business_days_back(last, 1)
    raise ValueError(spec.expiry_rule)


def listed_contracts(spec: FutureSpec, today: date, count: int = 4) -> list[Instrument]:
    out: list[Instrument] = []
    year, month = today.year, today.month
    # Look a little back so prior-month expiries (energy) are covered.
    month -= 1
    if month == 0:
        year, month = year - 1, 12
    while len(out) < count:
        if MONTH_CODES[month - 1] in spec.months:
            exp = contract_expiry(spec, year, month)
            if exp >= today:
                out.append(Instrument(future_symbol(spec.root, month, year), AssetClass.FUTURE,
                                      spec.multiplier, spec.root, exp))
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return out


def front_expiry(spec: FutureSpec, today: date) -> date:
    return listed_contracts(spec, today, 1)[0].expiry  # type: ignore[return-value]


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)
    return first_friday + timedelta(days=14)
