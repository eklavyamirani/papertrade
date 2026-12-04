"""US market calendar: NYSE regular sessions (stocks, ETFs, equity options) and the CME
Globex week (futures). Holidays follow NYSE rules (observed dates); CME holiday
schedules differ slightly and are approximated by the same list."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

EQUITY_OPEN = time(9, 30)
EQUITY_CLOSE = time(16, 0)
FUTURES_SETTLE = time(17, 0)  # Globex daily halt 17:00-18:00 ET


def now_et() -> datetime:
    return datetime.now(tz=ET)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=64)
def nyse_holidays(year: int) -> frozenset[date]:
    days = {
        _nth_weekday(year, 1, 0, 3),  # MLK
        _nth_weekday(year, 2, 0, 3),  # Presidents
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial
        _nth_weekday(year, 9, 0, 1),  # Labor
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 7, 4)),
        _observed(date(year, 12, 25)),
    }
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))
    ny = date(year, 1, 1)
    if ny.weekday() != 5:  # NYSE does not observe New Year's on the prior Friday
        days.add(_observed(ny))
    return frozenset(days)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def previous_trading_day(d: date) -> date:
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def next_trading_day(d: date) -> date:
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def equity_session_open(at: datetime | None = None) -> bool:
    at = (at or now_et()).astimezone(ET)
    return is_trading_day(at.date()) and EQUITY_OPEN <= at.time() < EQUITY_CLOSE


def futures_session_open(at: datetime | None = None) -> bool:
    """CME Globex: Sunday 18:00 to Friday 17:00 ET, halted 17:00-18:00 daily and on holidays."""
    at = (at or now_et()).astimezone(ET)
    wd, t = at.weekday(), at.time()
    if wd == 5:
        return False
    if wd == 6:
        return t >= time(18, 0) and is_trading_day(at.date() + timedelta(days=1))
    if FUTURES_SETTLE <= t < time(18, 0):
        return False
    if wd == 4 and t >= FUTURES_SETTLE:
        return False
    if t >= time(18, 0):  # evening session belongs to the next trading day
        return is_trading_day(next_trading_day(at.date())) and wd != 4
    return is_trading_day(at.date())


def session_date(at: datetime | None = None) -> date:
    """The trading date whose close is next (or just happened today)."""
    at = (at or now_et()).astimezone(ET)
    d = at.date()
    return d if is_trading_day(d) else next_trading_day(d)
