"""US market calendar: NYSE regular sessions (stocks, ETFs, equity options) and the CME
Globex week (futures). Holidays follow NYSE rules (observed dates); CME holiday
schedules differ slightly and are approximated by the same list.

NYSE early closes (13:00 ET): the day after Thanksgiving, July 3 when July 4 falls on
a Tuesday to Friday, and December 24 when it is a weekday and not itself the observed
Christmas holiday. Futures keep their normal Globex hours on those days (CME's own
early halts are not modelled)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

EQUITY_OPEN = time(9, 30)
EQUITY_CLOSE = time(16, 0)
EQUITY_EARLY_CLOSE = time(13, 0)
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


@lru_cache(maxsize=64)
def nyse_early_closes(year: int) -> frozenset[date]:
    """Trading days on which NYSE closes at 13:00 ET."""
    days = {_nth_weekday(year, 11, 3, 4) + timedelta(days=1)}  # day after Thanksgiving
    jul3 = date(year, 7, 3)
    if jul3.weekday() < 4:  # July 4 on Tuesday-Friday; a Friday July 3 is the observed holiday
        days.add(jul3)
    dec24 = date(year, 12, 24)
    if dec24.weekday() < 5 and dec24 not in nyse_holidays(year):
        days.add(dec24)
    return frozenset(d for d in days if is_trading_day(d))


def is_early_close(d: date) -> bool:
    return d in nyse_early_closes(d.year)


def equity_close(d: date) -> time:
    """The regular session's closing time on trading day ``d``."""
    return EQUITY_EARLY_CLOSE if is_early_close(d) else EQUITY_CLOSE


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
    d = at.date()
    return is_trading_day(d) and EQUITY_OPEN <= at.time() < equity_close(d)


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


def equity_session_date(at: datetime) -> date:
    """The NYSE session an order placed at ``at`` belongs to: today's until its close,
    then the next trading day's."""
    at = at.astimezone(ET)
    d = at.date()
    if is_trading_day(d) and at.time() < equity_close(d):
        return d
    return next_trading_day(d)


def futures_session_date(at: datetime) -> date:
    """The Globex trading day at ``at``: it rolls to the next day at 18:00 ET."""
    at = at.astimezone(ET)
    d = at.date() + (timedelta(days=1) if at.time() >= time(18, 0) else timedelta(0))
    return d if is_trading_day(d) else next_trading_day(d)


def equity_open_at(d: date) -> datetime:
    return datetime.combine(d, EQUITY_OPEN, ET)


def equity_close_at(d: date) -> datetime:
    return datetime.combine(d, equity_close(d), ET)


# Every time of day at which either session can open or close (or a date roll changes
# is_trading_day): the open/closed state is constant between consecutive boundaries.
_BOUNDARIES = (time(0, 0), EQUITY_OPEN, EQUITY_EARLY_CLOSE, EQUITY_CLOSE, FUTURES_SETTLE, time(18, 0))


def _next_change(is_open, at: datetime, want: bool) -> datetime:
    for n in range(0, 16):
        day = at.date() + timedelta(days=n)
        for t in _BOUNDARIES:
            c = datetime.combine(day, t, ET)
            if c > at and is_open(c) == want:
                return c
    raise RuntimeError("no session change within 15 days")  # pragma: no cover - calendars never do this


def market_clock(futures: bool = False, at: datetime | None = None) -> dict:
    """Whether the equity (NYSE) or futures (Globex) session is open, and when it next
    opens and closes. ``next_close`` is the close of the current session when open, else of
    the next one."""
    at = (at or now_et()).astimezone(ET)
    is_open = futures_session_open if futures else equity_session_open
    open_now = is_open(at)
    if open_now:
        next_close = _next_change(is_open, at, False)
        next_open = _next_change(is_open, next_close, True)
    else:
        next_open = _next_change(is_open, at, True)
        next_close = _next_change(is_open, next_open, False)
    sd = futures_session_date(at) if futures else equity_session_date(at)
    out = {"market": "futures" if futures else "equities", "now_et": at.isoformat(timespec="seconds"),
           "is_open": open_now, "session_date": sd.isoformat(),
           "next_open": next_open.isoformat(timespec="minutes"),
           "next_close": next_close.isoformat(timespec="minutes")}
    if not futures:
        out["early_close"] = is_early_close(sd)
        out["session_close"] = equity_close_at(sd).isoformat(timespec="minutes")
    return out
