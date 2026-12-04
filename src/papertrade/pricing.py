"""Option pricing: Black-Scholes-Merton (stock options) and Black-76 (options on futures),
greeks and implied volatility. European exercise; good enough for paper trading and
for synthesising historical option prices in backtests."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float  # per 1 vol point (0.01)
    rho: float  # per 1 rate point (0.01)

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 6) for k, v in asdict(self).items()}


def _d1d2(s: float, k: float, t: float, r: float, q: float, sigma: float) -> tuple[float, float]:
    vt = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vt
    return d1, d1 - vt


def bs_greeks(s: float, k: float, t: float, sigma: float, call: bool, r: float = 0.04, q: float = 0.0) -> Greeks:
    """Black-Scholes-Merton price and greeks. t in years; sigma annualised."""
    if t <= 0 or sigma <= 0 or s <= 0 or k <= 0:
        intrinsic = max(0.0, s - k) if call else max(0.0, k - s)
        delta = (1.0 if s > k else 0.0) if call else (-1.0 if s < k else 0.0)
        return Greeks(intrinsic, delta, 0.0, 0.0, 0.0, 0.0)
    d1, d2 = _d1d2(s, k, t, r, q, sigma)
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    pdf = norm.pdf(d1)
    if call:
        price = s * dq * norm.cdf(d1) - k * dr * norm.cdf(d2)
        delta = dq * norm.cdf(d1)
        theta = -s * dq * pdf * sigma / (2 * math.sqrt(t)) - r * k * dr * norm.cdf(d2) + q * s * dq * norm.cdf(d1)
        rho = k * t * dr * norm.cdf(d2)
    else:
        price = k * dr * norm.cdf(-d2) - s * dq * norm.cdf(-d1)
        delta = -dq * norm.cdf(-d1)
        theta = -s * dq * pdf * sigma / (2 * math.sqrt(t)) + r * k * dr * norm.cdf(-d2) - q * s * dq * norm.cdf(-d1)
        rho = -k * t * dr * norm.cdf(-d2)
    gamma = dq * pdf / (s * sigma * math.sqrt(t))
    vega = s * dq * pdf * math.sqrt(t)
    return Greeks(price, delta, gamma, theta / 365.0, vega / 100.0, rho / 100.0)


def bs_price(s: float, k: float, t: float, sigma: float, call: bool, r: float = 0.04, q: float = 0.0) -> float:
    return bs_greeks(s, k, t, sigma, call, r, q).price


def black76_price(f: float, k: float, t: float, sigma: float, call: bool, r: float = 0.04) -> float:
    """Black-76 price of a European option on a futures contract."""
    if t <= 0 or sigma <= 0:
        return max(0.0, f - k) if call else max(0.0, k - f)
    vt = sigma * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * sigma * sigma * t) / vt
    d2 = d1 - vt
    df = math.exp(-r * t)
    if call:
        return df * (f * norm.cdf(d1) - k * norm.cdf(d2))
    return df * (k * norm.cdf(-d2) - f * norm.cdf(-d1))


def implied_vol(price: float, s: float, k: float, t: float, call: bool, r: float = 0.04, q: float = 0.0) -> float | None:
    """Implied volatility from a market price, or None if no volatility in [0.1%, 500%] explains it."""
    if t <= 0 or price <= 0:
        return None
    intrinsic = max(0.0, s * math.exp(-q * t) - k * math.exp(-r * t)) if call else \
        max(0.0, k * math.exp(-r * t) - s * math.exp(-q * t))
    if price <= intrinsic + 1e-9:
        return None
    f = lambda v: bs_price(s, k, t, v, call, r, q) - price  # noqa: E731
    try:
        lo, hi = f(0.001), f(5.0)
        if lo > 0 or hi < 0:
            return None
        return brentq(f, 0.001, 5.0, xtol=1e-6)
    except (ValueError, RuntimeError):
        return None


def year_fraction(days: float) -> float:
    return max(days, 0.0) / 365.0
