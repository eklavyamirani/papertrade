from datetime import date

import pytest

from papertrade.backtest import STRATEGIES, Backtest, run_strategy, sweep
from papertrade.marketdata import SyntheticProvider

P = SyntheticProvider(today=date(2026, 12, 1))
START, END = date(2022, 1, 3), date(2024, 12, 31)


def test_buy_and_hold_tracks_the_stock():
    r = run_strategy(P, "buy_and_hold", ["AAPL"], START, END, benchmark=None)
    m = r.metrics
    bars = P.bars("AAPL", START, END)
    stock = bars["close"].iloc[-1] / bars["open"].iloc[1] - 1
    assert m["total_return_pct"] == pytest.approx(stock * 100 * 0.99, abs=2.5)
    assert m["fills"] == 1
    assert r.curve(50)[-1]["equity"] == m["final_equity"]


@pytest.mark.parametrize("name,symbols", [
    ("sma_crossover", ["SPY", "QQQ"]),
    ("rsi_mean_reversion", ["SPY"]),
    ("momentum_rotation", ["SPY", "EFA", "GLD"]),
    ("covered_call", ["AAPL"]),
    ("wheel", ["KO"]),
    ("futures_trend", ["/MES1"]),
])
def test_builtin_strategies_run(name, symbols):
    r = run_strategy(P, name, symbols, START, END)
    m = r.metrics
    assert m["final_equity"] > 0
    assert m["fills"] > 0, r.rejected[:5]
    assert -100 < m["max_drawdown_pct"] <= 0


def test_covered_call_exercises_options_lifecycle():
    r = run_strategy(P, "covered_call", ["AAPL"], START, END)
    kinds = {t.kind for t in r.trades}
    assert "trade" in kinds
    assert kinds & {"expiration", "assignment"}


def test_no_lookahead_market_orders_fill_next_open():
    seen = {}

    def strat(ctx):
        if "day" not in seen:
            seen["day"] = ctx.day
            ctx.order("AAPL", 10)

    bt = Backtest(P, ["AAPL"], START, END, benchmark=None, slippage_bps=0)
    r = bt.run(strat)
    first = r.trades[0]
    assert first.day > seen["day"]
    assert first.price == pytest.approx(float(P.bars("AAPL", START, END).loc[str(first.day)]["open"]))


def test_validation_and_sweep():
    with pytest.raises(ValueError):
        run_strategy(P, "nope", ["SPY"], START, END)
    with pytest.raises(ValueError):
        run_strategy(P, "sma_crossover", ["SPY"], START, END, {"bogus": 1})
    with pytest.raises(ValueError):
        run_strategy(P, "futures_trend", ["/ESH27"], START, END)
    rows = sweep(P, "sma_crossover", ["SPY"], START, END, {"fast": [20, 50], "slow": [100, 200]})
    assert len(rows) == 4 and set(rows[0]["params"]) == {"fast", "slow"}
    assert {s.name for s in STRATEGIES.values()} >= {"buy_and_hold", "wheel", "futures_trend"}
