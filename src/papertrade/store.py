"""Saved backtest runs."""

from __future__ import annotations

from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from . import db
from .backtest import Result
from .broker import BrokerError


class BacktestStore:
    def __init__(self, sessions: sessionmaker):
        self.sessions = sessions

    def save(self, owner: str, strategy: str, params: dict, symbols: list[str], start: date, end: date,
             initial_cash: float, result: Result) -> str:
        with self.sessions.begin() as s:
            run = db.BacktestRun(owner=owner, strategy=strategy, params=params, symbols=symbols, start=start, end=end,
                                 initial_cash=initial_cash, metrics=result.metrics, equity_curve=result.curve(400),
                                 trades=[t.as_dict() for t in result.trades[-2000:]],
                                 error="\n".join(result.rejected[:50] + result.logs[:50]) or None)
            s.add(run)
            s.flush()
            return run.id

    def get(self, owner: str, run_id: str) -> dict:
        with self.sessions() as s:
            r = s.get(db.BacktestRun, run_id)
            if r is None or r.owner != owner:
                raise BrokerError(f"no backtest {run_id}")
            return self._row(r, full=True)

    def list(self, owner: str, limit: int = 20) -> list[dict]:
        with self.sessions() as s:
            rows = s.scalars(select(db.BacktestRun).where(db.BacktestRun.owner == owner)
                             .order_by(db.BacktestRun.created_at.desc()).limit(limit)).all()
            return [self._row(r) for r in rows]

    def delete(self, owner: str, run_id: str) -> None:
        with self.sessions.begin() as s:
            r = s.get(db.BacktestRun, run_id)
            if r is None or r.owner != owner:
                raise BrokerError(f"no backtest {run_id}")
            s.delete(r)

    @staticmethod
    def _row(r: db.BacktestRun, full: bool = False) -> dict:
        m = r.metrics or {}
        row = {"id": r.id, "created_at": r.created_at.isoformat() if r.created_at else None, "strategy": r.strategy,
               "params": r.params, "symbols": r.symbols, "start": r.start.isoformat(), "end": r.end.isoformat(),
               "initial_cash": r.initial_cash,
               "summary": {k: m.get(k) for k in ("total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct",
                                                 "benchmark_return_pct")}}
        if full:
            row.update(metrics=m, equity_curve=r.equity_curve, trades=r.trades, notes=r.error)
        return row
