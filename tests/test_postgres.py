"""Postgres with the platform's role split: the owner migrates and grants, the runtime role
(no DDL) trades. Runs when PAPERTRADE_PG_OWNER_URL and PAPERTRADE_PG_RUNTIME_URL are set (CI)."""

from __future__ import annotations

import os
from datetime import date, datetime

import pytest
from sqlalchemy import text

from papertrade import db
from papertrade.broker import Broker
from papertrade.clock import ET
from papertrade.core import Leg, OrderSpec, OrderType, Side
from papertrade.marketdata import SyntheticProvider

OWNER = os.environ.get("PAPERTRADE_PG_OWNER_URL")
RUNTIME = os.environ.get("PAPERTRADE_PG_RUNTIME_URL")
pytestmark = pytest.mark.skipif(not (OWNER and RUNTIME), reason="no Postgres configured")


def test_owner_migrates_runtime_trades():
    db.migrate(db.make_engine(OWNER), os.environ.get("PAPERTRADE_PG_RUNTIME_ROLE", "papertrade_rt"))
    db.migrate(db.make_engine(OWNER), os.environ.get("PAPERTRADE_PG_RUNTIME_ROLE", "papertrade_rt"))  # idempotent
    rt = db.make_engine(RUNTIME)
    with rt.connect() as c, pytest.raises(Exception):
        c.execute(text("create table nope (id int)"))
    broker = Broker(db.make_sessionmaker(rt), SyntheticProvider(today=date(2026, 12, 3)),
                    now=lambda: datetime(2026, 12, 3, 11, 0, tzinfo=ET))
    a = broker.create_account("alice", "pg", "margin", 100_000)
    o = broker.place("alice", a["id"], OrderSpec([Leg("SPY", Side.BUY, 5)], OrderType.MARKET), "test")
    assert o["status"] == "filled"
    assert broker.summary("alice", a["id"])["positions"][0]["qty"] == 5
