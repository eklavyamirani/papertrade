"""Database schema (SQLAlchemy 2) and connection handling.

Postgres on the platform (``DATABASE_URL``), SQLite for local development and tests.
The schema is created by ``papertrade --migrate`` as the database owner, which also
grants the runtime role read/write on the tables (the platform's split roles).
"""

from __future__ import annotations

import secrets
from datetime import UTC, date, datetime

from sqlalchemy import (JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, String, Text, create_engine, inspect,
                        text)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def utcnow() -> datetime:
    return datetime.now(tz=UTC)


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True), dict: JSON, list: JSON}


class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[str] = mapped_column(String(24), primary_key=True, default=lambda: new_id("acct"))
    owner: Mapped[str] = mapped_column(String(128), index=True)  # OIDC subject
    name: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(10), default="margin")
    starting_cash: Mapped[float] = mapped_column(Float)
    cash: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    margin_call: Mapped[bool] = mapped_column(Boolean, default=False)


class Position(Base):
    __tablename__ = "positions"
    id: Mapped[str] = mapped_column(String(24), primary_key=True, default=lambda: new_id("pos"))
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    asset_class: Mapped[str] = mapped_column(String(10))
    multiplier: Mapped[float] = mapped_column(Float)
    qty: Mapped[float] = mapped_column(Float)
    avg_price: Mapped[float] = mapped_column(Float)
    mark: Mapped[float | None] = mapped_column(Float, nullable=True)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
    __table_args__ = (Index("ix_positions_account_symbol", "account_id", "symbol", unique=True),)


class Order(Base):
    __tablename__ = "orders"
    id: Mapped[str] = mapped_column(String(24), primary_key=True, default=lambda: new_id("ord"))
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
    status: Mapped[str] = mapped_column(String(12), index=True)  # open|filled|cancelled|rejected|expired
    order_type: Mapped[str] = mapped_column(String(12))
    tif: Mapped[str] = mapped_column(String(4), default="day")
    legs: Mapped[list] = mapped_column(JSON)  # [{symbol, side, quantity}]
    limit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    session_date: Mapped[date] = mapped_column(Date)  # day orders expire after this session
    filled_at: Mapped[datetime | None] = mapped_column(nullable=True)
    fill_prices: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    net_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    # where the fill price came from: open | close (official auction prints, opg/cls),
    # bid_ask (the quote's bid/ask), last (last trade +/- slippage) or mixed (multi-leg)
    price_source: Mapped[str | None] = mapped_column(String(12), nullable=True)
    commission: Mapped[float] = mapped_column(Float, default=0.0)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(8), default="web")


class Activity(Base):
    """Fills, cash movements and lifecycle events, newest last."""
    __tablename__ = "activity"
    id: Mapped[str] = mapped_column(String(24), primary_key=True, default=lambda: new_id("act"))
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"), index=True)
    ts: Mapped[datetime] = mapped_column(default=utcnow, index=True)
    kind: Mapped[str] = mapped_column(String(16))
    symbol: Mapped[str | None] = mapped_column(String(32), nullable=True)
    qty: Mapped[float] = mapped_column(Float, default=0.0)
    price: Mapped[float] = mapped_column(Float, default=0.0)
    cash: Mapped[float] = mapped_column(Float, default=0.0)
    realized: Mapped[float] = mapped_column(Float, default=0.0)
    order_id: Mapped[str | None] = mapped_column(String(24), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


class Snapshot(Base):
    """End-of-day equity per account, for performance charts."""
    __tablename__ = "snapshots"
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    equity: Mapped[float] = mapped_column(Float)
    cash: Mapped[float] = mapped_column(Float)


class BacktestRun(Base):
    __tablename__ = "backtests"
    id: Mapped[str] = mapped_column(String(24), primary_key=True, default=lambda: new_id("bt"))
    owner: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    strategy: Mapped[str] = mapped_column(String(40))
    params: Mapped[dict] = mapped_column(JSON)
    symbols: Mapped[list] = mapped_column(JSON)
    start: Mapped[date] = mapped_column(Date)
    end: Mapped[date] = mapped_column(Date)
    initial_cash: Mapped[float] = mapped_column(Float)
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    equity_curve: Mapped[list | None] = mapped_column(JSON, nullable=True)
    trades: Mapped[list | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class Lease(Base):
    """A lease row so only one process runs the engine loop at a time."""
    __tablename__ = "leases"
    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    holder: Mapped[str] = mapped_column(String(64))
    expires_at: Mapped[datetime] = mapped_column()


class DailyRun(Base):
    """Records which end-of-day jobs already ran (idempotence across restarts)."""
    __tablename__ = "daily_runs"
    job: Mapped[str] = mapped_column(String(24), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    ran_at: Mapped[datetime] = mapped_column(default=utcnow)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)


TABLES = [t.name for t in Base.metadata.sorted_tables]

# (table, column, SQL type): nullable columns added to existing tables, oldest first.
ADDED_COLUMNS = [("orders", "price_source", "varchar(12)")]


def sqlalchemy_url(url: str) -> str:
    """The platform injects postgres://... ; SQLAlchemy wants a driver name."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def make_engine(url: str) -> Engine:
    url = sqlalchemy_url(url)
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


def make_sessionmaker(engine: Engine) -> sessionmaker:
    return sessionmaker(engine, expire_on_commit=False)


def migrate(engine: Engine, runtime_role: str | None = None) -> list[str]:
    """Create missing tables (idempotent) and grant the runtime role DML on them.

    Schema changes beyond new tables/columns will get numbered migrations in
    ``papertrade/migrations`` once the first one is needed (decision record in docs/).
    """
    Base.metadata.create_all(engine)
    done = [f"tables: {', '.join(TABLES)}"]
    # Columns added after a table was first created (create_all only creates tables).
    for table, column, ddl in ADDED_COLUMNS:
        if column not in {c["name"] for c in inspect(engine).get_columns(table)}:
            with engine.begin() as conn:
                conn.execute(text(f"alter table {table} add column {column} {ddl}"))
            done.append(f"added {table}.{column}")
    if runtime_role and engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            role = conn.execute(text("select quote_ident(:r)"), {"r": runtime_role}).scalar_one()
            conn.execute(text(f"grant select, insert, update, delete on {', '.join(TABLES)} to {role}"))
        done.append(f"{runtime_role} may read and write them")
    return done
