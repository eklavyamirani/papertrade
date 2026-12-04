"""Command line: `papertrade` serves the app; `--migrate` creates tables and grants the runtime role;
`backtest` runs a strategy from the terminal."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="papertrade")
    parser.add_argument("--migrate", action="store_true", help="create tables and grant the runtime role, then exit")
    sub = parser.add_subparsers(dest="cmd")
    b = sub.add_parser("backtest", help="run a built-in strategy and print its metrics")
    b.add_argument("strategy")
    b.add_argument("symbols", help="comma separated, e.g. SPY or SPY,EFA,IEF")
    b.add_argument("--start", default="2015-01-02")
    b.add_argument("--end", default=date.today().isoformat())
    b.add_argument("--cash", type=float, default=100_000)
    b.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    b.add_argument("--data", default=os.environ.get("MARKET_DATA", "yahoo"), help="yahoo or synthetic")
    args = parser.parse_args(argv)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")

    if args.migrate:
        from . import db
        from .config import Settings

        settings = Settings()
        db.migrate(db.make_engine(settings.database_url), settings.runtime_role)
        print("migrated", file=sys.stderr)
        return

    if args.cmd == "backtest":
        from . import backtest as bt
        from .marketdata import make_provider

        params = dict(p.split("=", 1) for p in args.param)
        result = bt.run_strategy(make_provider(args.data), args.strategy,
                                 [s.strip().upper() for s in args.symbols.split(",") if s.strip()],
                                 date.fromisoformat(args.start), date.fromisoformat(args.end), params, args.cash)
        print(json.dumps(result.metrics, indent=2))
        for line in (result.rejected + result.logs)[:20]:
            print("note:", line, file=sys.stderr)
        return

    import uvicorn

    from .config import Settings
    from .web import create_app

    settings = Settings()
    uvicorn.run(create_app(settings), host="0.0.0.0", port=settings.port, proxy_headers=True,
                forwarded_allow_ips="*", log_level=os.environ.get("LOG_LEVEL", "info").lower())


if __name__ == "__main__":
    main()
