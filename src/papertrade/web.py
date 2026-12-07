"""The HTTP app: dashboard (server-rendered), sign-in, health, the engine loop and the
MCP endpoint (mounted from the MCP SDK)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import anyio
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy import select, text
from starlette.middleware.sessions import SessionMiddleware

from . import backtest as bt
from . import clock, db
from . import instruments as ins
from .auth import DevTokenVerifier, Oidc, OidcSettings, PocketIdTokenVerifier
from .broker import Broker, BrokerError
from .charts import line_chart
from .config import Settings
from .core import Leg, OrderSpec, OrderType, Side
from .instruments import SymbolError
from .marketdata import MarketDataError, make_provider
from .mcp_tools import build_mcp
from .store import BacktestStore

log = logging.getLogger(__name__)
HERE = Path(__file__).parent


def try_lease(sessions, name: str, holder: str, ttl: float) -> bool:
    now = datetime.now(tz=UTC)
    try:
        with sessions.begin() as s:
            row = s.scalar(select(db.Lease).where(db.Lease.name == name).with_for_update())
            exp = now + timedelta(seconds=ttl)
            if row is None:
                s.add(db.Lease(name=name, holder=holder, expires_at=exp))
                return True
            row_exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=UTC)
            if row.holder == holder or row_exp < now:
                row.holder, row.expires_at = holder, exp
                return True
            return False
    except Exception:  # noqa: BLE001 - a lost insert race means someone else holds it
        return False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.check()
    engine = db.make_engine(settings.database_url)
    if engine.dialect.name == "sqlite":  # local development; Postgres is migrated by the platform's job
        db.migrate(engine, None)
    sessions = db.make_sessionmaker(engine)
    provider = make_provider(settings.market_data)
    broker = Broker(sessions, provider)
    store = BacktestStore(sessions)

    oidc: Oidc | None = None
    if settings.dev_mode:
        verifier = DevTokenVerifier()
    else:
        oidc = Oidc(OidcSettings(settings.oidc_issuer or "", settings.oidc_client_id or "", settings.oidc_client_secret,
                                 settings.app_url, settings.mcp_url, settings.allowed_groups, settings.ca_file,
                                 tuple(settings.mcp_extra_audiences)))
        verifier = PocketIdTokenVerifier(oidc)

    mcp = build_mcp(broker, provider, store, app_url=settings.app_url, issuer=settings.oidc_issuer,
                    token_verifier=verifier)
    security = TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                         allowed_hosts=[settings.host, f"{settings.host}:*"],
                                         allowed_origins=[settings.app_url])
    mcp_app = mcp.streamable_http_app(streamable_http_path="/mcp", json_response=True, stateless_http=True,
                                      transport_security=security, host="0.0.0.0")

    holder = secrets.token_hex(8)

    async def engine_loop() -> None:
        last_eod = 0.0
        while True:
            try:
                if await anyio.to_thread.run_sync(try_lease, sessions, "engine", holder, settings.engine_interval * 4):
                    fills = await anyio.to_thread.run_sync(broker.process_open_orders)
                    if fills:
                        log.info("engine: %d fills", fills)
                    loop_now = asyncio.get_running_loop().time()
                    if loop_now - last_eod > 60:
                        last_eod = loop_now
                        done = await anyio.to_thread.run_sync(broker.end_of_day)
                        if done:
                            log.info("engine: end of day %s", done)
            except Exception:  # noqa: BLE001 - the loop must survive data hiccups
                log.exception("engine loop error")
            await asyncio.sleep(settings.engine_interval)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(engine_loop()) if settings.engine_enabled else None
        async with mcp.session_manager.run():
            yield
        if task:
            task.cancel()

    app = FastAPI(title="papertrade", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.broker, app.state.store, app.state.settings = broker, store, settings
    secure = settings.app_url.startswith("https://")
    app.add_middleware(SessionMiddleware, secret_key=settings.session_secret or secrets.token_hex(32),
                       session_cookie="papertrade", same_site="lax", https_only=secure, max_age=12 * 3600)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["money"] = lambda v: "" if v is None else f"{v:,.2f}"
    templates.env.filters["num"] = lambda v, n=2: "" if v is None else f"{v:,.{n}f}"
    def et(v: str | None) -> str:
        if not v:
            return ""
        d = datetime.fromisoformat(v)
        d = d if d.tzinfo else d.replace(tzinfo=UTC)
        return d.astimezone(clock.ET).strftime("%Y-%m-%d %H:%M ET")

    templates.env.filters["et"] = et
    templates.env.filters["signed"] = lambda v: "" if v is None else f"{v:+,.2f}"

    # ------------------------------------------------------------------ auth
    def user(request: Request) -> dict | None:
        if settings.dev_mode:
            return {"sub": settings.dev_user, "name": settings.dev_user}
        return request.session.get("user")

    def require_user(request: Request) -> dict:
        u = user(request)
        if u is None:
            raise HTTPException(status_code=303, headers={"Location": "/login?next=" + request.url.path})
        return u

    def check_origin(request: Request) -> None:
        origin = request.headers.get("origin")
        referer = request.headers.get("referer", "")
        if origin:
            ok = origin == settings.app_url
        else:
            ok = referer.startswith(settings.app_url + "/")
        if not ok:
            raise HTTPException(status_code=403, detail="cross-site request refused")

    def page(request: Request, name: str, status: int = 200, **ctx) -> HTMLResponse:
        return templates.TemplateResponse(request, name, {"user": user(request), "settings": settings, **ctx},
                                          status_code=status)

    @app.get("/health")
    def health() -> dict:
        with engine.connect() as c:
            c.execute(text("select 1"))
        return {"ok": True}

    @app.get("/login")
    def login(request: Request, next: str = "/"):
        if settings.dev_mode or oidc is None:
            return RedirectResponse("/", 303)
        url, pending = oidc.login_url()
        request.session["pending"] = {**pending, "next": next if next.startswith("/") and not next.startswith("//") else "/"}
        return RedirectResponse(url, 303)

    @app.get("/auth/callback")
    def callback(request: Request, code: str | None = None, state: str | None = None, error: str | None = None):
        pending = request.session.pop("pending", None)
        if error:
            return page(request, "error.html", status=400, message=f"Sign-in failed: {error}")
        if not pending or not code or state != pending.get("state") or oidc is None:
            return page(request, "error.html", status=400, message="Sign-in expired or was tampered with; try again.")
        try:
            info = oidc.finish_login(code, pending)
        except PermissionError as e:
            return page(request, "error.html", status=403, message=str(e))
        request.session["user"] = {"sub": info["sub"], "name": info["name"]}
        request.session["id_token"] = info["id_token"]
        return RedirectResponse(pending.get("next", "/"), 303)

    @app.post("/logout")
    def logout(request: Request):
        check_origin(request)
        idt = request.session.get("id_token")
        request.session.clear()
        url = oidc.logout_url(idt) if oidc else None
        return RedirectResponse(url or "/", 303)

    # -------------------------------------------------------------- accounts
    def flash(request: Request, msg: str, kind: str = "ok") -> None:
        request.session["flash"] = {"msg": msg, "kind": kind}

    def pop_flash(request: Request) -> dict | None:
        return request.session.pop("flash", None)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        u = user(request)
        if u is None:
            return page(request, "welcome.html")
        accounts = []
        for a in broker.list_accounts(u["sub"]):
            try:
                accounts.append(broker.summary(u["sub"], a["id"]))
            except MarketDataError:
                accounts.append({**a, "equity": None})
        return page(request, "home.html", accounts=accounts, flash=pop_flash(request),
                    backtests=store.list(u["sub"], 5))

    @app.post("/accounts")
    def create_account(request: Request, name: str = Form(...), kind: str = Form("margin"),
                       cash: float = Form(100_000)):
        u = require_user(request)
        check_origin(request)
        try:
            a = broker.create_account(u["sub"], name, kind, cash)
        except BrokerError as e:
            flash(request, str(e), "error")
            return RedirectResponse("/", 303)
        return RedirectResponse(f"/accounts/{a['id']}", 303)

    @app.get("/accounts/{account_id}", response_class=HTMLResponse)
    def account_page(request: Request, account_id: str):
        u = require_user(request)
        try:
            summary = broker.summary(u["sub"], account_id)
        except BrokerError:
            raise HTTPException(404, "no such account")
        snaps = broker.snapshots(u["sub"], account_id)
        chart = line_chart({"Equity": [(s["day"], s["equity"]) for s in snaps]}) if len(snaps) > 1 else None
        return page(request, "account.html", a=summary, chart=chart, flash=pop_flash(request),
                    orders=broker.orders(u["sub"], account_id, limit=30),
                    activity=broker.activity(u["sub"], account_id, 30))

    @app.post("/accounts/{account_id}/orders")
    def account_order(request: Request, account_id: str, symbol: str = Form(...), side: str = Form(...),
                      quantity: float = Form(...), order_type: str = Form("market"),
                      limit_price: str = Form(""), stop_price: str = Form(""), tif: str = Form("day")):
        u = require_user(request)
        check_origin(request)
        try:
            spec = OrderSpec([Leg(ins.parse(symbol).symbol, Side(side), quantity)], OrderType(order_type),
                             float(limit_price) if limit_price else None, float(stop_price) if stop_price else None, tif)
            o = broker.place(u["sub"], account_id, spec, "web")
            msg = {"filled": f"Filled at {o['fill_prices']}", "open": o.get("message") or "Order is working",
                   "rejected": f"Rejected: {o['reason']}"}.get(o["status"], o["status"])
            flash(request, f"{side} {quantity:g} {symbol.upper()}: {msg}", "error" if o["status"] == "rejected" else "ok")
        except (BrokerError, SymbolError, MarketDataError, ValueError) as e:
            flash(request, str(e), "error")
        return RedirectResponse(f"/accounts/{account_id}", 303)

    @app.post("/orders/{order_id}/cancel")
    def cancel_order(request: Request, order_id: str, back: str = Form("/")):
        u = require_user(request)
        check_origin(request)
        try:
            broker.cancel(u["sub"], order_id)
            flash(request, "Order cancelled")
        except BrokerError as e:
            flash(request, str(e), "error")
        return RedirectResponse(back if back.startswith("/") and not back.startswith("//") else "/", 303)

    @app.post("/accounts/{account_id}/reset")
    def reset(request: Request, account_id: str, confirm: str = Form("")):
        u = require_user(request)
        check_origin(request)
        if confirm != "reset":
            flash(request, "Type reset to confirm", "error")
        else:
            broker.reset_account(u["sub"], account_id)
            flash(request, "Account reset")
        return RedirectResponse(f"/accounts/{account_id}", 303)

    # ---------------------------------------------------------------- market
    @app.get("/market", response_class=HTMLResponse)
    def market(request: Request, symbol: str = "", expiry: str = ""):
        require_user(request)
        ctx: dict = {"symbol": symbol.upper(), "futures": ins.FUTURES.values(), "today": date.today()}
        if symbol:
            try:
                inst = ins.parse(symbol)
                ctx["inst"] = inst
                ctx["quote"] = provider.quote(inst.symbol)
                if inst.asset_class is ins.AssetClass.EQUITY and not inst.symbol.startswith("^"):
                    exps = provider.expirations(inst.symbol)
                    ctx["expirations"] = exps
                    chosen = date.fromisoformat(expiry) if expiry else (exps[min(2, len(exps) - 1)] if exps else None)
                    if chosen:
                        und_px, rows = provider.chain(inst.symbol, chosen)
                        if und_px:
                            strikes = sorted({r.strike for r in rows}, key=lambda k: abs(k - und_px))[:16]
                            rows = [r for r in rows if r.strike in strikes]
                        calls = {r.strike: r for r in rows if r.right == "C"}
                        puts = {r.strike: r for r in rows if r.right == "P"}
                        ctx.update(expiry=chosen, und_px=und_px, strikes=sorted(set(calls) | set(puts)),
                                   calls=calls, puts=puts)
                end = date.today()
                if not inst.is_option:
                    bars = provider.bars(inst.symbol if not inst.is_future else f"/{inst.underlying}1",
                                         end - timedelta(days=365), end)
                    ctx["chart"] = line_chart({inst.symbol: [(i.date().isoformat(), float(v))
                                                             for i, v in bars["close"].items()]}, money=False)
            except (SymbolError, MarketDataError, ValueError) as e:
                ctx["error"] = str(e)
        accounts = broker.list_accounts(user(request)["sub"])  # type: ignore[index]
        return page(request, "market.html", accounts=accounts, **ctx)

    # ------------------------------------------------------------- backtests
    @app.get("/backtests", response_class=HTMLResponse)
    def backtests(request: Request):
        u = require_user(request)
        return page(request, "backtests.html", runs=store.list(u["sub"], 50), strategies=bt.STRATEGIES.values(),
                    flash=pop_flash(request), today=date.today())

    @app.post("/backtests")
    async def run_backtest(request: Request):
        u = require_user(request)
        check_origin(request)
        form = await request.form()
        name = str(form.get("strategy", ""))
        try:
            spec = bt.STRATEGIES[name]
            symbols = [s.strip().upper() for s in str(form.get("symbols", "")).replace(" ", ",").split(",") if s.strip()]
            params: dict = {}
            for k, default in spec.params.items():
                value = form.get(f"p_{k}")
                if isinstance(default, bool):
                    params[k] = value == "on"  # unchecked checkboxes are absent
                elif value not in (None, ""):
                    params[k] = value
            start = date.fromisoformat(str(form.get("start")))
            end = date.fromisoformat(str(form.get("end") or date.today().isoformat()))
            cash = float(form.get("cash") or 100_000)
            result = await anyio.to_thread.run_sync(
                lambda: bt.run_strategy(provider, name, symbols, start, end, params, cash))
            run_id = store.save(u["sub"], name, params, symbols, start, end, cash, result)
        except (KeyError, ValueError, MarketDataError, SymbolError) as e:
            flash(request, f"Backtest failed: {e}", "error")
            return RedirectResponse("/backtests", 303)
        return RedirectResponse(f"/backtests/{run_id}", 303)

    @app.get("/backtests/{run_id}", response_class=HTMLResponse)
    def backtest_page(request: Request, run_id: str):
        u = require_user(request)
        try:
            r = store.get(u["sub"], run_id)
        except BrokerError:
            raise HTTPException(404, "no such backtest")
        curve = r["equity_curve"] or []
        series = {"Strategy": [(p["day"], p["equity"]) for p in curve]}
        if curve and "benchmark" in curve[0]:
            series[f"Benchmark ({r['metrics'].get('benchmark_symbol')})"] = [(p["day"], p["benchmark"]) for p in curve]
        if curve and "intraday" in curve[0]:
            series["Intraday only (open to close)"] = [(p["day"], p["intraday"]) for p in curve]
        return page(request, "backtest.html", r=r, chart=line_chart(series))

    @app.post("/backtests/{run_id}/delete")
    def delete_backtest(request: Request, run_id: str):
        u = require_user(request)
        check_origin(request)
        with contextlib.suppress(BrokerError):
            store.delete(u["sub"], run_id)
        return RedirectResponse("/backtests", 303)

    @app.get("/connect", response_class=HTMLResponse)
    def connect(request: Request):
        return page(request, "connect.html", mcp_url=settings.mcp_url)

    @app.exception_handler(HTTPException)
    async def http_errors(request: Request, exc: HTTPException):
        if exc.status_code == 303 and exc.headers:
            return RedirectResponse(exc.headers["Location"], 303)
        if request.url.path.startswith("/mcp") or "application/json" in request.headers.get("accept", ""):
            return JSONResponse({"error": exc.detail}, exc.status_code)
        return page(request, "error.html", status=exc.status_code, message=str(exc.detail))

    app.mount("/", mcp_app)  # /mcp and /.well-known/oauth-protected-resource/mcp
    return app
