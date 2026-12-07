"""The HTTP surface: pages, form posts, cross-site refusal, and the MCP endpoint's OAuth contract
and tools (with the dev token verifier: bearer `dev-<user>`)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from papertrade.config import Settings
from papertrade.web import create_app

BASE = "http://localhost"


@pytest.fixture()
def client(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/web.db", dev_user="alice", market_data="synthetic",
                        engine_enabled=False, app_url=BASE, oidc_issuer=None)
    with TestClient(create_app(settings), base_url=BASE, follow_redirects=False) as c:
        yield c


def post(c: TestClient, path: str, **data):
    return c.post(path, data=data, headers={"Origin": BASE})


def mcp(c: TestClient, method: str, params: dict | None = None, user: str = "alice"):
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
               headers={"Authorization": f"Bearer dev-{user}", "Accept": "application/json, text/event-stream",
                        "Content-Type": "application/json"})
    assert r.status_code == 200, r.text
    return r.json()


def tool(c: TestClient, tool_name: str, user: str = "alice", **args):
    body = mcp(c, "tools/call", {"name": tool_name, "arguments": args}, user)
    res = body["result"]
    if res.get("isError"):
        return {"error": res["content"][0]["text"]}
    if res.get("structuredContent") is not None:
        sc = res["structuredContent"]
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(res["content"][0]["text"])


def test_pages_render(client):
    for path in ["/", "/market", "/market?symbol=SPY", "/market?symbol=/ES", "/backtests", "/connect", "/health"]:
        assert client.get(path).status_code == 200, path
    assert "localhost/mcp" in client.get("/connect").text


def test_account_trade_flow(client):
    r = post(client, "/accounts", name="Learning", kind="margin", cash="50000")
    assert r.status_code == 303
    acct = r.headers["location"]
    assert "Learning" in client.get(acct).text
    r = post(client, f"{acct}/orders", symbol="AAPL", side="buy", quantity="3", order_type="limit",
             limit_price="1", tif="gtc")
    assert r.status_code == 303
    page = client.get(acct).text
    assert "buy 3" in page and "open" in page


def test_cross_site_post_refused(client):
    r = client.post("/accounts", data={"name": "x"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/accounts", data={"name": "x"})  # no Origin and no Referer
    assert r.status_code == 403


def test_bad_symbol_shows_error(client):
    r = client.get("/market?symbol=NOT A SYMBOL!!")
    assert r.status_code == 200 and "flash error" in r.text


def test_backtest_from_form(client):
    r = post(client, "/backtests", strategy="sma_crossover", symbols="SPY", start="2019-01-02",
             end="2021-12-31", cash="100000", p_fast="20", p_slow="100")
    assert r.status_code == 303, r.text
    page = client.get(r.headers["location"])
    assert page.status_code == 200 and "Total return" in page.text


def test_mcp_requires_token_and_advertises_metadata(client):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401
    assert 'resource_metadata="http://localhost/.well-known/oauth-protected-resource/mcp"' in r.headers["www-authenticate"]
    prm = client.get("/.well-known/oauth-protected-resource/mcp").json()
    assert prm["resource"] == "http://localhost/mcp"
    assert set(prm["scopes_supported"]) == {"openid", "groups"}
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={"Authorization": "Bearer nope", "Accept": "application/json, text/event-stream"})
    assert r.status_code == 401


def test_mcp_tools(client):
    names = {t["name"] for t in mcp(client, "tools/list")["result"]["tools"]}
    assert {"get_quotes", "get_option_chain", "place_order", "preview_order", "run_backtest", "get_account"} <= names

    acct = tool(client, "create_account", name="MCP", kind="margin", starting_cash=100000)
    assert acct["id"].startswith("acct_")
    q = tool(client, "get_quotes", symbols=["SPY", "/ES"])
    assert q
    prev = tool(client, "preview_order", account=acct["id"],
                legs=[{"symbol": "SPY", "side": "buy", "quantity": 10}], order_type="market")
    assert "error" not in prev, prev
    o = tool(client, "place_order", account=acct["id"],
             legs=[{"symbol": "SPY", "side": "buy", "quantity": 1}], order_type="limit", limit_price=1, tif="gtc")
    assert o["status"] in ("open", "filled")

    # another user cannot see or touch alice's account
    other = tool(client, "get_account", user="bob", account=acct["id"])
    assert "error" in other
    assert tool(client, "list_accounts", user="bob") in ([], {"accounts": []})

    bt = tool(client, "run_backtest", strategy="buy_and_hold", symbols=["SPY"], start="2020-01-02", end="2020-12-31")
    assert "error" not in bt, bt
    assert "metrics" in bt or "total_return_pct" in json.dumps(bt)


def test_mcp_market_clock_quotes_and_auction_orders(client):
    names = {t["name"] for t in mcp(client, "tools/list")["result"]["tools"]}
    assert "market_clock" in names
    both = tool(client, "market_clock")
    assert set(both) == {"equities", "futures"}
    assert {"now_et", "is_open", "session_date", "next_open", "next_close", "early_close"} <= set(both["equities"])
    assert tool(client, "market_clock", symbol="/ES")["market"] == "futures"
    assert tool(client, "market_clock", symbol="AAPL")["market"] == "equities"

    q = tool(client, "get_quotes", symbols=["MSFT", "NVDA"])["quotes"]
    for row in q:
        assert row["bid"] < row["ask"] and row["bid_ask"] == "available" and row["ts"].endswith("+00:00")

    acct = tool(client, "create_account", name="Auction", kind="margin", starting_cash=100000)
    pv = tool(client, "preview_order", account=acct["id"], legs=[{"symbol": "QQQ", "side": "buy", "quantity": 1}],
              tif="opg")
    assert pv["fill_price_source"].startswith("open") and "session_date" in pv
    o = tool(client, "place_order", account=acct["id"], legs=[{"symbol": "QQQ", "side": "buy", "quantity": 1}],
             tif="opg")
    assert o["status"] == "open" and o["tif"] == "opg" and "official open" in o["message"]
    bad = tool(client, "place_order", account=acct["id"], legs=[{"symbol": "/ES", "side": "buy", "quantity": 1}],
               tif="cls")
    assert "stocks and ETFs" in bad["error"]

    strategies = {s["name"] for s in tool(client, "list_strategies")["strategies"]}
    assert "close_to_open" in strategies
    bt = tool(client, "run_backtest", strategy="close_to_open", symbols=["QQQ"], start="2016-05-02", end="2020-12-31")
    assert "error" not in bt, bt
    assert "comparison" in bt["metrics"] and "intraday" in bt["equity_curve"][0]
    page = client.get(f"/backtests/{bt['id']}").text
    assert "Intraday only" in page
