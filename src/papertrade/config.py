"""Settings from the environment (the platform's runtime contract plus a few app knobs)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in os.environ.get(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", "sqlite:///./papertrade.db"))
    runtime_role: str | None = field(default_factory=lambda: os.environ.get("DATABASE_RUNTIME_ROLE"))
    app_url: str = field(default_factory=lambda: os.environ.get("APP_URL", "http://localhost:8080").rstrip("/"))
    port: int = field(default_factory=lambda: int(os.environ.get("PORT", "8080")))
    market_data: str = field(default_factory=lambda: os.environ.get("MARKET_DATA", "yahoo"))
    oidc_issuer: str | None = field(default_factory=lambda: os.environ.get("OIDC_ISSUER"))
    oidc_client_id: str | None = field(default_factory=lambda: os.environ.get("OIDC_CLIENT_ID"))
    oidc_client_secret: str | None = field(default_factory=lambda: os.environ.get("OIDC_CLIENT_SECRET"))
    allowed_groups: list[str] = field(default_factory=lambda: _list("ALLOWED_GROUPS", "platform-admins"))
    ca_file: str | None = field(default_factory=lambda: os.environ.get("PLATFORM_CA_FILE") or None)
    session_secret: str | None = field(default_factory=lambda: os.environ.get("SESSION_SECRET"))
    dev_user: str | None = field(default_factory=lambda: os.environ.get("DEV_USER"))
    engine_enabled: bool = field(default_factory=lambda: os.environ.get("ENGINE", "on") != "off")
    engine_interval: float = field(default_factory=lambda: float(os.environ.get("ENGINE_INTERVAL", "20")))
    mcp_extra_audiences: list[str] = field(default_factory=lambda: _list("MCP_EXTRA_AUDIENCES"))

    @property
    def mcp_url(self) -> str:
        return self.app_url + "/mcp"

    @property
    def host(self) -> str:
        return self.app_url.split("://", 1)[-1].split("/", 1)[0]

    @property
    def dev_mode(self) -> bool:
        return not self.oidc_issuer and bool(self.dev_user)

    def check(self) -> None:
        if self.dev_mode:
            if not (self.host.startswith("localhost") or self.host.startswith("127.0.0.1")):
                raise SystemExit("DEV_USER (no sign-in) is only allowed on localhost")
            return
        missing = [n for n, v in (("OIDC_ISSUER", self.oidc_issuer), ("OIDC_CLIENT_ID", self.oidc_client_id),
                                  ("SESSION_SECRET", self.session_secret)) if not v]
        if missing:
            raise SystemExit(f"missing {', '.join(missing)} (or set DEV_USER for local development)")
