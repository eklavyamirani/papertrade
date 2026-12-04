"""Sign-in for the dashboard (OIDC authorization code + PKCE, confidential client) and
bearer-token checks for the MCP endpoint (Pocket ID access tokens).

Both paths end in the same identity: the Pocket ID subject (``sub``), which owns
accounts and backtests. Only members of ``ALLOWED_GROUPS`` may use the app.

MCP tokens: Claude signs in with a Client ID Metadata Document client and asks for
the MCP URL as its RFC 8707 ``resource``; Pocket ID then issues a JWT access token
whose audience is that URL (an "API" registered on Pocket ID). We check signature,
issuer, audience and expiry locally, then ask Pocket ID's userinfo endpoint (once per
token) for the user's groups.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import secrets
import ssl
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import httpx
import jwt
from mcp.server.auth.provider import AccessToken

log = logging.getLogger(__name__)


@dataclass
class OidcSettings:
    issuer: str
    client_id: str
    client_secret: str | None
    app_url: str  # https://papertrade.<domain>
    mcp_resource: str  # https://papertrade.<domain>/mcp
    allowed_groups: list[str]
    ca_file: str | None = None  # platform CA (local cluster), added to the system trust
    extra_mcp_audiences: tuple[str, ...] = ()  # accepted besides mcp_resource (fallback, see README)

    @property
    def redirect_uri(self) -> str:
        return self.app_url.rstrip("/") + "/auth/callback"


def ssl_context(ca_file: str | None) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if ca_file:
        ctx.load_verify_locations(ca_file)
    return ctx


class Oidc:
    def __init__(self, settings: OidcSettings):
        self.s = settings
        self._ssl = ssl_context(settings.ca_file)
        self._meta: dict | None = None
        self._meta_at = 0.0
        self._jwks: jwt.PyJWKClient | None = None
        self._userinfo_cache: dict[str, tuple[float, dict]] = {}

    # -------------------------------------------------------------- discovery
    def metadata(self) -> dict:
        if self._meta is None or time.time() - self._meta_at > 3600:
            url = self.s.issuer.rstrip("/") + "/.well-known/openid-configuration"
            r = httpx.get(url, verify=self._ssl, timeout=10)
            r.raise_for_status()
            self._meta, self._meta_at = r.json(), time.time()
            self._jwks = jwt.PyJWKClient(self._meta["jwks_uri"], cache_keys=True, lifespan=3600,
                                         ssl_context=self._ssl)
        return self._meta

    def _signing_key(self, token: str):
        self.metadata()
        return self._jwks.get_signing_key_from_jwt(token).key  # type: ignore[union-attr]

    def allowed(self, groups: list[str] | None) -> bool:
        if not self.s.allowed_groups:
            return True
        return bool(set(groups or []) & set(self.s.allowed_groups))

    # ------------------------------------------------------------- dashboard
    def login_url(self) -> tuple[str, dict]:
        """URL to send the browser to, and the state to keep in the session."""
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        q = {"response_type": "code", "client_id": self.s.client_id, "redirect_uri": self.s.redirect_uri,
             "scope": "openid profile email groups", "state": state, "nonce": nonce,
             "code_challenge": challenge, "code_challenge_method": "S256"}
        return self.metadata()["authorization_endpoint"] + "?" + urlencode(q), \
            {"state": state, "nonce": nonce, "verifier": verifier}

    def finish_login(self, code: str, pending: dict) -> dict:
        meta = self.metadata()
        data = {"grant_type": "authorization_code", "code": code, "redirect_uri": self.s.redirect_uri,
                "code_verifier": pending["verifier"], "client_id": self.s.client_id}
        auth = (self.s.client_id, self.s.client_secret) if self.s.client_secret else None
        r = httpx.post(meta["token_endpoint"], data=data, auth=auth, verify=self._ssl, timeout=15)
        if r.status_code != 200:
            raise PermissionError(f"token exchange failed: {r.status_code} {r.text[:200]}")
        tokens = r.json()
        idt = tokens.get("id_token")
        if not idt:
            raise PermissionError("no id_token in the token response")
        claims = jwt.decode(idt, self._signing_key(idt), algorithms=["RS256", "ES256", "EdDSA"],
                            audience=self.s.client_id, issuer=self.s.issuer, options={"require": ["exp", "sub"]})
        if claims.get("nonce") != pending["nonce"]:
            raise PermissionError("nonce mismatch")
        groups = claims.get("groups")
        if groups is None and tokens.get("access_token"):
            groups = self._userinfo(tokens["access_token"]).get("groups")
        if not self.allowed(groups):
            raise PermissionError("your account is not in a group allowed to use papertrade")
        return {"sub": claims["sub"], "name": claims.get("name") or claims.get("preferred_username") or claims.get("email"),
                "groups": groups or [], "id_token": idt}

    def logout_url(self, id_token: str | None) -> str | None:
        end = self.metadata().get("end_session_endpoint")
        if not end:
            return None
        q = {"post_logout_redirect_uri": self.s.app_url}
        if id_token:
            q["id_token_hint"] = id_token
        return end + "?" + urlencode(q)

    # ------------------------------------------------------------------- MCP
    def _userinfo(self, access_token: str) -> dict:
        key = hashlib.sha256(access_token.encode()).hexdigest()
        hit = self._userinfo_cache.get(key)
        if hit and hit[0] > time.time():
            return hit[1]
        r = httpx.get(self.metadata()["userinfo_endpoint"], headers={"Authorization": f"Bearer {access_token}"},
                      verify=self._ssl, timeout=10)
        r.raise_for_status()
        info = r.json()
        if len(self._userinfo_cache) > 1000:
            self._userinfo_cache.clear()
        self._userinfo_cache[key] = (time.time() + 300, info)
        return info

    def verify_access_token(self, token: str) -> AccessToken | None:
        try:
            key = self._signing_key(token)
            claims = jwt.decode(token, key, algorithms=["RS256", "ES256", "EdDSA"], issuer=self.s.issuer,
                                audience=[self.s.mcp_resource, *self.s.extra_mcp_audiences],
                                options={"require": ["exp", "sub", "aud"]})
        except Exception as e:  # noqa: BLE001 - any failure is an invalid token
            log.info("MCP token refused: %s", e)
            return None
        aud = claims.get("aud")
        auds = aud if isinstance(aud, list) else [aud]
        resource = self.s.mcp_resource if self.s.mcp_resource in auds else None
        try:
            info = self._userinfo(token)
        except Exception as e:  # noqa: BLE001
            log.warning("MCP token: userinfo failed: %s", e)
            return None
        if info.get("sub") != claims["sub"]:
            log.warning("MCP token: userinfo subject differs")
            return None
        groups = info.get("groups") or claims.get("groups") or []
        if not self.allowed(groups):
            log.info("MCP token for %s refused: not in %s", claims["sub"], self.s.allowed_groups)
            return None
        raw = claims.get("scope") or claims.get("scp") or []
        scopes = raw.split() if isinstance(raw, str) else list(raw)
        # The userinfo call above proves these were granted, whatever the claim is called.
        scopes = sorted(set(scopes) | {"openid"} | ({"groups"} if "groups" in info else set()))
        return AccessToken(token=token, client_id=str(claims.get("client_id") or claims.get("azp") or ""),
                           scopes=scopes, expires_at=int(claims["exp"]), resource=resource, subject=claims["sub"],
                           claims={"iss": claims.get("iss"), "name": info.get("name") or info.get("preferred_username"),
                                   "groups": groups})


class PocketIdTokenVerifier:
    """mcp TokenVerifier backed by ``Oidc.verify_access_token`` (run off the event loop)."""

    def __init__(self, oidc: Oidc):
        self.oidc = oidc

    async def verify_token(self, token: str) -> AccessToken | None:
        import anyio

        return await anyio.to_thread.run_sync(self.oidc.verify_access_token, token)


class DevTokenVerifier:
    """Local development only: accepts the bearer token ``dev-<user>``."""

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token.startswith("dev-"):
            return None
        return AccessToken(token=token, client_id="dev", scopes=["openid", "groups"],
                           expires_at=int(time.time()) + 3600, subject=token[4:], claims={"name": token[4:]})
