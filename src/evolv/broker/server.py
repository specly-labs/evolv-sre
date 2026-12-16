"""Read-only API broker.

The only component holding a cluster credential. It accepts GET on allowlisted
paths, enforces size caps, rate limits and per-tool scopes, redacts responses and
audits every request. Speaks HTTP over a unix socket (Linux) or loopback with a
per-run capability token (macOS/Windows).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from evolv.broker import allowlist
from evolv.broker.token import TokenSource, TokenUnavailable
from evolv.security.audit import AuditLog
from evolv.security.redact import redact_object, redact_text

MAX_RESPONSE_BYTES = 2_000_000
DEFAULT_PAGE_LIMIT = 100


@dataclass
class BrokerConfig:
    server: str
    socket_path: Path | None = None
    host: str = "127.0.0.1"
    port: int = 0
    capability: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    extra_groups: tuple[str, ...] = ()
    read_configmaps: bool = True
    rate_per_second: float = 20.0
    burst: int = 40
    # httpx `verify`: an ssl.SSLContext carrying the CA and the client identity,
    # a CA bundle path, or a bare bool for the system store.
    verify: Any = True


class RateLimiter:
    def __init__(self, rate: float, burst: int) -> None:
        self.rate, self.burst, self.tokens, self.last = rate, burst, float(burst), time.monotonic()

    def allow(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class Broker:
    def __init__(
        self,
        cfg: BrokerConfig,
        tokens: TokenSource | None,
        audit: AuditLog,
        run_id: str = "-",
        transport: httpx.AsyncBaseTransport | None = None,
        meter: Any = None,
    ) -> None:
        self.cfg = cfg
        self.tokens = tokens
        self.audit = audit
        self.run_id = run_id
        self.meter = meter
        self.limiter = RateLimiter(cfg.rate_per_second, cfg.burst)
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._server: asyncio.AbstractServer | None = None
        self._tool_scopes: dict[str, list[str]] = {}

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                transport=self._transport, timeout=20.0, verify=self.cfg.verify
            )
        return self._http

    def _audit(self, event: str, **fields) -> bool:
        """Write one line, or report that the log is unwritable.

        The audit log is the evidence for every claim this agent makes, so a broker
        that cannot record a request must not make it: callers refuse on False.
        """
        try:
            self.audit.write(event, run_id=self.run_id, **fields)
            return True
        except OSError:
            return False

    async def handle(
        self, method: str, path: str, headers: dict[str, str], body: bytes, tool: str | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        if self.meter is not None:
            self.meter.broker_request(method)
        if method != "GET":
            return self._deny(405, "only GET is allowed", path, tool, method)
        if self.cfg.socket_path is None:
            if headers.get("x-capability") != self.cfg.capability:
                return self._deny(403, "bad capability token", path, tool)
        if not self.limiter.allow():
            return self._deny(429, "rate limit", path, tool)
        try:
            allowlist.check(
                path, extra_groups=self.cfg.extra_groups, read_configmaps=self.cfg.read_configmaps
            )
        except allowlist.Denied as exc:
            return self._deny(403, str(exc), path, tool)
        if tool is not None:
            declared = self._tool_scopes.get(tool, [])
            try:
                allowlist.check_tool_scope(path, declared)
            except allowlist.Denied as exc:
                return self._deny(403, str(exc), path, tool)
        # Write ahead: a crash mid-request still leaves a record of the attempt.
        if not self._audit("broker.request", method="GET", path=path, tool=tool or ""):
            return self._deny(500, "audit log unwritable; refusing to act unrecorded", path, tool)
        try:
            status, ctype, payload = await self._forward(path, tool)
        except TokenUnavailable as exc:
            self._audit("broker.result", path=path, status=503, error="token unavailable")
            return self._deny(503, f"token unavailable: {exc}", path, tool)
        self._audit("broker.result", path=path, status=status, bytes=len(payload), tool=tool or "")
        return status, {"content-type": ctype}, payload

    def register_tool(self, name: str, api_calls: list[str]) -> None:
        self._tool_scopes[name] = api_calls

    async def _forward(self, path: str, tool: str | None = None) -> tuple[int, str, bytes]:
        assert self.tokens is not None
        token = await self.tokens.get()
        client = await self._client()
        url = f"{self.cfg.server.rstrip('/')}{path}"
        try:
            resp = await client.get(
                url, headers={"Authorization": f"Bearer {token}"}, follow_redirects=False
            )
        except httpx.HTTPError as exc:
            self.audit.write(
                "broker.request",
                run_id=self.run_id,
                method="GET",
                path=path,
                status=0,
                error=str(exc),
            )
            return 502, "application/json", json.dumps({"error": str(exc)}).encode()
        if resp.status_code == 401:
            self.tokens.invalidate()
        raw = resp.content[:MAX_RESPONSE_BYTES]
        ctype = resp.headers.get("content-type", "application/json")
        if "json" in ctype:
            try:
                data = redact_object(resp.json())
                payload = json.dumps(data).encode()
            except ValueError:
                payload = redact_text(raw.decode("utf-8", "replace")).encode()
        else:
            payload = redact_text(raw.decode("utf-8", "replace")).encode()
        return resp.status_code, ctype, payload

    def _deny(
        self, status: int, reason: str, path: str, tool: str | None, method: str = "GET"
    ) -> tuple[int, dict, bytes]:
        self._audit(
            "broker.denied", method=method, path=path, status=status, reason=reason, tool=tool
        )
        return status, {"content-type": "application/json"}, json.dumps({"error": reason}).encode()

    # ---- transport -------------------------------------------------------
    async def start(self) -> str:
        """Start serving. Returns the address the sandbox should use."""
        if self.cfg.socket_path is not None:
            self.cfg.socket_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cfg.socket_path.exists():
                self.cfg.socket_path.unlink()
            self._server = await asyncio.start_unix_server(
                self._on_conn, path=str(self.cfg.socket_path)
            )
            os.chmod(self.cfg.socket_path, 0o600)
            return f"unix://{self.cfg.socket_path}"
        self._server = await asyncio.start_server(self._on_conn, self.cfg.host, self.cfg.port)
        port = self._server.sockets[0].getsockname()[1]
        return f"http://{self.cfg.host}:{port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self.cfg.socket_path and self.cfg.socket_path.exists():
            self.cfg.socket_path.unlink()

    async def _on_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            method, path, _ = request_line.decode().split(" ", 2)
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                k, _, v = line.decode().partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", "0"))
            body = await reader.readexactly(length) if length else b""
            status, hdrs, payload = await self.handle(
                method, path, headers, body, tool=headers.get("x-tool")
            )
            reason = {
                200: "OK",
                403: "Forbidden",
                405: "Method Not Allowed",
                429: "Too Many Requests",
                502: "Bad Gateway",
                503: "Service Unavailable",
            }.get(status, "OK")
            head = f"HTTP/1.1 {status} {reason}\r\n"
            for k, v in hdrs.items():
                head += f"{k}: {v}\r\n"
            head += f"content-length: {len(payload)}\r\nconnection: close\r\n\r\n"
            writer.write(head.encode() + payload)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


def make_broker(
    cfg: BrokerConfig,
    tokens: TokenSource | None,
    audit: AuditLog,
    run_id: str = "-",
    transport: httpx.AsyncBaseTransport | None = None,
    meter: Any = None,
) -> Broker:
    return Broker(cfg, tokens, audit, run_id, transport, meter)


def summarize(data: Any) -> Any:
    """Helper for callers that want a compact view of a list response."""
    if isinstance(data, dict) and "items" in data:
        return {"kind": data.get("kind"), "count": len(data["items"]), "items": data["items"]}
    return data
