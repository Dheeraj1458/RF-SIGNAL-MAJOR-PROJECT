"""HTTP security controls.

* SecurityHeadersMiddleware  - nosniff, frame denial, referrer policy, CSP on API responses
* BodySizeLimitMiddleware    - rejects request bodies above a limit with 413, BEFORE they are
                               parsed (multipart parsing would otherwise spool any size)
* rate_limit(bucket)         - per-client sliding-window limiter for expensive endpoints (429)
* require_api_key            - optional shared key (X-API-Key) for state-changing endpoints;
                               disabled unless API_KEY is configured
* audit(...)                 - structured log line for destructive / heavy actions
* safe_filename(...)         - display-safe basename of an uploaded file
"""

from __future__ import annotations

import hmac
import logging
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import get_settings

audit_log = logging.getLogger("rfsi.audit")

_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_docs = scope["path"].startswith(_DOCS_PATHS)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                extra = {
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    b"cross-origin-resource-policy": b"same-site",
                    b"permissions-policy": b"camera=(), microphone=(), geolocation=()",
                }
                if not is_docs:  # Swagger UI needs its own scripts; API JSON needs nothing
                    extra[b"content-security-policy"] = b"default-src 'none'; frame-ancestors 'none'"
                    extra[b"cache-control"] = b"no-store"
                present = {k.lower() for k, _ in headers}
                headers += [(k, v) for k, v in extra.items() if k not in present]
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodySizeLimitMiddleware:
    """Reject oversized bodies (declared via Content-Length or counted while streaming)."""

    def __init__(
        self, app: ASGIApp, max_json_bytes: int, max_multipart_bytes: int,
        large_paths: dict[str, int] | None = None,
    ) -> None:
        self.app = app
        self.max_json = max_json_bytes
        self.max_multipart = max_multipart_bytes
        # Paths that stream large raw bodies (dataset upload) get their own limit.
        self.large_paths = large_paths or {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        ctype = headers.get(b"content-type", b"").lower()
        limit = self.max_multipart if ctype.startswith(b"multipart/") else self.max_json
        limit = self.large_paths.get(scope["path"], limit)
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    await _reject(send, limit)
                    return
            except ValueError:
                await _reject(send, limit, status.HTTP_400_BAD_REQUEST, "Invalid Content-Length")
                return

        received = 0

        async def limited_receive() -> Message:
            # Chunked bodies without Content-Length: count while streaming. The exception
            # surfaces during body parsing and FastAPI turns it into a 413 response.
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                        f"Request body exceeds {limit // 1024} KB limit")
            return message

        await self.app(scope, limited_receive, send)


async def _reject(send: Send, limit: int, code: int = 413, text: str | None = None) -> None:
    body = ('{"detail":"%s"}' % (text or f"Request body exceeds {limit // 1024} KB limit")).encode()
    await send({"type": "http.response.start", "status": code,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class RateLimiter:
    """In-memory sliding-window limiter, keyed by (bucket, client). Single-process only."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, bucket: str, client: str, limit: int, window_s: float = 60.0) -> float | None:
        """Record a hit; return seconds to wait if over the limit, else None."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[(bucket, client)]
            while q and now - q[0] >= window_s:
                q.popleft()
            if len(q) >= limit:
                return max(window_s - (now - q[0]), 0.0)
            q.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def _client_id(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def rate_limit(bucket: str) -> Callable:
    """Dependency: `inference` (predictions/analysis) or `heavy` (train/ingest/calibrate/split)."""

    def dependency(request: Request) -> None:
        s = get_settings()
        if not s.rate_limit_enabled:
            return
        limit = s.rate_limit_inference_per_minute if bucket == "inference" else s.rate_limit_heavy_per_minute
        wait = limiter.check(bucket, _client_id(request), limit)
        if wait is not None:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Rate limit exceeded for {bucket} requests; retry in {int(wait) + 1} s",
                headers={"Retry-After": str(int(wait) + 1)},
            )

    return dependency


def require_api_key(request: Request) -> None:
    """Enforced only when API_KEY is configured. Constant-time comparison."""
    configured = get_settings().api_key
    if configured is None:
        return
    supplied = request.headers.get("x-api-key", "")
    if not hmac.compare_digest(supplied.encode(), configured.get_secret_value().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")


def audit(request: Request, action: str, **details: object) -> None:
    safe = " ".join(f"{k}={_one_line(v)}" for k, v in details.items())
    audit_log.info("action=%s client=%s %s", action, _client_id(request), safe)


def _one_line(v: object) -> str:
    return re.sub(r"[\r\n\t]", " ", str(v))[:200]


_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]")


def safe_filename(name: str | None, max_len: int = 120) -> str:
    """Basename only, control/special characters replaced; never used as a filesystem path."""
    base = re.split(r"[\\/]", name or "")[-1].strip()
    base = _UNSAFE.sub("_", base)[:max_len]
    return base or "upload"


# Convenience bundles for route decorators
WRITE = [Depends(require_api_key)]
HEAVY = [Depends(require_api_key), Depends(rate_limit("heavy"))]
INFERENCE = [Depends(rate_limit("inference"))]
