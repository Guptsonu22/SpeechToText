"""
Microservice Security, Gateway Authentication, Multi-Tenant Isolation & WebSocket Ticket Guards
==============================================================================================
Provides industry-standard boundaries for running BoardMeet STT as a standalone internal
microservice behind BoardMeet's API gateway / proxy (or direct ticket-authenticated browser WS):

- Gateway Token (`X-Service-Token`) and optional replay-protected HMAC (`X-Service-Timestamp` +
  `X-Service-Signature`) verification with constant-time comparison.
- Built-in HS256 JWT verifier (`Authorization: Bearer <jwt>`) rejecting `alg=none`, validating
  signature, `exp`, `nbf`, optional `iss`/`aud`, and `org_id` claim vs header spoofing.
- Multi-tenant `TenantContext` (`org_id`, `user_id`, `role`) + strict `org_filter()` scoping.
- Strict `meeting_id` / `org_id` path-traversal & control-char validation.
- Single-use HMAC-signed ephemeral WebSocket tickets (`POST /api/meetings/{id}/ws-ticket`).
- WebSocket `Origin` (anti-CSWSH) validation rejecting untrusted origins before `accept()`.
- Safe error correlation ID masking to avoid leaking internal stack paths in production.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlparse

from fastapi import HTTPException, Request, WebSocket, status

from boardmeet_stt.core.config import settings

logger = logging.getLogger("boardmeet_stt.security")

# Strict identifier patterns (blocks '..', '/', '\', NUL bytes, whitespace abuse)
_STRICT_MEETING_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")
_LEGACY_SAFE_MEETING_ID_RE = re.compile(r"^[A-Za-z0-9 _-]{3,80}$")
_ORG_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_HMAC_MAX_SKEW_SEC = 300.0
_JWT_CLOCK_SKEW_SEC = 30.0
_MAX_SPENT_TICKETS = 10_000

# Process-local fallback secret used ONLY for dev WS tickets if no secret is set in env
_PROCESS_EPHEMERAL_SECRET = secrets.token_hex(32)


@dataclass(frozen=True)
class TenantContext:
    """Resolved authenticated caller and tenant scope for REST and WebSocket requests."""

    org_id: str
    user_id: Optional[str] = None
    role: str = "service"
    auth_method: str = "dev_bypass"
    explicit_org: bool = False


class _TicketReplayStore:
    """Thread-safe single-use `jti` replay cache bounded to `_MAX_SPENT_TICKETS` entries."""

    def __init__(self, max_entries: int = _MAX_SPENT_TICKETS) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._spent: Dict[str, float] = {}

    def consume_once(self, jti: str, expires_at: float) -> bool:
        """
        Atomically mark `jti` as spent.
        Returns True if unused until now; False if already replayed.
        """
        now = time.time()
        with self._lock:
            if len(self._spent) >= self._max_entries:
                # Purge expired first; if still full, evict earliest-expiring entries.
                expired = [k for k, exp in self._spent.items() if exp < now]
                for k in expired:
                    self._spent.pop(k, None)
                if len(self._spent) >= self._max_entries:
                    oldest = sorted(self._spent.items(), key=lambda item: item[1])[
                        : max(1, len(self._spent) // 4)
                    ]
                    for k, _ in oldest:
                        self._spent.pop(k, None)

            if jti in self._spent:
                return False
            self._spent[jti] = expires_at
            return True

    def clear(self) -> None:
        """Reset spent ticket cache (intended for unit tests)."""
        with self._lock:
            self._spent.clear()


_TICKET_REPLAY_STORE = _TicketReplayStore()


def clear_ws_ticket_replay_cache() -> None:
    """Reset the in-memory WebSocket ticket replay store (for test isolation)."""
    _TICKET_REPLAY_STORE.clear()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    if not data or not isinstance(data, str):
        raise ValueError("Empty base64url segment")
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def validate_org_id(org_id: str) -> str:
    """Ensure organization/tenant ID is safe and non-empty."""
    if not isinstance(org_id, str) or not _ORG_ID_RE.fullmatch(org_id):
        raise ValueError("Invalid org_id format; allowed: 1-64 chars matching [A-Za-z0-9_-].")
    return org_id


def validate_meeting_id(meeting_id: str, *, allow_spaces: bool = False) -> str:
    """
    Validate meeting_id against strict safe characters, preventing traversal (`..`, `/`, `\\`)
    and control/NUL byte injection.
    """
    if not isinstance(meeting_id, str) or not meeting_id:
        raise ValueError("meeting_id must be a non-empty string.")
    if ".." in meeting_id or "/" in meeting_id or "\\" in meeting_id or "\x00" in meeting_id:
        raise ValueError("meeting_id contains forbidden path or control characters.")
    if meeting_id != meeting_id.strip():
        raise ValueError("meeting_id must not have leading or trailing whitespace.")

    pattern = _LEGACY_SAFE_MEETING_ID_RE if allow_spaces else _STRICT_MEETING_ID_RE
    if not pattern.fullmatch(meeting_id):
        allowed = "[A-Za-z0-9 _-]" if allow_spaces else "[A-Za-z0-9_-]"
        raise ValueError(f"Invalid meeting_id; expected 3-80 chars matching {allowed}.")
    return meeting_id


def require_valid_meeting_id(meeting_id: str, *, allow_spaces: bool = False) -> str:
    """HTTP-friendly meeting_id check raising 400 Bad Request on invalid identifiers."""
    try:
        return validate_meeting_id(meeting_id, allow_spaces=allow_spaces)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def org_filter(ctx: Optional[TenantContext], base_query: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Attach `org_id` filter to MongoDB queries whenever service auth is active or an explicit
    tenant context was supplied, preventing cross-tenant reads/updates (IDOR).
    """
    query = dict(base_query) if base_query else {}
    if ctx is None:
        return query
    if settings.REQUIRE_SERVICE_AUTH or ctx.explicit_org:
        query["org_id"] = ctx.org_id
    return query


def _sanitize_header_text(value: Optional[str], max_len: int = 128) -> Optional[str]:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_len or any(ord(ch) < 32 for ch in cleaned):
        return None
    return cleaned


def _get_header(headers: Mapping[str, str], name: str) -> Optional[str]:
    """Case-insensitive header lookup supporting Starlette Headers or plain dicts."""
    val = headers.get(name)
    if val is not None:
        return val
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def verify_hs256_jwt(token: str, secret: str) -> Dict[str, Any]:
    """
    Verify an HS256 JWT signed by BoardMeet's auth service using constant-time HMAC comparison.
    Rejects `alg=none`, unsupported algorithms, missing/expired `exp`, and invalid claims.
    """
    parts = token.split(".")
    if len(parts) != 3:
        raise PermissionError("Malformed Bearer JWT")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        presented_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise PermissionError("Invalid JWT encoding") from exc

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise PermissionError("Invalid JWT structure")

    alg = header.get("alg")
    if alg != "HS256" or settings.JWT_ALGORITHM.upper() != "HS256":
        raise PermissionError("Unsupported or forbidden JWT algorithm")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(presented_sig, expected_sig):
        raise PermissionError("Invalid JWT signature")

    now = time.time()
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        raise PermissionError("JWT missing numeric exp claim")
    if now - _JWT_CLOCK_SKEW_SEC > float(exp):
        raise PermissionError("JWT has expired")

    nbf = payload.get("nbf")
    if nbf is not None:
        if not isinstance(nbf, (int, float)) or now + _JWT_CLOCK_SKEW_SEC < float(nbf):
            raise PermissionError("JWT not valid yet")

    if settings.JWT_ISSUER and payload.get("iss") != settings.JWT_ISSUER:
        raise PermissionError("Invalid JWT issuer")

    if settings.JWT_AUDIENCE:
        aud = payload.get("aud")
        aud_list = aud if isinstance(aud, list) else [aud]
        if settings.JWT_AUDIENCE not in aud_list:
            raise PermissionError("Invalid JWT audience")

    return payload


def _verify_gateway_hmac(
    *,
    secret: str,
    timestamp_hdr: Optional[str],
    signature_hdr: Optional[str],
    method: str,
    path: str,
    org_id: str,
) -> bool:
    """Verify optional gateway request signature `HMAC-SHA256(ts.METHOD.path.org_id)`."""
    if not timestamp_hdr or not signature_hdr:
        return False
    try:
        ts = float(timestamp_hdr)
    except ValueError:
        return False

    if abs(time.time() - ts) > _HMAC_MAX_SKEW_SEC:
        return False

    sig_hex = signature_hdr.strip()
    if sig_hex.lower().startswith("sha256="):
        sig_hex = sig_hex.split("=", 1)[1].strip()

    canonical = f"{timestamp_hdr.strip()}.{method.upper()}.{path}.{org_id}".encode("utf-8")
    expected_hex = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig_hex.lower(), expected_hex.lower())


def authenticate_request_headers(
    headers: Mapping[str, str],
    *,
    method: str = "GET",
    path: str = "/",
) -> TenantContext:
    """
    Shared credential & tenant resolver for HTTP routers and gateway-proxied WebSockets.

    Credential precedence:
    1. `Authorization: Bearer <HS256 JWT>` (verified against `JWT_SECRET_KEY`)
    2. `X-Service-Token` / HMAC `X-Service-Signature` (verified against `SERVICE_AUTH_SECRET`)
    3. Dev bypass ONLY when `REQUIRE_SERVICE_AUTH=False` and no invalid credential was sent
    """
    header_org_raw = _get_header(headers, "X-Org-Id")
    header_org: Optional[str] = None
    if header_org_raw is not None:
        try:
            header_org = validate_org_id(header_org_raw.strip())
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    user_id = _sanitize_header_text(_get_header(headers, "X-User-Id"))
    role = _sanitize_header_text(_get_header(headers, "X-User-Role"), max_len=64) or "service"

    auth_header = _get_header(headers, "Authorization")
    service_token = _get_header(headers, settings.SERVICE_AUTH_HEADER)
    hmac_sig = _get_header(headers, "X-Service-Signature")
    hmac_ts = _get_header(headers, "X-Service-Timestamp")

    # 1. Bearer JWT Path
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Malformed Authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not settings.JWT_SECRET_KEY:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer JWT authentication is not configured",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            claims = verify_hs256_jwt(parts[1].strip(), settings.JWT_SECRET_KEY)
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        claim_org_raw = claims.get("org_id") or claims.get("tenant_id")
        if claim_org_raw is not None:
            try:
                claim_org = validate_org_id(str(claim_org_raw))
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Invalid org_id claim: {exc}",
                ) from exc
            if header_org and header_org != claim_org:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="X-Org-Id header does not match authenticated token organization.",
                )
            resolved_org = claim_org
        else:
            resolved_org = header_org or validate_org_id(settings.DEFAULT_ORG_ID)

        jwt_sub = _sanitize_header_text(str(claims["sub"])) if claims.get("sub") is not None else user_id
        jwt_role = _sanitize_header_text(str(claims["role"]), max_len=64) if claims.get("role") is not None else role
        return TenantContext(
            org_id=resolved_org,
            user_id=jwt_sub,
            role=jwt_role or "user",
            auth_method="jwt_bearer",
            explicit_org=True,
        )

    # 2. Gateway Shared Secret / HMAC Signature Path
    if service_token is not None or hmac_sig is not None:
        if not settings.SERVICE_AUTH_SECRET:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Gateway service secret is not configured",
            )
        resolved_org = header_org or validate_org_id(settings.DEFAULT_ORG_ID)

        if hmac_sig is not None:
            if not _verify_gateway_hmac(
                secret=settings.SERVICE_AUTH_SECRET,
                timestamp_hdr=hmac_ts,
                signature_hdr=hmac_sig,
                method=method,
                path=path,
                org_id=resolved_org,
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired gateway HMAC signature",
                )
            if service_token is not None and not hmac.compare_digest(
                service_token.strip(), settings.SERVICE_AUTH_SECRET
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid service authentication token",
                )
            auth_method = "service_hmac"
        else:
            if not service_token or not hmac.compare_digest(
                service_token.strip(), settings.SERVICE_AUTH_SECRET
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid service authentication token",
                )
            auth_method = "service_token"

        return TenantContext(
            org_id=resolved_org,
            user_id=user_id,
            role=role,
            auth_method=auth_method,
            explicit_org=True,
        )

    # 3. Unauthenticated Path -> Fail Closed when REQUIRE_SERVICE_AUTH=True
    if settings.REQUIRE_SERVICE_AUTH:
        if not (settings.SERVICE_AUTH_SECRET or settings.JWT_SECRET_KEY):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service authentication is enabled but no gateway/JWT secret is configured.",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials (X-Service-Token or Bearer JWT).",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 4. Standalone Dev Mode Bypass (REQUIRE_SERVICE_AUTH=False)
    return TenantContext(
        org_id=header_org or validate_org_id(settings.DEFAULT_ORG_ID),
        user_id=user_id,
        role=role if header_org or user_id else "dev",
        auth_method="dev_bypass",
        explicit_org=header_org is not None,
    )


async def verify_gateway_request(request: Request) -> TenantContext:
    """FastAPI router dependency resolving caller auth & multi-tenant org context."""
    ctx = authenticate_request_headers(
        request.headers,
        method=request.method,
        path=request.url.path,
    )
    request.state.tenant = ctx
    return ctx


def _get_ws_ticket_secret() -> str:
    return (
        settings.WS_TICKET_SECRET
        or settings.SERVICE_AUTH_SECRET
        or settings.JWT_SECRET_KEY
        or _PROCESS_EPHEMERAL_SECRET
    )


def issue_ws_ticket(ctx: TenantContext, meeting_id: str) -> Dict[str, Any]:
    """
    Mint a short-lived, HMAC-signed, single-use WebSocket ticket bound to `(org_id, meeting_id)`.
    NOTE: Replay protection uses an in-memory store, matching `--workers 1` live WS execution.
    """
    validated_mid = validate_meeting_id(meeting_id, allow_spaces=False)
    ttl = max(10, min(int(settings.WS_TICKET_TTL_SEC), 600))
    now = int(time.time())
    exp = now + ttl
    payload = {
        "jti": secrets.token_urlsafe(16),
        "mid": validated_mid,
        "org": ctx.org_id,
        "sub": ctx.user_id,
        "role": ctx.role,
        "iat": now,
        "exp": exp,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        _get_ws_ticket_secret().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    ticket = f"{payload_b64}.{_b64url_encode(sig)}"
    return {
        "ticket": ticket,
        "meeting_id": validated_mid,
        "org_id": ctx.org_id,
        "expires_at": exp,
        "ttl_seconds": ttl,
    }


def consume_ws_ticket(ticket: str, *, expected_meeting_id: str) -> TenantContext:
    """Validate signature, expiration, meeting binding, and consume ticket single-use `jti`."""
    parts = ticket.strip().split(".")
    if len(parts) != 2:
        raise PermissionError("Malformed WebSocket ticket")

    payload_b64, sig_b64 = parts
    try:
        presented_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise PermissionError("Invalid WebSocket ticket encoding") from exc

    expected_sig = hmac.new(
        _get_ws_ticket_secret().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(presented_sig, expected_sig):
        raise PermissionError("Invalid WebSocket ticket signature")

    if not isinstance(payload, dict):
        raise PermissionError("Invalid WebSocket ticket payload")

    now = time.time()
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or now > float(exp):
        raise PermissionError("WebSocket ticket has expired")

    if payload.get("mid") != expected_meeting_id:
        raise PermissionError("WebSocket ticket does not match meeting_id")

    jti = payload.get("jti")
    if not isinstance(jti, str) or len(jti) < 8:
        raise PermissionError("WebSocket ticket missing valid jti")

    try:
        org_id = validate_org_id(str(payload.get("org") or ""))
    except ValueError as exc:
        raise PermissionError(f"Invalid ticket organization: {exc}") from exc

    if not _TICKET_REPLAY_STORE.consume_once(jti, float(exp)):
        raise PermissionError("WebSocket ticket has already been used")

    return TenantContext(
        org_id=org_id,
        user_id=_sanitize_header_text(payload.get("sub")),
        role=_sanitize_header_text(payload.get("role"), max_len=64) or "user",
        auth_method="ws_ticket",
        explicit_org=True,
    )


def _normalize_origin(origin: str) -> str:
    parsed = urlparse(origin.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def is_ws_origin_allowed(origin: Optional[str]) -> bool:
    """
    Validate WebSocket `Origin` against configured `CORS_ORIGINS` (anti-CSWSH).
    Never accepts wildcard `'*'` on WebSockets.
    """
    if not origin:
        return False
    norm = _normalize_origin(origin)
    if not norm:
        return False

    allowed = {
        _normalize_origin(o)
        for o in settings.CORS_ORIGINS
        if o and o.strip() != "*"
    }
    if settings.APP_ENV.lower() != "production":
        allowed.update({"http://testserver", "https://testserver"})

    return norm in allowed


def authenticate_websocket(websocket: WebSocket, meeting_id: str) -> TenantContext:
    """
    Validate WebSocket handshake before `websocket.accept()`:
    1. Strict `meeting_id` regex check (`^[A-Za-z0-9_-]{3,80}$`).
    2. Anti-CSWSH `Origin` validation whenever `Origin` header is present (or always when `ENFORCE_WS_ORIGIN`).
    3. Single-use `?ticket=` or gateway auth headers (`X-Service-Token` / `Bearer JWT`).
    """
    try:
        validated_mid = validate_meeting_id(meeting_id, allow_spaces=False)
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc

    origin = _get_header(websocket.headers, "Origin")
    if origin is not None and not is_ws_origin_allowed(origin):
        raise PermissionError("WebSocket Origin is not allowed")

    ticket = websocket.query_params.get("ticket")
    if ticket:
        ctx = consume_ws_ticket(ticket, expected_meeting_id=validated_mid)
        header_org_raw = _get_header(websocket.headers, "X-Org-Id")
        if header_org_raw:
            header_org = validate_org_id(header_org_raw.strip())
            if header_org != ctx.org_id:
                raise PermissionError("X-Org-Id header does not match WebSocket ticket")
        if settings.ENFORCE_WS_ORIGIN and origin is None:
            raise PermissionError("Missing WebSocket Origin header")
        return ctx

    auth_hdr = _get_header(websocket.headers, "Authorization")
    svc_hdr = _get_header(websocket.headers, settings.SERVICE_AUTH_HEADER)
    sig_hdr = _get_header(websocket.headers, "X-Service-Signature")
    if auth_hdr or svc_hdr or sig_hdr:
        try:
            return authenticate_request_headers(
                websocket.headers,
                method="GET",
                path=websocket.url.path,
            )
        except HTTPException as exc:
            raise PermissionError(exc.detail) from exc

    if settings.REQUIRE_SERVICE_AUTH:
        raise PermissionError("WebSocket requires an ephemeral ticket or gateway authentication")

    if settings.ENFORCE_WS_ORIGIN and origin is None:
        raise PermissionError("Missing WebSocket Origin header")

    header_org_raw = _get_header(websocket.headers, "X-Org-Id")
    header_org: Optional[str] = None
    if header_org_raw:
        try:
            header_org = validate_org_id(header_org_raw.strip())
        except ValueError as exc:
            raise PermissionError(str(exc)) from exc

    return TenantContext(
        org_id=header_org or validate_org_id(settings.DEFAULT_ORG_ID),
        user_id=_sanitize_header_text(_get_header(websocket.headers, "X-User-Id")),
        role="dev",
        auth_method="dev_bypass",
        explicit_org=header_org is not None,
    )


def safe_error_detail(exc: Exception, public_message: str) -> str:
    """
    Log full exception server-side with a short correlation ID and return a sanitized error
    detail safe for HTTP/WS clients without exposing filesystem paths or tracebacks.
    """
    err_id = secrets.token_hex(6)
    logger.error(f"[{err_id}] {public_message}: {exc}", exc_info=True)
    return f"{public_message} (ref: {err_id})"
