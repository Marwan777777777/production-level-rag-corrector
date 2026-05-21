"""
Middleware — API Security + Structured Request Logging
=======================================================

Stack (added in reverse order, execute in forward order):
  1. CORSMiddleware — handles preflight, origin validation
  2. APIKeyMiddleware — validates X-API-Key header (bypass public paths)
  3. RequestLoggingMiddleware — structured JSON log with request_id, duration

Error handling:
  - 401 for invalid API key
  - Request logging includes all details for debugging
"""

import logging
import time
import uuid
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from app.config import get_settings


logger = logging.getLogger(__name__)
settings = get_settings()


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Validates X-API-Key header on protected routes.

    Bypasses public paths: /health, /ready, /docs, /metrics, etc.
    Bypasses OPTIONS requests (CORS preflight).
    Returns 401 Unauthorized if key missing or invalid.
    """

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        super().__init__(app)
        self._api_key = api_key

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Bypass CORS preflight requests
        if request.method == "OPTIONS":
            return await call_next(request)

        # Public paths bypass auth
        if request.url.path in settings.public_paths:
            return await call_next(request)

        # Extract API key from header
        provided_key = request.headers.get("X-API-Key", "").strip()

        if not provided_key or provided_key != self._api_key:
            logger.warning(
                "Invalid or missing API key",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                    "client": request.client.host if request.client else "unknown",
                },
            )
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Invalid or missing X-API-Key header",
                    "error_code": "UNAUTHORIZED",
                },
            )

        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Structured request/response logging with request_id tracking.

    Logs all requests with:
    - request_id (UUID, added to response header)
    - method, path
    - status_code
    - duration_ms
    - client IP
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        start_time = time.perf_counter()

        try:
            response = await call_next(request)

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.error(
                "Request failed with exception",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": round(duration_ms, 2),
                    "client": request.client.host if request.client else "unknown",
                    "error": str(e),
                },
                exc_info=True,
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "HTTP request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
                "client": request.client.host if request.client else "unknown",
            },
        )

        response.headers["X-Request-Id"] = request_id

        return response