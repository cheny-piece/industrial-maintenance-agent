"""Safe, stable failure categories for model calls; never store response bodies."""

from __future__ import annotations

import httpx


def retryable(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in (408, 429) or status >= 500
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError))


def failure_detail(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.TransportError):
        return "transport_error"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "invalid_model_response"
    return "unknown_model_error"


def chained_failure_detail(exc: Exception) -> str | None:
    return failure_detail(exc.__cause__) if str(exc) == "llm_failed" and exc.__cause__ else None
