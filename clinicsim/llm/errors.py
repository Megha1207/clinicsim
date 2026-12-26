"""Classify provider errors and describe them safely for storage.

`infra_error_kind` decides how a failed run is recorded; `describe_error` builds the stored
message: the error type, HTTP status and the useful parts of the response body (status,
message, quota ids), trimmed and with anything key-like redacted. Request and response
headers are never read into the message.
"""

from __future__ import annotations

import os
import re
from typing import Any

from clinicsim.llm.pacing import retry_after_seconds

# A 429 asking for a longer wait than this (e.g. a daily quota) is not retried, and counts
# as an exhausted quota rather than a passing rate limit.
MAX_RETRY_WAIT_SECONDS = 120.0
MAX_ERROR_CHARS = 300
KEY_ENV_VARS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY")
# Infra error kinds that mean the model cannot serve requests for now; several in a row trip
# the circuit breaker.
OUTAGE_KINDS = frozenset({"unavailable", "quota"})

# Each pattern's last group, or the whole match if it has no group, is replaced.
_REDACTIONS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),  # Google API keys
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),  # OpenAI / Anthropic keys
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),  # Groq keys
    re.compile(r"(?i)\bbearer\s+([^\s\"',]+)"),
    re.compile(r"(?i)[?&](?:key|api_key|apikey|access_token|token)=([^&\s\"']+)"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|x-goog-api-key|authorization|token|secret)[\"']?\s*[:=]\s*"
        r"[\"']?([^\s\"',}]+)"
    ),
    # Any other long token: letters and digits mixed, as keys are (not words like quota ids).
    re.compile(
        r"(?<![A-Za-z0-9_\-])(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{32,}"
    ),
)


def _redact(pattern: re.Pattern[str], text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if not pattern.groups:
            return "[redacted]"
        start, end = match.span(pattern.groups)
        whole = match.group(0)
        offset = match.start()
        return whole[: start - offset] + "[redacted]" + whole[end - offset :]

    return pattern.sub(replace, text)


def infra_error_kind(exc: BaseException) -> str | None:
    """Classify a provider exception as an infrastructure failure, or None if it is not one.

    Kinds: timeout (an HTTP timeout, or the run passed its wall-clock limit), quota (a
    429 that will not clear soon: daily quota, no credits, or a
    retry-after beyond MAX_RETRY_WAIT_SECONDS), rate_limit (any other 429), unavailable (503)
    and api_error (any other API error, e.g. a 400 or 500). They are excluded from the
    metrics; anything else is a bug in the harness and must surface.
    """
    import anthropic
    import openai

    from clinicsim.llm.calls import RunTimeout

    if isinstance(exc, RunTimeout):
        return "timeout"
    for sdk in (openai, anthropic):
        if isinstance(exc, sdk.APITimeoutError):
            return "timeout"
        if isinstance(exc, sdk.RateLimitError):
            return "quota" if is_exhausted_quota(exc) else "rate_limit"
        if isinstance(exc, sdk.APIStatusError) and exc.status_code == 503:
            return "unavailable"
        if isinstance(exc, sdk.APIError):
            return "api_error"
    return None


def is_exhausted_quota(exc: Any) -> bool:
    """A 429 that retrying within the run cannot fix."""
    wait = retry_after_seconds(exc)
    if wait is not None and wait > MAX_RETRY_WAIT_SECONDS:
        return True
    error = _error_object(getattr(exc, "body", None))
    if str(getattr(exc, "code", "") or error.get("code", "")) == "insufficient_quota":
        return True
    return any("perday" in q.lower() for q in _quota_ids(error))


def describe_error(exc: BaseException) -> str:
    """`Type: HTTP status - details` (or `Type: message` without a status), trimmed to
    MAX_ERROR_CHARS and redacted."""
    head = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        head += f": HTTP {status}"
    body = getattr(exc, "body", None)
    detail = _body_summary(body) if body is not None else ""
    if not detail:
        message = str(getattr(exc, "message", None) or exc)
        # The SDK's message for a status error is just "Error code: N"; the head says that.
        detail = "" if re.fullmatch(r"Error code: \d+", message.strip()) else message
        if not detail and isinstance(status, int):
            detail = "(no error details in the response body)"
    if not detail:
        return clean_error(head)
    return clean_error(f"{head} - {detail}" if isinstance(status, int) else f"{head}: {detail}")


def clean_error(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    """Redact key-like strings, collapse whitespace and trim."""
    for name in KEY_ENV_VARS:
        value = os.environ.get(name)
        if value and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    for pattern in _REDACTIONS:
        text = _redact(pattern, text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _error_object(body: Any) -> dict[str, Any]:
    """The `error` object of a body that may be a dict, a wrapped dict or a list (Gemini)."""
    if isinstance(body, list):
        body = body[0] if body else None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    return body if isinstance(body, dict) else {}


def _quota_ids(error: dict[str, Any]) -> list[str]:
    ids = []
    details = error.get("details")
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("QuotaFailure"):
            for violation in detail.get("violations") or []:
                if isinstance(violation, dict) and violation.get("quotaId"):
                    ids.append(str(violation["quotaId"]))
    return ids


def _body_summary(body: Any) -> str:
    error = _error_object(body)
    if not error:
        return str(body) if isinstance(body, str) else ""
    # Numeric codes only repeat the HTTP status; string codes (e.g. insufficient_quota) help.
    parts = [
        str(error[key])
        for key in ("status", "code", "type")
        if isinstance(error.get(key), str) and error[key]
    ]
    # Quota ids go before the message: providers' messages are long, and the stored error
    # is trimmed, so an id after them was cut off; the id says which limit (per minute or
    # per day) was hit.
    quotas = _quota_ids(error)
    if quotas:
        parts.append("quota: " + ", ".join(quotas))
    if error.get("message"):
        parts.append(str(error["message"]))
    return " - ".join(dict.fromkeys(parts))  # drop repeats, keep order
