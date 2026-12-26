"""Chat Completions adapter for OpenAI-compatible endpoints (provider `openai_compat`).

Uses the `openai` SDK with another base URL and API key. Each endpoint is registered in
ENDPOINTS under the prefix used in model specs, e.g. `gemini/gemini-3.8-flash`. Specs split on
the first slash only, since some model ids contain one (`groq/openai/gpt-oss-120b`).

Gemini (https://aistudio.google.com/docs/openai, checked 2026-11-04):
- tools use the Chat Completions `{"type": "function", "function": {...}}` shape;
- `reasoning_effort` maps to the model's thinking level; it cannot turn thinking off on
  Gemini 3 models;
- no max-tokens or seed parameter is documented, so none is sent.

Groq (https://console.groq.com/docs/openai, /docs/reasoning, /docs/tool-use,
/docs/rate-limits, checked 2026-11-04):
- base URL https://api.groq.com/openai/v1; `logprobs`, `logit_bias`, `top_logprobs`,
  `messages[].name` and `n` other than 1 are rejected with a 400 (none is sent);
- tools use the same Chat Completions shape; openai/gpt-oss-120b supports tool use but not
  parallel tool calls (`parallel_tool_calls` is not sent);
- `reasoning_effort` is low, medium or high for GPT-OSS; reasoning comes back in the
  message's `reasoning` field and is replayed with the rest of the message;
- a 429 carries `retry-after` in seconds; `x-ratelimit-*` headers report the daily request
  and per-minute token budgets (not read: the retry-after hint is enough).

Ollama (https://docs.ollama.com/api/openai-compatibility, checked 2026-11-04), local only:
- base URL http://localhost:11434/v1/; the SDK needs some API key, which Ollama ignores;
- `tools` are supported, `tool_choice` is not (so it is not sent); `reasoning_effort` takes
  model-defined names, so it is optional and sent unchecked when given;
- if nothing is listening there, the call fails at once with an LLMConfigError saying
  Ollama is not running, instead of an infra_error per run.

Gemma (gemini/gemma-4-26b-a4b-it, observed 2026-12-26): even with reasoning effort `none` it
sometimes writes its reasoning into the message content as `<thought>...</thought>`. For
Gemma models those blocks (and an unclosed one, cut off at the end) are removed from the
content before anything else sees it: the agent's text, the stored call and the replayed
message all get the cleaned content.

The assistant message of each response is replayed unchanged on the next request (extra
fields included, so any provider-specific data such as thought signatures survives).

Every request has an explicit timeout (`calls.request_timeout()`: at most 120 s, and never
past the run's wall-clock deadline). The SDK's default of 600 s per read let one request that
Gemini accepted but never answered block a run for half an hour.

The SDK's own retries are turned off: this adapter retries itself, so that every attempt
passes through the `--rpm` limiter, is reported as a progress event, and stops at the run's
deadline, and a retry-after hint is honoured however the server
sends it (header or google.rpc.RetryInfo body). 5xx responses (e.g. a 503 "model is
overloaded") are retried for about two minutes, since such outages often last that long;
400-type errors other than 429 are never retried, and neither is a 429 for an exhausted quota
(a per-day limit, no credits, or a retry-after beyond MAX_RETRY_WAIT_SECONDS).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from clinicsim.core.trace import TokenUsage
from clinicsim.llm import calls as llm_calls
from clinicsim.llm.base import (
    AssistantTurn,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    Message,
    ToolResults,
    UserText,
)
from clinicsim.llm.catalog import CATALOGS
from clinicsim.llm.errors import MAX_RETRY_WAIT_SECONDS, describe_error, is_exhausted_quota
from clinicsim.llm.openai_model import parse_arguments
from clinicsim.llm.pacing import RateLimiter, retry_after_seconds

PROVIDER = "openai_compat"
RATE_LIMIT_RETRIES = 3
BACKOFF_SECONDS = 2.0  # 429s and connection errors; doubled per attempt without a hint
CONNECTION_RETRIES = 2  # incl. timeouts, which have already waited a long time
# 5xx responses: waits of 4, 8, 16, 32 and 60 s, about two minutes in all.
SERVER_ERROR_RETRIES = 5
SERVER_BACKOFF_SECONDS = 4.0
MAX_SERVER_BACKOFF_SECONDS = 60.0
# A complete <thought> block, or an unclosed one running to the end of the content.
_THOUGHT_BLOCK = re.compile(r"<thought>.*?(?:</thought>|\Z)", re.DOTALL | re.IGNORECASE)

__all__ = ["MAX_RETRY_WAIT_SECONDS", "OpenAICompatChatModel"]


@dataclass(frozen=True)
class Endpoint:
    name: str  # the prefix in model specs
    base_url: str
    api_key_env: str | None  # None: no key (a local server)
    docs: str
    local: bool = False  # runs on this machine: a refused connection means it is not running
    effort_required: bool = True  # False: model-defined efforts, optional and unchecked
    sends_tool_choice: bool = True
    start_hint: str = ""  # local endpoints: how to start the server
    pull_hint: str = ""  # local endpoints: how to fetch a missing model ({model})


ENDPOINTS: dict[str, Endpoint] = {
    "gemini": Endpoint(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GEMINI_API_KEY",
        docs="https://aistudio.google.com/docs/openai",
    ),
    "groq": Endpoint(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        docs="https://console.groq.com/docs/openai",
    ),
    "ollama": Endpoint(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key_env=None,
        docs="https://docs.ollama.com/api/openai-compatibility",
        local=True,
        effort_required=False,
        sends_tool_choice=False,
        start_hint="start it with `ollama serve` (or open the Ollama app)",
        pull_hint="fetch it with `ollama pull {model}`",
    ),
}


_FINISH_REASONS = {
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "stop": "end_turn",
    "length": "max_tokens",
    "content_filter": "content_filter",
}


class OpenAICompatChatModel:
    provider = PROVIDER

    def __init__(
        self,
        endpoint: Endpoint,
        model_id: str,
        *,
        reasoning_effort: str | None,
        client: Any = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        require_effort: bool = True,  # False only for `clinicsim ping`
    ) -> None:
        if not reasoning_effort and endpoint.effort_required and require_effort:
            raise LLMConfigError(f"{endpoint.name}/{model_id} needs an explicit reasoning effort")
        info = CATALOGS.get(endpoint.name, {}).get(model_id)
        if info and reasoning_effort and reasoning_effort not in info.reasoning_efforts:
            raise LLMConfigError(
                f"{endpoint.name}/{model_id} does not support reasoning effort "
                f"{reasoning_effort!r}; its documented values are "
                f"{', '.join(info.reasoning_efforts)}"
            )
        self.endpoint = endpoint
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self.limiter = limiter
        self._sleep = sleep
        # Replay raw messages only to the same endpoint that produced them.
        self.source = f"{PROVIDER}:{endpoint.name}"
        if client is None:
            if endpoint.api_key_env is None:
                key = endpoint.name  # required by the SDK, ignored by the server
            else:
                key = os.environ.get(endpoint.api_key_env) or ""
                if not key:
                    raise LLMConfigError(
                        f"{endpoint.api_key_env} is not set ({endpoint.name} models)"
                    )
            import openai

            client = openai.OpenAI(
                api_key=key,
                base_url=endpoint.base_url,
                max_retries=0,
                timeout=llm_calls.http_timeout(llm_calls.REQUEST_TIMEOUT_SECONDS),
            )
        self._client = client

    def settings(self) -> dict[str, str]:
        return describe(self.endpoint, self.model_id, self.reasoning_effort)

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            wire += self._wire(m)
        kwargs: dict[str, Any] = {"model": self.model_id, "messages": wire}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            if self.endpoint.sends_tool_choice:
                kwargs["tool_choice"] = "auto"
        response = self._create(kwargs)
        if not response.choices:
            raise _empty_response_error(self.endpoint, response)
        choice = response.choices[0]
        message = choice.message
        raw = message.model_dump(mode="json", exclude_none=True)
        content = message.content
        if content and _writes_thought_tags(self.model_id):
            content = strip_thoughts(content)
            raw["content"] = content
        calls = tuple(
            LLMToolCall(c.id, c.function.name, parse_arguments(c.function.arguments))
            for c in (message.tool_calls or [])
            if getattr(c, "function", None) is not None
        )
        refusal = getattr(message, "refusal", None)
        text = (content or refusal or "").strip() or None
        stop = "refusal" if refusal else _FINISH_REASONS.get(choice.finish_reason or "", "")
        if not stop:
            stop = "tool_use" if calls else "end_turn"
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            usage=_usage(response.usage),
            raw=raw,
            provider=self.source,
        )

    def _create(self, kwargs: dict[str, Any]) -> Any:
        import openai

        rate_limited = server_errors = connection_errors = 0
        while True:
            if self.limiter is not None:
                self.limiter.acquire()
            started = time.monotonic()
            try:
                return self._client.chat.completions.create(
                    **kwargs, timeout=llm_calls.http_timeout()
                )
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                check = f" (check {self.endpoint.api_key_env})" if self.endpoint.api_key_env else ""
                raise LLMConfigError(
                    f"{self.endpoint.name} credentials rejected{check}: {exc}"
                ) from exc
            except openai.NotFoundError as exc:
                hint = self.endpoint.pull_hint.format(model=self.model_id)
                raise LLMConfigError(
                    f"Unknown {self.endpoint.name} model {self.model_id!r}"
                    + (f"; {hint}" if hint else "")
                    + f": {exc}"
                ) from exc
            except openai.RateLimitError as exc:
                if is_exhausted_quota(exc):
                    raise  # a daily quota or no credits: retrying within the run cannot help
                wait = retry_after_seconds(exc)
                if wait is None:
                    wait = BACKOFF_SECONDS * 2**rate_limited
                if rate_limited >= RATE_LIMIT_RETRIES or wait > MAX_RETRY_WAIT_SECONDS:
                    raise  # an infra_error (rate_limit) for this run
                rate_limited += 1
                self._retry(exc, wait, started)
            except openai.InternalServerError as exc:  # any 5xx, e.g. 503 overloaded
                wait = retry_after_seconds(exc)
                if wait is None:
                    wait = min(
                        SERVER_BACKOFF_SECONDS * 2**server_errors, MAX_SERVER_BACKOFF_SECONDS
                    )
                if server_errors >= SERVER_ERROR_RETRIES or wait > MAX_RETRY_WAIT_SECONDS:
                    raise  # an infra_error (unavailable for a 503) for this run
                server_errors += 1
                self._retry(exc, wait, started)
            except openai.APIConnectionError as exc:  # incl. timeouts
                if self.endpoint.local and not isinstance(exc, openai.APITimeoutError):
                    # Nothing listening: a setup problem for the whole experiment, not a
                    # per-run infra error. (A timeout means it is running, just slow.)
                    raise LLMConfigError(
                        f"{self.endpoint.name} is not running at {self.endpoint.base_url} "
                        f"({exc}); {self.endpoint.start_hint}, then rerun"
                    ) from exc
                if connection_errors >= CONNECTION_RETRIES:
                    raise
                self._retry(exc, BACKOFF_SECONDS * 2**connection_errors, started)
                connection_errors += 1

    def _retry(self, exc: Exception, wait: float, started: float) -> None:
        """Report the failed attempt, check the wait fits in the run, then wait."""
        llm_calls.before_retry(wait, describe_error(exc), time.monotonic() - started)
        self._sleep(wait)

    def _wire(self, message: Message) -> list[dict[str, Any]]:
        if isinstance(message, UserText):
            return [{"role": "user", "content": message.text}]
        if isinstance(message, ToolResults):
            return [
                {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                for r in message.results
            ]
        assert isinstance(message, AssistantTurn)
        response = message.response
        if response.provider == self.source and response.raw is not None:
            return [dict(response.raw)]
        out: dict[str, Any] = {"role": "assistant", "content": response.text or ""}
        if response.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in response.tool_calls
            ]
        return [out]


def _writes_thought_tags(model_id: str) -> bool:
    """Gemma models, on any endpoint (Gemini's `gemma-4-...`, Ollama's `gemma3:...`)."""
    return model_id.lower().startswith("gemma")


def strip_thoughts(content: str) -> str:
    """Remove `<thought>...</thought>` blocks (and a trailing unclosed one) from content."""
    return _THOUGHT_BLOCK.sub("", content).strip()


def _usage(usage: Any) -> TokenUsage:
    """Output includes thinking tokens: if the endpoint leaves them out of completion_tokens,
    they still appear in total_tokens, so the larger of the two readings is used."""
    if usage is None:
        return TokenUsage()
    prompt = usage.prompt_tokens or 0
    completion = usage.completion_tokens or 0
    total = getattr(usage, "total_tokens", None) or 0
    return TokenUsage(input_tokens=prompt, output_tokens=max(completion, total - prompt))


def _empty_response_error(endpoint: Endpoint, response: Any) -> Exception:
    """A response without choices is a provider fault: an infra error, not an agent outcome."""
    import httpx2
    import openai

    request = httpx2.Request("POST", endpoint.base_url.rstrip("/") + "/chat/completions")
    return openai.APIError(f"response with no choices: {response!r}"[:500], request, body=None)


def describe(endpoint: Endpoint, model_id: str, reasoning_effort: str | None) -> dict[str, str]:
    """The request settings, for the report header. Needs no client or key."""
    if not endpoint.effort_required:
        effort = (
            f"{reasoning_effort} (model-defined; not checked)"
            if reasoning_effort
            else "not sent (model default)"
        )
    else:
        verified = model_id in CATALOGS.get(endpoint.name, {})
        effort = (reasoning_effort or "unset") + (
            "" if verified else " (model not in catalog; unverified)"
        )
    return {
        "api": f"Chat Completions via {PROVIDER} ({endpoint.base_url})",
        "reasoning_effort": effort,
        "seed": "not sent",
        "max_tokens": "not sent (model default)",
    }
