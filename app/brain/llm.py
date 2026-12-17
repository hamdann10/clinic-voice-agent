"""Sarvam primary chat client with a Groq fallback.

``GroqLLMClient`` keeps its historical name and ``GroqLLMClient(settings)``
constructor so existing call sites keep working, but the primary provider is
now Sarvam's OpenAI-compatible endpoint (``sarvam-105b-conversations``). Groq
(``openai/gpt-oss-120b``) is used automatically when the primary provider
returns 429, times out, or hits a transient connection/5xx error.

The Groq SDK hardcodes ``/openai/v1/chat/completions``; a small httpx request
hook rewrites that path to Sarvam's ``/v1/chat/completions`` so the same SDK
can drive both providers. Retries are only allowed before any chunk has been
yielded.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Protocol

import httpx
from groq import (
    APIConnectionError,
    APITimeoutError,
    AsyncGroq,
    GroqError,
    InternalServerError,
    RateLimitError,
)

from app.settings import Settings


@dataclass(frozen=True)
class LLMTextDelta:
    text: str


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments_json: str


LLMChunk = LLMTextDelta | LLMToolCall


class LLMError(Exception):
    ...


class LLMRateLimited(LLMError):
    ...


class LLMTimeout(LLMError):
    ...


class LLMClient(Protocol):
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[LLMChunk]:
        ...


_SARVAM_HTTP_CLIENT: httpx.AsyncClient | None = None


async def _rewrite_sarvam_chat_url(request: httpx.Request) -> None:
    """Point the Groq SDK's hardcoded OpenAI path at Sarvam's v1 path."""
    if request.url.path.endswith("/openai/v1/chat/completions"):
        request.url = request.url.copy_with(path="/v1/chat/completions")


def _sarvam_http_client(timeout: float) -> httpx.AsyncClient:
    """Return one process-wide client carrying the Sarvam URL rewrite hook."""
    global _SARVAM_HTTP_CLIENT
    if _SARVAM_HTTP_CLIENT is None or _SARVAM_HTTP_CLIENT.is_closed:
        _SARVAM_HTTP_CLIENT = httpx.AsyncClient(
            timeout=timeout,
            event_hooks={"request": [_rewrite_sarvam_chat_url]},
        )
    return _SARVAM_HTTP_CLIENT


@dataclass(frozen=True)
class _Provider:
    name: Literal["sarvam", "groq"]
    client: AsyncGroq
    model: str


class GroqLLMClient:
    MAX_COMPLETION_TOKENS = 300

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        sarvam_key = settings.sarvam_api_key.get_secret_value()
        self._primary = _Provider(
            name="sarvam",
            client=AsyncGroq(
                api_key=sarvam_key,
                base_url=settings.sarvam_base_url,
                default_headers={"api-subscription-key": sarvam_key},
                timeout=settings.sarvam_timeout_s,
                max_retries=0,
                http_client=_sarvam_http_client(settings.sarvam_timeout_s),
            ),
            model=settings.sarvam_model,
        )
        self._fallback = _Provider(
            name="groq",
            client=AsyncGroq(
                api_key=settings.groq_api_key.get_secret_value(),
                timeout=settings.groq_timeout_s,
                max_retries=0,
            ),
            model=settings.groq_model,
        )

    def _build_kwargs(
        self,
        provider: _Provider,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            # Sarvam runs best with a stable, low temperature. Do not pair it
            # with top_p, which would override this setting.
            "temperature": (
                0.1
                if provider.name == "sarvam"
                else self._settings.groq_temperature
            ),
            "frequency_penalty": 0.4,
            "parallel_tool_calls": False,
            "extra_body": {
                "reasoning_effort": (
                    self._settings.sarvam_reasoning_effort
                    if provider.name == "sarvam"
                    else self._settings.groq_reasoning_effort
                )
            },
        }
        if provider.name == "sarvam":
            kwargs["max_tokens"] = self.MAX_COMPLETION_TOKENS
        else:
            kwargs["max_completion_tokens"] = self.MAX_COMPLETION_TOKENS
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return kwargs

    @staticmethod
    def _retry_after(exc: RateLimitError) -> float:
        try:
            value = exc.response.headers.get("retry-after")
        except Exception:  # noqa: BLE001 - header access is best-effort
            return 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[LLMChunk]:
        yielded = False
        attempt = 0  # 0 = primary, 1 = primary retry, 2 = fallback

        while True:
            provider = self._fallback if attempt == 2 else self._primary
            kwargs = self._build_kwargs(provider, messages, tools)
            # Tool-call fragments are assembled per attempt; a retry starts clean.
            accumulator: dict[int, dict[str, str]] = {}
            try:
                stream = await provider.client.chat.completions.create(
                    model=provider.model, **kwargs
                )
                async for chunk in stream:
                    choice = chunk.choices[0] if chunk.choices else None
                    if choice is None:
                        continue
                    delta = choice.delta

                    # ``reasoning`` / ``reasoning_content`` deltas are ignored.
                    content = getattr(delta, "content", None)
                    if content:
                        yielded = True
                        yield LLMTextDelta(content)

                    for tool_call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(tool_call, "index", 0)
                        if index is None:
                            index = 0
                        entry = accumulator.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        call_id = getattr(tool_call, "id", None)
                        if call_id:
                            entry["id"] = call_id
                        function = getattr(tool_call, "function", None)
                        if function is not None:
                            name = getattr(function, "name", None)
                            if name:
                                entry["name"] = name
                            arguments = getattr(function, "arguments", None)
                            if arguments:
                                entry["arguments"] += arguments

                for index in sorted(accumulator):
                    entry = accumulator[index]
                    if not entry["name"]:
                        continue
                    yielded = True
                    yield LLMToolCall(
                        id=entry["id"],
                        name=entry["name"],
                        arguments_json=entry["arguments"],
                    )
                return

            except RateLimitError as exc:
                if yielded:
                    raise LLMError("rate limited after streaming began") from exc
                if attempt == 0:
                    await asyncio.sleep(min(self._retry_after(exc), 2.0))
                    attempt = 1
                    continue
                if attempt == 1:
                    attempt = 2
                    continue
                raise LLMRateLimited(str(exc)) from exc

            except APITimeoutError as exc:
                if yielded:
                    raise LLMError("timeout after streaming began") from exc
                if attempt < 2:
                    attempt = 2
                    continue
                raise LLMTimeout(str(exc)) from exc

            except (APIConnectionError, InternalServerError) as exc:
                if yielded:
                    raise LLMError(str(exc)) from exc
                if attempt < 2:
                    attempt = 2
                    continue
                raise LLMError(str(exc)) from exc

            except GroqError as exc:
                raise LLMError(str(exc)) from exc


class ScriptedLLMClient:
    """Test double: each call to ``stream_chat`` pops the next scripted turn.

    An element of a scripted turn may be an exception instance; it is raised
    instead of yielded, which lets tests exercise the brain's failure paths.
    """

    def __init__(self, script: list[list[LLMChunk]]) -> None:
        self._script = [list(turn) for turn in script]
        self.calls: list[list[dict[str, Any]]] = []

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[LLMChunk]:
        self.calls.append(list(messages))
        if not self._script:
            return
        for chunk in self._script.pop(0):
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk
