"""Groq chat-completions client with streaming tool-call assembly.

The client exposes a small, transport-agnostic ``LLMClient`` protocol so the
receptionist brain can be tested with a scripted double. ``GroqLLMClient``
implements the retry/fallback policy from the spec:

* 429 -> wait ``min(retry-after, 2.0)`` s, retry once on the primary model,
  then try the fallback model once, then raise ``LLMRateLimited``.
* timeout -> try the fallback model once, then raise ``LLMTimeout``.
* retries are only allowed before any chunk has been yielded.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol

from groq import (
    APITimeoutError,
    AsyncGroq,
    GroqError,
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


class GroqLLMClient:
    MAX_COMPLETION_TOKENS = 300

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._primary = settings.groq_model
        self._fallback = settings.groq_fallback_model
        self._client = AsyncGroq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.groq_timeout_s,
            max_retries=0,
        )

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "temperature": self._settings.groq_temperature,
            "frequency_penalty": 0.4,
            "max_completion_tokens": self.MAX_COMPLETION_TOKENS,
            "extra_body": {
                "reasoning_effort": self._settings.groq_reasoning_effort
            },
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            kwargs["parallel_tool_calls"] = False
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
        kwargs = self._build_kwargs(messages, tools)
        yielded = False
        attempt = 0  # 0 = primary, 1 = primary retry, 2 = fallback

        while True:
            model = self._fallback if attempt == 2 else self._primary
            # Tool-call fragments are assembled per attempt; a retry starts clean.
            accumulator: dict[int, dict[str, str]] = {}
            try:
                stream = await self._client.chat.completions.create(
                    model=model, **kwargs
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
