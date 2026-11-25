"""The receptionist brain: one user turn in, sanitized speech + tool events out.

The brain owns the deterministic control flow around the LLM: sentence
splitting, markdown stripping, the code-enforced booking-claim guard, the tool
round-trip loop, and the rollback-safe history commit. It never trusts the model
to follow instructions when the invariant can be enforced in code.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

from app.brain.llm import (
    LLMClient,
    LLMError,
    LLMTextDelta,
    LLMToolCall,
)
from app.brain.prompts import (
    BOOKING_CLAIM_PATTERNS,
    MARKDOWN_STRIP_RE,
    build_system_prompt,
)
from app.brain.tools import TOOL_SCHEMAS, ToolExecutor
from app.clock import Clock
from app.config import ClinicConfig

logger = logging.getLogger(__name__)

CALLBACK_INSTRUCTION = (
    "The caller was not understood twice. Offer a callback now and ask for "
    "their phone number."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_MAX_SENTENCE_BUFFER = 120


@dataclass(frozen=True)
class BrainTextDelta:
    """Sanitized text safe for TTS (one sentence or fragment)."""

    text: str


@dataclass(frozen=True)
class BrainToolStarted:
    name: str
    arguments: dict


@dataclass(frozen=True)
class BrainToolFinished:
    name: str
    result: dict
    duration_ms: float


@dataclass(frozen=True)
class BrainTurnComplete:
    spoken_text: str
    llm_first_token_ms: float | None
    fallback_used: bool


BrainEvent = (
    BrainTextDelta | BrainToolStarted | BrainToolFinished | BrainTurnComplete
)


@dataclass
class ConversationState:
    session_id: str
    messages: list[dict] = field(default_factory=list)
    failed_understandings: int = 0
    callback_logged: bool = False


def _count_letters(text: str) -> int:
    return sum(1 for char in text if char.isalpha())


def _split_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split finished sentences off ``buffer``; return (sentences, remainder)."""
    sentences: list[str] = []
    while True:
        match = _SENTENCE_SPLIT_RE.search(buffer)
        if match is None:
            break
        sentence = buffer[: match.start()]
        buffer = buffer[match.end():]
        if sentence.strip():
            sentences.append(sentence)

    while len(buffer) > _MAX_SENTENCE_BUFFER:
        cut = buffer.rfind(" ", 0, _MAX_SENTENCE_BUFFER)
        if cut <= 0:
            cut = _MAX_SENTENCE_BUFFER
        sentence = buffer[:cut]
        buffer = buffer[cut:].lstrip()
        if sentence.strip():
            sentences.append(sentence)

    return sentences, buffer


def _flush(buffer: str) -> list[str]:
    return [buffer] if buffer.strip() else []


def _safe_arguments(arguments_json: str) -> dict:
    try:
        parsed = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _assistant_tool_calls_message(tool_call: LLMToolCall) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.name,
                    "arguments": tool_call.arguments_json,
                },
            }
        ],
    }


def _tool_result_message(tool_call_id: str, result: dict) -> dict:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(result, ensure_ascii=False),
    }


def _rollback(messages: list[dict]) -> list[dict]:
    """Drop a trailing assistant ``tool_calls`` message without its results."""
    result = list(messages)
    while (
        result
        and result[-1].get("role") == "assistant"
        and result[-1].get("tool_calls")
    ):
        result.pop()
    return result


class ReceptionistBrain:
    MAX_TOOL_ROUNDS: int = 4

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolExecutor,
        cfg: ClinicConfig,
        clock: Clock,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._cfg = cfg
        self._clock = clock

    # ---- session lifecycle -------------------------------------------
    def start(self, state: ConversationState) -> None:
        state.messages.append(
            {"role": "assistant", "content": self._cfg.greeting_ml}
        )

    def note_not_understood(self, state: ConversationState) -> None:
        state.failed_understandings += 1

    # ---- sanitizing ---------------------------------------------------
    def _sanitize(self, sentence: str) -> BrainTextDelta | None:
        cleaned = re.sub(MARKDOWN_STRIP_RE, "", sentence).strip()
        if not cleaned:
            return None
        if not self._tools.successful_booking_ids:
            for pattern in BOOKING_CLAIM_PATTERNS:
                if re.search(pattern, cleaned):
                    logger.warning("booking_claim_blocked")
                    return None
        return BrainTextDelta(cleaned)

    # ---- the turn -----------------------------------------------------
    async def respond(
        self, state: ConversationState, user_text: str
    ) -> AsyncIterator[BrainEvent]:
        turn_start = time.perf_counter()
        turn_msgs: list[dict] = [{"role": "user", "content": user_text}]
        if _count_letters(user_text) >= 2:
            state.failed_understandings = 0
        # Turn-local nudge: it must not persist in history, otherwise every
        # later turn would keep telling the model to offer a callback.
        callback_instruction: dict | None = None
        if state.failed_understandings >= 2 and not state.callback_logged:
            callback_instruction = {
                "role": "system",
                "content": CALLBACK_INSTRUCTION,
            }

        system_msg = {
            "role": "system",
            "content": build_system_prompt(self._cfg, self._clock.now()),
        }

        def llm_messages() -> list[dict]:
            messages = [system_msg] + state.messages + turn_msgs
            if callback_instruction is not None:
                messages.insert(1, callback_instruction)
            return messages

        spoken_parts: list[str] = []
        spoken_text = ""
        llm_first_token_ms: float | None = None
        fallback_used = False
        callback_ok = False

        try:
            rounds = 0
            while rounds < self.MAX_TOOL_ROUNDS:
                rounds += 1
                made_tool_call = False
                buffer = ""
                try:
                    async for chunk in self._llm.stream_chat(
                        llm_messages(),
                        TOOL_SCHEMAS,
                    ):
                        if isinstance(chunk, LLMTextDelta):
                            if llm_first_token_ms is None:
                                llm_first_token_ms = (
                                    time.perf_counter() - turn_start
                                ) * 1000
                            buffer += chunk.text
                            sentences, buffer = _split_complete_sentences(
                                buffer
                            )
                            for sentence in sentences:
                                event = self._sanitize(sentence)
                                if event is None:
                                    continue
                                spoken_parts.append(event.text)
                                yield event

                        elif isinstance(chunk, LLMToolCall):
                            for sentence in _flush(buffer):
                                event = self._sanitize(sentence)
                                if event is None:
                                    continue
                                spoken_parts.append(event.text)
                                yield event
                            buffer = ""
                            made_tool_call = True

                            # Append the assistant tool_calls message *before*
                            # executing so the rollback rule can see it if the
                            # turn is cancelled mid-tool.
                            turn_msgs.append(
                                _assistant_tool_calls_message(chunk)
                            )
                            yield BrainToolStarted(
                                name=chunk.name,
                                arguments=_safe_arguments(
                                    chunk.arguments_json
                                ),
                            )

                            started = time.perf_counter()
                            if chunk.name == "book_appointment":
                                task = asyncio.ensure_future(
                                    self._tools.execute(
                                        chunk.name, chunk.arguments_json
                                    )
                                )
                                try:
                                    result = await asyncio.shield(task)
                                except asyncio.CancelledError:
                                    # The booking must finish; commit its
                                    # result, then let the cancellation out.
                                    result = await task
                                    turn_msgs.append(
                                        _tool_result_message(
                                            chunk.id, result
                                        )
                                    )
                                    raise
                            else:
                                result = await self._tools.execute(
                                    chunk.name, chunk.arguments_json
                                )

                            duration_ms = (
                                time.perf_counter() - started
                            ) * 1000
                            turn_msgs.append(
                                _tool_result_message(chunk.id, result)
                            )
                            if (
                                chunk.name == "log_callback_request"
                                and result.get("ok")
                            ):
                                callback_ok = True
                            yield BrainToolFinished(
                                name=chunk.name,
                                result=result,
                                duration_ms=duration_ms,
                            )

                except LLMError:
                    if not spoken_parts:
                        fallback_used = True
                        text = self._cfg.filler_text("tech_error")
                        spoken_parts.append(text)
                        yield BrainTextDelta(text)
                    break

                for sentence in _flush(buffer):
                    event = self._sanitize(sentence)
                    if event is None:
                        continue
                    spoken_parts.append(event.text)
                    yield event
                buffer = ""

                if not made_tool_call:
                    break
            else:
                # All tool rounds consumed without a final text answer.
                fallback_used = True
                text = self._cfg.filler_text("tech_error")
                spoken_parts.append(text)
                yield BrainTextDelta(text)

        finally:
            committed = _rollback(turn_msgs)
            state.messages.extend(committed)
            spoken_text = " ".join(
                part for part in spoken_parts if part
            ).strip()
            if spoken_text:
                state.messages.append(
                    {"role": "assistant", "content": spoken_text}
                )
            if callback_ok:
                state.callback_logged = True

        yield BrainTurnComplete(
            spoken_text=spoken_text,
            llm_first_token_ms=llm_first_token_ms,
            fallback_used=fallback_used,
        )
