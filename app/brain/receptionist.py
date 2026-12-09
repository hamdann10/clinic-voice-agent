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
from datetime import date as date_type
from datetime import time as time_type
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
from app.notifications.clinic_bot import ClinicBotBridge, normalize_indian_phone

logger = logging.getLogger(__name__)

CLINIC_PROMPT_NAME = "Dero Skin Clinic"
CLINIC_PROMPT_NAME_ML = "ഡെറോ സ്കിൻ ക്ലിനിക്"
_MONTH_LABELS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

CALLBACK_INSTRUCTION = (
    "The caller was not understood twice. Offer a callback now and ask for "
    "their phone number."
)

CONVERSATIONAL_STYLE = (
    "SPEAKING STYLE: Sound like a calm, efficient front-desk receptionist at a "
    "real clinic. Reply in 1-2 short spoken sentences, about 6-15 words total. "
    "Use everyday Kerala Malayalam in Malayalam script and keep clinic words "
    "like doctor, slot, appointment in English. Open with a crisp, polite "
    "transition such as ശരി, or ഓക്കെ, and go straight to the point. Never use "
    "sigh-like or breathy vocal interjections (ആഹ്, ഓഹ്, മ്മ്) and never trail "
    "off with ellipses. When offering slots, ask ഏത് സമയമാണ് സൗകര്യം? (not "
    "വരാനാണ് ഇഷ്ടം?). Never perform dramatic or artificial emotion: no "
    "അയ്യോ-style exclamations, and no exaggerated sympathy such as അയ്യോ, "
    "പനിയാണോ? Stay practical, calm and warm."
)

CALL_ENDING_RULES = (
    "CALL CLOSING: Never read out a booking ID, reference code, UUID, or any "
    "long code to the caller, even if a tool result contains one. After a "
    "booking or callback is confirmed, ask: വേറെ എന്തെങ്കിലും സഹായം വേണോ? "
    "If the caller says no (ഇല്ല, വേണ്ട, നന്ദി, that's all), say a short "
    "goodbye: ശരി, നന്ദി! നാളെ കാണാം. and call end_call with "
    'reason "completed".'
)

CALLER_PHONE_CONTEXT = (
    "The caller is phoning from {phone}. Never ask them to dictate their "
    "10-digit number first; confirm this number naturally: ഇപ്പോൾ വിളിക്കുന്ന "
    "ഈ നമ്പർ തന്നെയല്ലേ contact നമ്പർ ആയി കൊടുക്കേണ്ടത്? Only ask for a "
    "different number if they say this one is wrong."
)

END_CALL_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "end_call",
        "description": (
            "Hang up the phone after the caller has no more requests. Say "
            "the goodbye first, then call this tool."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short reason, e.g. completed",
                },
            },
        },
    },
}

BRAIN_TOOL_SCHEMAS: list[dict] = [*TOOL_SCHEMAS, END_CALL_SCHEMA]

_ID_FIELDS = ("booking_id", "callback_id")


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
    booking_succeeded: bool = False


@dataclass(frozen=True)
class BrainHangupRequested:
    """The model decided the call is over; the pipeline should hang up."""

    reason: str = "completed"


BrainEvent = (
    BrainTextDelta
    | BrainToolStarted
    | BrainToolFinished
    | BrainTurnComplete
    | BrainHangupRequested
)


@dataclass
class ConversationState:
    session_id: str
    messages: list[dict] = field(default_factory=list)
    failed_understandings: int = 0
    callback_logged: bool = False
    caller_phone: str | None = None
    booking_succeeded: bool = False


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


def _end_call_reason(arguments_json: str) -> str:
    raw = _safe_arguments(arguments_json).get("reason")
    if not isinstance(raw, str) or not raw.strip():
        return "completed"
    return raw.strip()[:40]


def _tool_result_for_llm(result: dict) -> dict:
    """Strip opaque identifiers: the model must never see or speak them."""
    if not isinstance(result, dict):
        return result
    return {key: value for key, value in result.items() if key not in _ID_FIELDS}


def _format_booking_date(raw: object) -> str:
    """Render ``YYYY-MM-DD`` as ``DD Mon YYYY`` (e.g. ``12 Dec 2026``)."""
    try:
        day = date_type.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return str(raw or "")
    return f"{day.day:02d} {_MONTH_LABELS[day.month - 1]} {day.year}"


def _format_booking_time(raw: object) -> str:
    """Render ``HH:MM`` as 12-hour time without a leading zero."""
    try:
        value = time_type.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return str(raw or "")
    hour12 = value.hour % 12 or 12
    suffix = "AM" if value.hour < 12 else "PM"
    return f"{hour12}:{value.minute:02d} {suffix}"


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
        clinic_bot_bridge: ClinicBotBridge | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._cfg = cfg
        self._clock = clock
        self._clinic_bot_bridge = clinic_bot_bridge

    def _prompt_config(self) -> ClinicConfig:
        """Keep the live prompt on the Dero brand without changing health data."""
        clinic = self._cfg.clinic
        if (
            clinic.name == CLINIC_PROMPT_NAME
            and clinic.name_ml == CLINIC_PROMPT_NAME_ML
        ):
            return self._cfg
        return self._cfg.model_copy(
            update={
                "clinic": clinic.model_copy(
                    update={
                        "name": CLINIC_PROMPT_NAME,
                        "name_ml": CLINIC_PROMPT_NAME_ML,
                    }
                )
            }
        )

    def _after_booking(
        self,
        state: ConversationState,
        result: dict,
        arguments_json: str,
    ) -> None:
        """Fire the Clinic-Bot notification only after the store confirmed."""
        if not isinstance(result, dict) or not result.get("ok"):
            return
        state.booking_succeeded = True

        bridge = self._clinic_bot_bridge
        if bridge is None:
            return

        args = _safe_arguments(arguments_json)
        phone = normalize_indian_phone(str(args.get("phone_number") or ""))
        if not phone:
            logger.warning("clinic_bot_failed reason=invalid_phone")
            return
        try:
            bridge.fire_booking(
                patient_name=str(args.get("patient_name") or ""),
                phone=phone,
                booking_id=str(result.get("booking_id") or ""),
                treatment=str(args.get("reason") or "Consultation"),
                date_str=_format_booking_date(result.get("date")),
                time_str=_format_booking_time(result.get("time")),
            )
        except Exception:  # noqa: BLE001 - notifications never break a turn
            logger.warning("clinic_bot_failed reason=schedule_error")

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
        # Turn-local nudges: they must not persist in history, otherwise every
        # later turn would keep telling the model the same thing.
        turn_notes: list[dict] = []
        if state.failed_understandings >= 2 and not state.callback_logged:
            turn_notes.append(
                {"role": "system", "content": CALLBACK_INSTRUCTION}
            )
        if state.caller_phone:
            turn_notes.append(
                {
                    "role": "system",
                    "content": CALLER_PHONE_CONTEXT.format(
                        phone=state.caller_phone
                    ),
                }
            )
        turn_notes.append({"role": "system", "content": CONVERSATIONAL_STYLE})
        turn_notes.append({"role": "system", "content": CALL_ENDING_RULES})

        system_msg = {
            "role": "system",
            "content": build_system_prompt(
                self._prompt_config(), self._clock.now()
            ),
        }

        def llm_messages() -> list[dict]:
            return [system_msg] + turn_notes + state.messages + turn_msgs

        spoken_parts: list[str] = []
        spoken_text = ""
        llm_first_token_ms: float | None = None
        fallback_used = False
        callback_ok = False
        hangup_reason: str | None = None

        try:
            rounds = 0
            while rounds < self.MAX_TOOL_ROUNDS:
                rounds += 1
                made_tool_call = False
                buffer = ""
                try:
                    async for chunk in self._llm.stream_chat(
                        llm_messages(),
                        BRAIN_TOOL_SCHEMAS,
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
                            if chunk.name == "end_call":
                                # Control-flow tool: never dispatched to the
                                # store. The goodbye has already been spoken.
                                hangup_reason = _end_call_reason(
                                    chunk.arguments_json
                                )
                                result = {"ok": True, "call_ended": True}
                                turn_msgs.append(
                                    _tool_result_message(chunk.id, result)
                                )
                                yield BrainToolFinished(
                                    name="end_call",
                                    result=result,
                                    duration_ms=0.0,
                                )
                                break
                            if chunk.name == "book_appointment":
                                task = asyncio.ensure_future(
                                    self._tools.execute(
                                        chunk.name, chunk.arguments_json
                                    )
                                )
                                try:
                                    result = await asyncio.shield(task)
                                    self._after_booking(
                                        state, result, chunk.arguments_json
                                    )
                                except asyncio.CancelledError:
                                    # The booking must finish; commit its
                                    # result, then let the cancellation out.
                                    result = await task
                                    self._after_booking(
                                        state, result, chunk.arguments_json
                                    )
                                    turn_msgs.append(
                                        _tool_result_message(
                                            chunk.id,
                                            _tool_result_for_llm(result),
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
                                _tool_result_message(
                                    chunk.id, _tool_result_for_llm(result)
                                )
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

                if hangup_reason is not None:
                    break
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

        if hangup_reason is not None:
            yield BrainHangupRequested(reason=hangup_reason)

        yield BrainTurnComplete(
            spoken_text=spoken_text,
            llm_first_token_ms=llm_first_token_ms,
            fallback_used=fallback_used,
            booking_succeeded=state.booking_succeeded,
        )
