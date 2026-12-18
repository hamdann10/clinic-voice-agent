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
from datetime import date, datetime, timedelta
from typing import AsyncIterator
from zoneinfo import ZoneInfo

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
from app.booking.base import BookingStore
from app.booking.clinic_bot_store import (
    DEFAULT_SERVICE,
    normalize_indian_phone,
    to_hhmm,
)
from app.booking.models import BookingStoreError
from app.brain.tools import (
    TOOL_SCHEMAS,
    ToolExecutor,
    resolve_service,
)
from app.clock import Clock
from app.config import ClinicConfig

logger = logging.getLogger(__name__)

CLINIC_PROMPT_NAME = "Dero Skin Clinic"
CLINIC_PROMPT_NAME_ML = "ഡെറോ സ്കിൻ ക്ലിനിക്"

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
    "The caller is phoning from {phone}; use this as the booking phone. Do not "
    "ask them to say or read back the number. In the final confirmation put "
    "this number first with a single question using the exact selected slot: "
    "'വിളിച്ച ഈ നമ്പറിൽ തന്നെ <DAY_LABEL> <PERIOD_AND_12H_TIME> <SERVICE> ബുക്ക് ചെയ്യട്ടെ?' "
    "and never add a second question after ബുക്ക് ചെയ്യട്ടെ. NEVER reuse any "
    "placeholder or example time or date; always substitute the caller's "
    "actual selected date and 12-hour time. If they confirm, use this number; "
    "if they say it is for a different number, ask only "
    "'ശരി, നമ്പർ ഒന്ന് പറയാമോ?' and use that number."
)

APPOINTMENT_CHANGES_RULES = (
    "CANCEL AND RESCHEDULE: If the caller wants to cancel or move an existing "
    "appointment, call lookup_bookings with their phone number first. Never ask "
    "the caller to remember, spell out, or read back a booking reference such "
    "as DERO-XXXX, and never speak a booking id or the patient name aloud "
    "yourself. Read back the found appointment with doctor_name when it is "
    "present (omit the doctor phrase cleanly when absent), plus service, date "
    "and a natural 12-hour Malayalam time, and get one quick verbal yes before "
    "calling cancel_appointment or reschedule_appointment. If book_appointment "
    "or reschedule_appointment returns slot_unavailable, apologise briefly and "
    "offer the returned suggested_slots in 12-hour time. Always check ok in the "
    "tool result before saying anything succeeded. After a cancel succeeds, "
    "never claim the freed slot is automatically sent or offered to waitlisted "
    "patients."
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

LOOKUP_BOOKINGS_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "lookup_bookings",
        "description": (
            "Look up the caller's active upcoming appointments by phone "
            "number. Call this first when the caller wants to cancel or "
            "reschedule."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "phone": {
                    "type": "string",
                    "description": (
                        "Caller phone number; use the number they are calling "
                        "from unless they say it is different"
                    ),
                },
            },
            "required": ["phone"],
        },
    },
}

CANCEL_APPOINTMENT_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "cancel_appointment",
        "description": (
            "Cancel an existing appointment after the caller confirmed which "
            "appointment from lookup_bookings. Never read the booking id aloud."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "phone": {"type": "string"},
                "booking_id": {
                    "type": "string",
                    "description": "Exact booking_id returned by lookup_bookings",
                },
                "reason": {
                    "type": "string",
                    "description": "Short reason from the caller",
                },
            },
            "required": ["phone", "booking_id", "reason"],
        },
    },
}

RESCHEDULE_APPOINTMENT_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "reschedule_appointment",
        "description": (
            "Move an existing appointment to a new date and time after the "
            "caller confirmed the appointment and the new slot."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "phone": {"type": "string"},
                "booking_id": {
                    "type": "string",
                    "description": "Exact booking_id returned by lookup_bookings",
                },
                "new_date": {
                    "type": "string",
                    "description": "YYYY-MM-DD in clinic timezone",
                },
                "new_start_time": {
                    "type": "string",
                    "description": "HH:MM 24-hour slot from check_availability",
                },
            },
            "required": [
                "phone",
                "booking_id",
                "new_date",
                "new_start_time",
            ],
        },
    },
}

_TIME_MAPPING_TOOL_HINT = (
    " Exact 12-hour to 24-hour mapping: 9 AM = 09:00, 10 AM = 10:00, "
    "11 AM = 11:00, 12 PM = 12:00, 2 PM = 14:00, 3 PM = 15:00, "
    "4 PM = 16:00, 5 PM = 17:00, 6 PM = 18:00. Never shift 4 PM to "
    "14:00 or silently substitute another slot."
)


def _with_time_mapping_hint(schema: dict) -> dict:
    name = schema.get("function", {}).get("name")
    if name not in ("check_availability", "book_appointment"):
        return schema
    copied = json.loads(json.dumps(schema))
    function = copied["function"]
    function["description"] = (
        f"{function.get('description', '')}{_TIME_MAPPING_TOOL_HINT}"
    ).strip()
    properties = function.get("parameters", {}).get("properties", {})
    for field in ("preferred_time", "time_slot"):
        if field in properties:
            properties[field]["description"] = (
                f"{properties[field].get('description', '')}"
                f"{_TIME_MAPPING_TOOL_HINT}"
            ).strip()
    return copied


BRAIN_TOOL_SCHEMAS: list[dict] = [
    *[_with_time_mapping_hint(schema) for schema in TOOL_SCHEMAS],
    LOOKUP_BOOKINGS_SCHEMA,
    CANCEL_APPOINTMENT_SCHEMA,
    RESCHEDULE_APPOINTMENT_SCHEMA,
    END_CALL_SCHEMA,
]

_CHANGE_TOOLS = {
    "lookup_bookings",
    "cancel_appointment",
    "reschedule_appointment",
}

_ID_FIELDS = ("booking_id", "callback_id")

_CLINIC_TZ = ZoneInfo("Asia/Kolkata")
_WEEKDAY_ML = {
    0: "തിങ്കൾ",
    1: "ചൊവ്വ",
    2: "ബുധൻ",
    3: "വ്യാഴം",
    4: "വെള്ളി",
    5: "ശനി",
    6: "ഞായർ",
}
_WEEKDAY_EN = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_OTHER_DAY_PHRASES_ML = ("മറ്റേ", "വേറെ ദിവസം", "അടുത്ത")
_OTHER_DAY_PHRASES_EN = (
    "another day",
    "different day",
    "other day",
    "next day",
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
    new_booking_created: bool = False
    patient_name: str | None = None
    availability_cache: dict[tuple[str, str], dict] = field(
        default_factory=dict
    )
    offered_dates: list[str] = field(default_factory=list)
    active_date: str | None = None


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


def _prepare_booking_arguments(
    arguments_json: str, caller_phone: str | None
) -> str:
    """Clean the model's ``book_appointment`` arguments before dispatch.

    The tool schema asks for ``time_slot`` in 24-hour ``HH:MM``, but models do
    emit ``"4:00 PM"`` and sometimes leave ``phone_number``/``reason`` blank.
    Fixing it here keeps ``clinic-bot`` from rejecting the payload with
    ``invalid_time``/``invalid_phone`` and guarantees a non-empty service.
    """
    args = _safe_arguments(arguments_json)
    if not args:
        return arguments_json

    phone = str(args.get("phone_number") or "").strip() or (
        caller_phone or ""
    ).strip()
    if phone:
        args["phone_number"] = phone

    raw_slot = str(args.get("time_slot") or "").strip()
    slot = to_hhmm(raw_slot)
    if slot:
        args["time_slot"] = slot

    service = str(args.get("service") or "").strip()
    reason = str(args.get("reason") or "").strip()
    if not reason:
        reason = service or DEFAULT_SERVICE
    args["reason"] = reason
    # Keep the exact service name so the tool can forward it to clinic-bot.
    if service:
        args["service"] = service
    else:
        args.pop("service", None)

    return json.dumps(args, ensure_ascii=False)


def _safe_tool_slot(arguments_json: str) -> str:
    raw = str(_safe_arguments(arguments_json).get("time_slot") or "").strip()
    slot = to_hhmm(raw) or raw
    if re.fullmatch(r"\d{1,2}:\d{2}", slot):
        hour, minute = slot.split(":")
        return f"{int(hour):02d}:{minute}"
    cleaned = re.sub(r"[^0-9: -]", "", slot)
    return cleaned[:12] or "unknown"


def _safe_log_token(value: object) -> str:
    """ASCII-safe, short token for structured logs."""
    cleaned = re.sub(r"[^0-9A-Za-z-]", "", str(value or ""))
    return cleaned[:24] or "unknown"


def _safe_tool_date(arguments_json: str) -> str:
    raw = str(_safe_arguments(arguments_json).get("date") or "").strip()
    try:
        return date.fromisoformat(raw).isoformat()
    except (TypeError, ValueError):
        return _safe_log_token(raw)[:10] or "unknown"


def _log_booking_slot(event: str, arguments_json: str) -> None:
    logger.info(
        "book_appointment_%s tool_slot=%s tool_date=%s",
        event,
        _safe_tool_slot(arguments_json),
        _safe_tool_date(arguments_json),
    )


def _clinic_today(now: datetime) -> date:
    if now.tzinfo is None:
        return now.date()
    return now.astimezone(_CLINIC_TZ).date()


def _mentioned_dates(text: str, today: date) -> tuple[set[date], bool]:
    """Return explicit dates mentioned in ``text`` and a generic other-day flag."""
    folded = (text or "").casefold()
    mentioned: set[date] = set()
    generic = any(marker in text for marker in _OTHER_DAY_PHRASES_ML) or any(
        marker in folded for marker in _OTHER_DAY_PHRASES_EN
    )

    for marker, offset in (
        ("മറ്റന്നാൾ", 2),
        ("നാളെ", 1),
        ("ഇന്ന്", 0),
    ):
        if marker in text:
            mentioned.add(today + timedelta(days=offset))
    for marker, offset in (
        ("day after tomorrow", 2),
        ("day after", 2),
        ("tomorrow", 1),
        ("today", 0),
    ):
        if marker in folded:
            mentioned.add(today + timedelta(days=offset))

    for marker, weekday in _WEEKDAY_EN.items():
        if marker in folded:
            ahead = (weekday - today.weekday()) % 7
            mentioned.add(today + timedelta(days=ahead))
    for weekday, marker in _WEEKDAY_ML.items():
        if marker in text:
            ahead = (weekday - today.weekday()) % 7
            mentioned.add(today + timedelta(days=ahead))

    for match in re.finditer(
        r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", text
    ):
        try:
            mentioned.add(
                date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            )
        except ValueError:
            pass
    for match in re.finditer(
        r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)", text
    ):
        try:
            year = int(match.group(3))
            if year < 100:
                year += 2000
            mentioned.add(date(year, int(match.group(2)), int(match.group(1))))
        except ValueError:
            pass
    for match in re.finditer(
        r"(?<!\d)(\d{1,2})/(\d{1,2})(?!\d)", text
    ):
        try:
            mentioned.add(
                date(today.year, int(match.group(2)), int(match.group(1)))
            )
        except ValueError:
            pass

    return mentioned, generic


def _transcript_requests_other_date(
    user_text: str, active_date: str, now: datetime
) -> bool:
    mentioned, generic = _mentioned_dates(user_text, _clinic_today(now))
    if generic:
        return True
    return any(day.isoformat() != active_date for day in mentioned)


def _end_call_reason(arguments_json: str) -> str:
    raw = _safe_arguments(arguments_json).get("reason")
    if not isinstance(raw, str) or not raw.strip():
        return "completed"
    return raw.strip()[:40]


def _tool_result_for_llm(result: dict, tool_name: str = "") -> dict:
    """Strip opaque identifiers: the model must never see or speak them.

    ``lookup_bookings`` is the one exception: the model needs the booking id to
    call ``cancel_appointment``/``reschedule_appointment``, and the system
    prompt forbids reading it aloud.
    """
    if not isinstance(result, dict):
        return result
    if tool_name == "lookup_bookings":
        return result
    return {key: value for key, value in result.items() if key not in _ID_FIELDS}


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
        store: BookingStore | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._cfg = cfg
        self._clock = clock
        # The executor owns the same store; the optional kwarg keeps the
        # cancel/reschedule tools explicit and testable in isolation.
        self._store = store if store is not None else getattr(
            tools, "_store", None
        )
        # A successful cancel/reschedule is also a confirmed outcome, so the
        # claim guard must not swallow the spoken confirmation.
        self._change_succeeded = False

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
        """Record a confirmed booking; the store already notified clinic-bot."""
        if not isinstance(result, dict) or not result.get("ok"):
            return
        _log_booking_slot("confirmed", arguments_json)
        state.booking_succeeded = True
        state.new_booking_created = True
        args = _safe_arguments(arguments_json)
        patient_name = str(args.get("patient_name") or "").strip()
        if patient_name:
            state.patient_name = patient_name

    async def _execute_change_tool(
        self,
        name: str,
        arguments_json: str,
        state: ConversationState,
    ) -> dict:
        """Run a cancel/reschedule lookup against the single-writer store."""
        store = self._store
        if store is None:
            return {"ok": False, "error": "store_unavailable"}

        args = _safe_arguments(arguments_json)
        raw_phone = str(args.get("phone") or state.caller_phone or "")
        phone = normalize_indian_phone(raw_phone)
        if not phone:
            return {"ok": False, "error": "invalid_phone"}

        try:
            if name == "lookup_bookings":
                result = await store.lookup_bookings(phone=phone)
                if result.get("ok") and not state.patient_name:
                    for booking in result.get("bookings") or []:
                        found = str(booking.get("patient_name") or "").strip()
                        if found:
                            state.patient_name = found
                            break
                return result

            booking_id = str(args.get("booking_id") or "").strip()
            if not booking_id:
                return {"ok": False, "error": "invalid_booking_id"}

            if name == "cancel_appointment":
                return await store.cancel_appointment(
                    phone=phone,
                    booking_id=booking_id,
                    reason=str(args.get("reason") or "caller requested"),
                )

            if name == "reschedule_appointment":
                return await store.reschedule_appointment(
                    phone=phone,
                    booking_id=booking_id,
                    new_date=str(args.get("new_date") or ""),
                    new_start_time=str(args.get("new_start_time") or ""),
                )
        except BookingStoreError as exc:
            logger.warning(
                "appointment_tool_failed tool=%s code=%s",
                name,
                getattr(exc, "code", "store_error"),
            )
            return {
                "ok": False,
                "error": getattr(exc, "code", "store_unavailable"),
            }
        except Exception as exc:  # noqa: BLE001 - never break the turn
            logger.warning(
                "appointment_tool_failed tool=%s error=%s",
                name,
                type(exc).__name__,
            )
            return {"ok": False, "error": "store_unavailable"}

        return {"ok": False, "error": "unknown_tool"}

    def _should_block_availability(
        self,
        state: ConversationState,
        requested_date: str,
        user_text: str,
    ) -> bool:
        if not state.offered_dates or not state.active_date:
            return False
        if requested_date == state.active_date:
            return False
        # If the latest checked date had no open slots (or was closed), the
        # model may try the next day. Only block while the active checked date
        # still has available slots and the caller did not ask for another day.
        if state.active_date not in state.offered_dates:
            return False
        if _transcript_requests_other_date(
            user_text, state.active_date, self._clock.now()
        ):
            return False
        return True

    async def _execute_check_availability(
        self,
        arguments_json: str,
        state: ConversationState,
        user_text: str,
    ) -> dict:
        args = _safe_arguments(arguments_json)
        raw_date = str(args.get("date") or "").strip()
        try:
            requested_day = date.fromisoformat(raw_date)
        except (TypeError, ValueError):
            return await self._tools.execute(
                "check_availability", arguments_json
            )
        requested_date = requested_day.isoformat()

        service = resolve_service(args.get("service"))
        cache_service = service or str(args.get("service") or "").strip()
        cache_key = (requested_date, cache_service)
        cached = state.availability_cache.get(cache_key)
        if isinstance(cached, dict):
            result = dict(cached)
            result["already_checked"] = True
            return result

        if self._should_block_availability(
            state, requested_date, user_text
        ):
            active_date = state.active_date or ""
            logger.info(
                "availability_blocked requested_date=%s active_date=%s",
                _safe_log_token(requested_date),
                _safe_log_token(active_date),
            )
            return {
                "ok": True,
                "blocked_reason": "caller_did_not_request_new_date",
                "active_date": active_date,
                "instruction": (
                    "Continue booking on active_date without mentioning "
                    "other dates."
                ),
            }

        result = await self._tools.execute(
            "check_availability", arguments_json
        )
        if isinstance(result, dict) and result.get("ok"):
            had_slots = bool(
                result.get("total_free") or result.get("slots")
            )
            state.availability_cache[cache_key] = dict(result)
            state.active_date = requested_date
            if had_slots and requested_date not in state.offered_dates:
                state.offered_dates.append(requested_date)
        return result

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
        if not self._tools.successful_booking_ids and not self._change_succeeded:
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
        turn_notes.append(
            {"role": "system", "content": APPOINTMENT_CHANGES_RULES}
        )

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
                                booking_args = _prepare_booking_arguments(
                                    chunk.arguments_json,
                                    state.caller_phone,
                                )
                                _log_booking_slot("invoked", booking_args)
                                task = asyncio.ensure_future(
                                    self._tools.execute(
                                        chunk.name, booking_args
                                    )
                                )
                                try:
                                    result = await asyncio.shield(task)
                                    self._after_booking(
                                        state, result, booking_args
                                    )
                                except asyncio.CancelledError:
                                    # The booking must finish; commit its
                                    # result, then let the cancellation out.
                                    result = await task
                                    self._after_booking(
                                        state, result, booking_args
                                    )
                                    turn_msgs.append(
                                        _tool_result_message(
                                            chunk.id,
                                            _tool_result_for_llm(
                                                result, chunk.name
                                            ),
                                        )
                                    )
                                    raise
                            elif chunk.name == "check_availability":
                                result = await self._execute_check_availability(
                                    chunk.arguments_json,
                                    state,
                                    user_text,
                                )
                            elif chunk.name in _CHANGE_TOOLS:
                                result = await self._execute_change_tool(
                                    chunk.name,
                                    chunk.arguments_json,
                                    state,
                                )
                            else:
                                result = await self._tools.execute(
                                    chunk.name, chunk.arguments_json
                                )

                            if (
                                chunk.name in _CHANGE_TOOLS
                                and chunk.name != "lookup_bookings"
                                and isinstance(result, dict)
                                and result.get("ok")
                            ):
                                self._change_succeeded = True

                            duration_ms = (
                                time.perf_counter() - started
                            ) * 1000
                            turn_msgs.append(
                                _tool_result_message(
                                    chunk.id,
                                    _tool_result_for_llm(result, chunk.name),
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
