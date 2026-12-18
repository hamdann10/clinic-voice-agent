"""LLM tool schemas and the executor that turns model tool calls into
``BookingStore`` operations.

The executor never raises into the conversation loop: every failure is turned
into a JSON-serialisable ``{"ok": false, ...}`` payload that the model can read
and recover from.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, time, timedelta
from typing import Any

from pydantic import BaseModel, ValidationError

from app.booking.base import BookingStore
from app.booking.clinic_bot_store import to_hhmm
from app.booking.models import (
    AvailabilityQuery,
    BookingRequest,
    BookingValidationError,
    CallbackRequest,
    Slot,
    SlotUnavailableError,
    StoreUnavailableError,
)
from app.clock import Clock
from app.config import ClinicConfig, Doctor
from app.doctors import recommend_doctor

logger = logging.getLogger(__name__)

# Active service catalog for Dero Skin Clinic. The names must match
# clinic_config.json exactly; the durations are contextual only.
SERVICE_CATALOG: tuple[tuple[str, int], ...] = (
    ("Skin Consultation", 30),
    ("Acne & Scar Care", 30),
    ("Laser Treatment", 30),
    ("Hair & Scalp Consultation", 30),
    ("HydraFacial & Glow", 45),
    ("Pigmentation Care", 30),
)
SERVICE_NAMES: tuple[str, ...] = tuple(name for name, _ in SERVICE_CATALOG)
DEFAULT_SERVICE = "Skin Consultation"

# Common caller words the model may still pass despite the enum constraint.
_SERVICE_ALIASES: tuple[tuple[str, str], ...] = (
    ("skin", "Skin Consultation"),
    ("consult", "Skin Consultation"),
    ("doctor", "Skin Consultation"),
    ("acne", "Acne & Scar Care"),
    ("scar", "Acne & Scar Care"),
    ("laser", "Laser Treatment"),
    ("hair", "Hair & Scalp Consultation"),
    ("scalp", "Hair & Scalp Consultation"),
    ("hydra", "HydraFacial & Glow"),
    ("glow", "HydraFacial & Glow"),
    ("facial", "HydraFacial & Glow"),
    ("pigment", "Pigmentation Care"),
    ("melasma", "Pigmentation Care"),
    ("dark spot", "Pigmentation Care"),
)


def resolve_service(raw: object) -> str:
    """Return an exact catalog name, or ``""`` for an unknown service.

    An empty value means the caller just asked to see the doctor, so it falls
    back to the configured default service.
    """
    text = str(raw or "").strip()
    if not text:
        return DEFAULT_SERVICE
    folded = text.casefold()
    for name in SERVICE_NAMES:
        if name.casefold() == folded:
            return name
    for alias, name in _SERVICE_ALIASES:
        if alias in folded:
            return name
    return ""


TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": (
                "Get free appointment slots for a date and the confirmed "
                "doctor. Call this only after the caller chooses a doctor, "
                "before offering any time. Pass the caller's requested time "
                "in preferred_time so a free requested time is returned "
                "exactly."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "YYYY-MM-DD in clinic timezone",
                    },
                    "doctor_name": {
                        "type": ["string", "null"],
                        "description": (
                            "Confirmed active doctor name. Use the matching "
                            "doctor when the caller has no preference; null "
                            "only if no doctor has been discussed yet."
                        ),
                    },
                    "preferred_time": {
                        "type": ["string", "null"],
                        "description": (
                            "Time the caller named as HH:MM 24-hour, or null "
                            "when they did not name one."
                        ),
                    },
                    "service": {
                        "type": "string",
                        "enum": list(SERVICE_NAMES),
                        "default": DEFAULT_SERVICE,
                        "description": (
                            "Exact active service name. Use Skin Consultation "
                            "when the caller just asks to see the doctor."
                        ),
                    },
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": (
                "Book a slot. Only call after the caller confirmed doctor, "
                "name, phone, date and time. doctor_name must be an active "
                "doctor's exact display name."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "patient_name": {"type": "string"},
                    "phone_number": {
                        "type": "string",
                        "description": "10-digit Indian mobile, digits only",
                    },
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "time_slot": {
                        "type": "string",
                        "description": (
                            "HH:MM 24-hour, must be a slot returned by "
                            "check_availability"
                        ),
                    },
                    "doctor_name": {
                        "type": "string",
                        "description": "Exact active doctor display name",
                    },
                    "service": {
                        "type": "string",
                        "enum": list(SERVICE_NAMES),
                        "default": DEFAULT_SERVICE,
                        "description": (
                            "Exact active service name. Use Skin Consultation "
                            "when the caller just asks to see the doctor."
                        ),
                    },
                    "reason": {"type": "string"},
                },
                "required": [
                    "patient_name",
                    "phone_number",
                    "date",
                    "time_slot",
                    "doctor_name",
                    "reason",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_callback_request",
            "description": (
                "Log that clinic staff should call the caller back. Use when "
                "the caller wants a human or you could not understand them twice."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "phone_number": {"type": "string"},
                    "notes": {
                        "type": "string",
                        "description": "Short English summary of what the caller needs",
                    },
                    "patient_name": {
                        "type": "string",
                        "description": (
                            "Caller's name for the callback record; never "
                            "speak it aloud. Optional, defaults to empty."
                        ),
                    },
                    "preferred_time": {
                        "type": "string",
                        "description": (
                            "When the caller prefers staff to call back, as "
                            "HH:MM 24-hour or a short phrase. Optional, "
                            "defaults to empty."
                        ),
                    },
                },
                "required": ["phone_number", "notes"],
            },
        },
    },
]


class _CheckAvailabilityArgs(BaseModel):
    date: str
    doctor_name: str | None = None
    service: str = ""
    preferred_time: str | None = None


class _BookArgs(BaseModel):
    patient_name: str
    phone_number: str
    date: str
    time_slot: str
    doctor_name: str
    service: str = ""
    reason: str = ""


class _CallbackArgs(BaseModel):
    phone_number: str
    notes: str = ""
    patient_name: str | None = ""
    preferred_time: str | None = ""


def _pydantic_message(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return str(exc)
    parts = []
    for error in errors:
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts)


class ToolExecutor:
    def __init__(
        self,
        store: BookingStore,
        cfg: ClinicConfig,
        clock: Clock,
        session_id: str,
    ) -> None:
        self._store = store
        self._cfg = cfg
        self._clock = clock
        self._session_id = session_id
        self.successful_booking_ids: set[str] = set()

    # ---- public API ---------------------------------------------------
    async def execute(self, name: str, arguments_json: str) -> dict:
        """Execute a model tool call. Never raises."""
        try:
            if name == "check_availability":
                return await self._check_availability(arguments_json)
            if name == "book_appointment":
                return await self._book_appointment(arguments_json)
            if name == "log_callback_request":
                return await self._log_callback_request(arguments_json)
            return {"ok": False, "error": "unknown_tool"}
        except Exception:  # noqa: BLE001 - a tool must never crash the turn
            logger.exception("tool executor crashed for tool %r", name)
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": "The booking system is temporarily unavailable.",
            }

    # ---- argument helpers --------------------------------------------
    def _parse_args(
        self, model_cls: type[BaseModel], arguments_json: str
    ) -> tuple[BaseModel | None, dict | None]:
        try:
            data: Any = json.loads(arguments_json)
        except (json.JSONDecodeError, TypeError) as exc:
            return None, {
                "ok": False,
                "error": "invalid_arguments",
                "message": f"invalid JSON: {exc}",
            }
        if not isinstance(data, dict):
            return None, {
                "ok": False,
                "error": "invalid_arguments",
                "message": "arguments must be a JSON object",
            }
        try:
            return model_cls.model_validate(data), None
        except ValidationError as exc:
            return None, {
                "ok": False,
                "error": "invalid_arguments",
                "message": _pydantic_message(exc),
            }

    def _resolve_doctor(
        self, doctor_name: str | None
    ) -> tuple[Doctor | None, dict | None]:
        doctor = self._cfg.resolve_doctor(doctor_name) if doctor_name else None
        if doctor_name and doctor is None:
            return None, {
                "ok": False,
                "error": "unknown_doctor",
                "message": "I could not find that doctor.",
                "valid_doctors": [d.display_name for d in self._cfg.doctors],
            }
        return doctor, None

    def _doctor_for(self, slot: Slot) -> Doctor:
        for doctor in self._cfg.doctors:
            if doctor.id == slot.doctor_id:
                return doctor
        raise KeyError(slot.doctor_id)

    def _slot_payload(self, slot: Slot) -> dict:
        return {
            "doctor": slot.doctor_name,
            "doctor_ml": self._doctor_for(slot).display_name_ml,
            "time": slot.start.strftime("%H:%M"),
        }

    @staticmethod
    def _best_two_slots(slots: list[Slot]) -> list[Slot]:
        """Pick one morning and one evening slot, or two from one window."""
        ordered = sorted(slots, key=lambda slot: slot.start)
        morning = [
            slot
            for slot in ordered
            if time(9, 0) <= slot.start <= time(12, 30)
        ]
        evening = [
            slot
            for slot in ordered
            if time(14, 0) <= slot.start <= time(18, 30)
        ]
        if morning and evening:
            return [morning[0], evening[0]]
        if morning:
            return morning[:2]
        if evening:
            return evening[:2]
        return ordered[:2]

    @staticmethod
    def _closest_slots(slots: list[Slot], target: time) -> list[Slot]:
        """Return the two nearest free slots, one per time, to ``target``."""
        target_minutes = target.hour * 60 + target.minute
        ordered = sorted(
            slots,
            key=lambda slot: (
                abs(
                    slot.start.hour * 60
                    + slot.start.minute
                    - target_minutes
                ),
                slot.start,
            ),
        )
        closest: list[Slot] = []
        seen: set[time] = set()
        for slot in ordered:
            if slot.start in seen:
                continue
            seen.add(slot.start)
            closest.append(slot)
            if len(closest) == 2:
                break
        return closest

    @classmethod
    def _select_slots(
        cls, slots: list[Slot], preferred: str
    ) -> tuple[list[Slot], bool]:
        """Return ``(slots_to_offer, requested_time_available)``.

        A caller-named free time is returned on its own, so the model never
        offers alternatives the caller did not ask for. Only an unavailable
        requested time falls back to the two closest free slots.
        """
        if not preferred:
            return cls._best_two_slots(slots), False
        for slot in sorted(slots, key=lambda item: item.start):
            if slot.start.strftime("%H:%M") == preferred:
                return [slot], True
        try:
            target = time.fromisoformat(preferred)
        except ValueError:
            return cls._best_two_slots(slots), False
        return cls._closest_slots(slots, target), False

    @staticmethod
    def _parse_date(raw: str) -> tuple[date | None, dict | None]:
        try:
            return date.fromisoformat(raw), None
        except (TypeError, ValueError):
            return None, {
                "ok": False,
                "error": "invalid_arguments",
                "message": "date must be YYYY-MM-DD",
            }

    @staticmethod
    def _parse_time(raw: str) -> tuple[time | None, dict | None]:
        try:
            return time.fromisoformat(raw), None
        except (TypeError, ValueError):
            return None, {
                "ok": False,
                "error": "invalid_arguments",
                "message": "time_slot must be HH:MM",
            }

    # ---- tools --------------------------------------------------------
    async def _check_availability(self, arguments_json: str) -> dict:
        args, error = self._parse_args(_CheckAvailabilityArgs, arguments_json)
        if error is not None:
            return error
        assert isinstance(args, _CheckAvailabilityArgs)

        day, error = self._parse_date(args.date)
        if error is not None:
            return error
        assert day is not None

        doctor, error = self._resolve_doctor(args.doctor_name)
        if error is not None:
            return error

        service = resolve_service(args.service)
        if not service:
            return {
                "ok": False,
                "error": "invalid_service",
                "message": "Choose one of the active clinic services.",
                "valid_services": list(SERVICE_NAMES),
            }

        preferred = to_hhmm(args.preferred_time) if args.preferred_time else ""

        # The clinic-bot client exposes the raw availability endpoint, which
        # accepts the exact service name. Other stores keep the legacy shape.
        checker = getattr(self._store, "check_availability", None)
        if callable(checker):
            data = await checker(day.isoformat(), service=service)
            if not data.get("ok"):
                return data
            target = doctor or recommend_doctor(self._cfg, service=service)
            slots: list[Slot] = []
            for item in data.get("slots") or []:
                raw_time = (
                    item.get("time") if isinstance(item, dict) else item
                )
                slot_start, _ = self._parse_time(
                    str(raw_time or "").strip()
                )
                if slot_start is None:
                    continue
                end_dt = datetime.combine(day, slot_start) + timedelta(
                    minutes=self._cfg.slot_minutes
                )
                slots.append(
                    Slot(
                        doctor_id=target.id if target else "clinic",
                        doctor_name=(
                            target.display_name if target else "Clinic"
                        ),
                        date=day,
                        start=slot_start,
                        end=end_dt.time(),
                    )
                )
            offered, requested_available = self._select_slots(
                slots, preferred
            )
            reason = None
            if not slots:
                reason = (
                    "closed"
                    if not data.get("clinic_open", True)
                    else "fully_booked"
                )
            payload = {
                "ok": True,
                "date": day.isoformat(),
                "weekday": day.strftime("%A"),
                "service": service,
                "doctor": target.display_name if target else "",
                "doctor_ml": target.display_name_ml if target else "",
                "slots": [self._slot_payload(slot) for slot in offered],
                "total_free": len(slots),
                "reason_if_empty": reason,
            }
            if preferred:
                payload["requested_time"] = preferred
                payload["requested_time_available"] = requested_available
            return payload

        target = doctor or recommend_doctor(self._cfg, service=service)
        try:
            result = await self._store.get_availability(
                AvailabilityQuery(
                    date=day, doctor_id=target.id if target else None
                )
            )
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}
        except StoreUnavailableError:
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": "The booking system is temporarily unavailable.",
            }

        offered, requested_available = self._select_slots(
            result.slots, preferred
        )
        shown_doctor = (
            self._doctor_for(offered[0])
            if offered
            else target
        )
        payload = {
            "ok": True,
            "date": result.date.isoformat(),
            "weekday": result.date.strftime("%A"),
            "service": service,
            "doctor": shown_doctor.display_name if shown_doctor else "",
            "doctor_ml": shown_doctor.display_name_ml if shown_doctor else "",
            "slots": [self._slot_payload(slot) for slot in offered],
            "total_free": len(result.slots),
            "reason_if_empty": result.reason_if_empty,
        }
        if preferred:
            payload["requested_time"] = preferred
            payload["requested_time_available"] = requested_available
        return payload

    async def _book_appointment(self, arguments_json: str) -> dict:
        args, error = self._parse_args(_BookArgs, arguments_json)
        if error is not None:
            return error
        assert isinstance(args, _BookArgs)

        day, error = self._parse_date(args.date)
        if error is not None:
            return error
        assert day is not None

        start, error = self._parse_time(args.time_slot)
        if error is not None:
            return error
        assert start is not None

        doctor, error = self._resolve_doctor(args.doctor_name)
        if error is not None:
            return error
        if doctor is None:
            return {
                "ok": False,
                "error": "unknown_doctor",
                "message": "I could not find that doctor.",
                "valid_doctors": [d.display_name for d in self._cfg.doctors],
            }

        service = resolve_service(args.service)
        if not service:
            return {
                "ok": False,
                "error": "invalid_service",
                "message": "Choose one of the active clinic services.",
                "valid_services": list(SERVICE_NAMES),
            }

        # clinic-bot accepts the exact service name directly; the legacy store
        # interface only carries a free-text reason, so prefer the concrete
        # method when the store provides it.
        booker = getattr(self._store, "book_appointment", None)
        if callable(booker):
            try:
                data = await booker(
                    phone=args.phone_number,
                    patient_name=args.patient_name,
                    service=service,
                    date=day.isoformat(),
                    start_time=start.strftime("%H:%M"),
                    notes=args.reason,
                    doctor=doctor.display_name,
                )
            except Exception as exc:  # noqa: BLE001 - tool boundary
                logger.warning(
                    "book_appointment_failed error=%s",
                    type(exc).__name__,
                )
                return {
                    "ok": False,
                    "error": "store_unavailable",
                    "message": "The booking system is temporarily unavailable.",
                }
            if not data.get("ok"):
                code = str(data.get("error") or "store_unavailable")
                if code == "slot_unavailable":
                    alternatives = []
                    for raw in data.get("suggested_slots") or []:
                        display = (
                            raw.get("display_time")
                            if isinstance(raw, dict)
                            else raw
                        )
                        if display:
                            alternatives.append(
                                {
                                    "doctor": doctor.display_name,
                                    "doctor_ml": doctor.display_name_ml,
                                    "time": str(display),
                                }
                            )
                    return {
                        "ok": False,
                        "error": "slot_taken",
                        "message": "That slot is no longer available.",
                        "alternatives": alternatives,
                    }
                return {
                    "ok": False,
                    "error": code,
                    "message": str(
                        data.get("message") or "Booking failed."
                    ),
                }
            booking_id = str(data.get("booking_id") or "")
            self.successful_booking_ids.add(booking_id)
            return {
                "ok": True,
                "booked": True,
                "booking_id": booking_id,
                "doctor": str(data.get("doctor") or doctor.display_name),
                "doctor_ml": doctor.display_name_ml,
                "service": str(data.get("service") or service),
                "date": str(data.get("date") or day.isoformat()),
                "time": str(
                    data.get("start_time") or start.strftime("%H:%M")
                ),
                "already_existed": bool(data.get("already_existed", False)),
            }

        try:
            request = BookingRequest(
                patient_name=args.patient_name,
                phone_number=args.phone_number,
                date=day,
                start=start,
                doctor_id=doctor.id,
                reason=args.reason,
                session_id=self._session_id,
            )
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}
        except ValidationError as exc:
            return {
                "ok": False,
                "error": "invalid_arguments",
                "message": _pydantic_message(exc),
            }

        try:
            result = await self._store.book(request)
        except SlotUnavailableError as exc:
            return {
                "ok": False,
                "error": "slot_taken",
                "message": "That slot is no longer available.",
                "alternatives": [
                    self._slot_payload(slot) for slot in exc.alternatives
                ],
            }
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}
        except StoreUnavailableError:
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": "The booking system is temporarily unavailable.",
            }

        self.successful_booking_ids.add(result.booking_id)
        return {
            "ok": True,
            "booked": True,
            "booking_id": result.booking_id,
            "doctor": doctor.display_name,
            "doctor_ml": doctor.display_name_ml,
            "service": service,
            "date": result.date.isoformat(),
            "time": result.start.strftime("%H:%M"),
            "already_existed": result.already_existed,
        }

    async def _log_callback_request(self, arguments_json: str) -> dict:
        args, error = self._parse_args(_CallbackArgs, arguments_json)
        if error is not None:
            return error
        assert isinstance(args, _CallbackArgs)

        notes = (args.notes or "").strip()
        patient_name = (args.patient_name or "").strip()
        preferred_time = (args.preferred_time or "").strip()

        # clinic-bot exposes the keyword-style request_callback API, so use it
        # directly and forward every callback field (existing stores without it
        # keep using the legacy CallbackRequest log_callback path).
        requester = getattr(self._store, "request_callback", None)
        if callable(requester):
            try:
                data = await requester(
                    phone=args.phone_number,
                    patient_name=patient_name,
                    reason=notes,
                    preferred_time=preferred_time,
                )
            except BookingValidationError as exc:
                return {
                    "ok": False,
                    "error": exc.code,
                    "message": str(exc),
                }
            except StoreUnavailableError:
                return {
                    "ok": False,
                    "error": "store_unavailable",
                    "message": "The booking system is temporarily unavailable.",
                }
            if not isinstance(data, dict) or data.get("ok") is not True:
                code = (
                    str(data.get("error") or "store_unavailable")
                    if isinstance(data, dict)
                    else "store_unavailable"
                )
                message = (
                    str(data.get("message") or "")
                    if isinstance(data, dict)
                    else ""
                )
                return {
                    "ok": False,
                    "error": code,
                    "message": message or "Callback request failed.",
                }
            return {
                "ok": True,
                "callback_id": str(data.get("callback_id") or ""),
            }

        try:
            request = CallbackRequest(
                phone_number=args.phone_number,
                notes=notes,
                session_id=self._session_id,
            )
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}
        except ValidationError as exc:
            return {
                "ok": False,
                "error": "invalid_arguments",
                "message": _pydantic_message(exc),
            }

        try:
            result = await self._store.log_callback(request)
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}
        except StoreUnavailableError:
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": "The booking system is temporarily unavailable.",
            }

        return {"ok": True, "callback_id": result.callback_id}
