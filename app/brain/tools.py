"""LLM tool schemas and the executor that turns model tool calls into
``BookingStore`` operations.

The executor never raises into the conversation loop: every failure is turned
into a JSON-serialisable ``{"ok": false, ...}`` payload that the model can read
and recover from.
"""

from __future__ import annotations

import json
import logging
from datetime import date, time
from typing import Any

from pydantic import BaseModel, ValidationError

from app.booking.base import BookingStore
from app.booking.models import (
    AvailabilityQuery,
    BookingRequest,
    BookingValidationError,
    CallbackRequest,
    Slot,
    SlotUnavailableError,
    StoreUnavailableError,
)
from app.booking.slots import pick_offer_slots
from app.clock import Clock
from app.config import ClinicConfig, Doctor

logger = logging.getLogger(__name__)


TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": (
                "Get free appointment slots for a date. "
                "Call this before offering any time."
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
                            "Doctor name as the caller said it, "
                            "or null for any doctor"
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
                "Book a slot. Only call after the caller confirmed name, "
                "phone, date, time and doctor."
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
                    "doctor_name": {"type": "string"},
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
                },
                "required": ["phone_number", "notes"],
            },
        },
    },
]


class _CheckAvailabilityArgs(BaseModel):
    date: str
    doctor_name: str | None = None


class _BookArgs(BaseModel):
    patient_name: str
    phone_number: str
    date: str
    time_slot: str
    doctor_name: str
    reason: str = ""


class _CallbackArgs(BaseModel):
    phone_number: str
    notes: str = ""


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

        try:
            result = await self._store.get_availability(
                AvailabilityQuery(
                    date=day, doctor_id=doctor.id if doctor else None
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

        offered = pick_offer_slots(result.slots, self._cfg.max_slots_offered)
        return {
            "ok": True,
            "date": result.date.isoformat(),
            "weekday": result.date.strftime("%A"),
            "slots": [self._slot_payload(slot) for slot in offered],
            "total_free": len(result.slots),
            "reason_if_empty": result.reason_if_empty,
        }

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
            "booking_id": result.booking_id,
            "doctor_ml": doctor.display_name_ml,
            "date": result.date.isoformat(),
            "time": result.start.strftime("%H:%M"),
            "already_existed": result.already_existed,
        }

    async def _log_callback_request(self, arguments_json: str) -> dict:
        args, error = self._parse_args(_CallbackArgs, arguments_json)
        if error is not None:
            return error
        assert isinstance(args, _CallbackArgs)

        try:
            request = CallbackRequest(
                phone_number=args.phone_number,
                notes=args.notes,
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
