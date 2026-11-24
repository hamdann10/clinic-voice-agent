import hashlib
import re
import uuid
from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, Field, field_validator

PHONE_RE = r"^\+91[6-9]\d{9}$"

_CLEAN_PHONE_RE = re.compile(r"[\s\-()]")


def normalize_indian_phone(raw: str) -> str:
    """Normalize an Indian mobile number to ``+91XXXXXXXXXX``.

    Accepts forms like ``9876543210``, ``09876543210``, ``919876543210`` and
    ``+919876543210`` (optionally with spaces, dashes, parentheses).
    Raises ``BookingValidationError("invalid_phone")`` otherwise.
    """
    if raw is None:
        raise BookingValidationError("invalid_phone")
    cleaned = _CLEAN_PHONE_RE.sub("", str(raw))
    digits = cleaned[1:] if cleaned.startswith("+") else cleaned
    if not digits.isdigit():
        raise BookingValidationError("invalid_phone")

    if len(digits) == 10:
        candidate = digits
    elif len(digits) == 11 and digits.startswith("0"):
        candidate = digits[1:]
    elif len(digits) == 12 and digits.startswith("91"):
        candidate = digits[2:]
    else:
        raise BookingValidationError("invalid_phone")

    normalized = "+91" + candidate
    if not re.fullmatch(PHONE_RE, normalized):
        raise BookingValidationError("invalid_phone")
    return normalized


def mask_phone(phone: str) -> str:
    """Mask a phone for logs, e.g. ``+919876543210`` -> ``+91******3210``."""
    digits = re.sub(r"\D", "", phone or "")
    return f"+91******{digits[-4:]}"


class Slot(BaseModel):
    doctor_id: str
    doctor_name: str
    date: date
    start: time
    end: time


class AvailabilityQuery(BaseModel):
    date: date
    doctor_id: str | None = None


class AvailabilityResult(BaseModel):
    date: date
    slots: list[Slot]
    reason_if_empty: Literal["holiday", "closed", "fully_booked", "past"] | None = None


class BookingRequest(BaseModel):
    patient_name: str = Field(min_length=1, max_length=80)
    phone_number: str
    date: date
    start: time
    doctor_id: str
    reason: str = Field(default="", max_length=200)
    session_id: str

    @field_validator("phone_number")
    @classmethod
    def _normalize_phone(cls, value: str) -> str:
        return normalize_indian_phone(value)

    def booking_key(self) -> str:
        raw = (
            f"{self.phone_number}|{self.doctor_id}|"
            f"{self.date.isoformat()}|{self.start.strftime('%H:%M')}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class BookingResult(BaseModel):
    booking_id: str
    calendar_event_id: str
    doctor_id: str
    doctor_name: str
    date: date
    start: time
    end: time
    already_existed: bool = False
    sheet_logged: bool


class CallbackRequest(BaseModel):
    phone_number: str
    notes: str = Field(default="", max_length=500)
    session_id: str

    @field_validator("phone_number")
    @classmethod
    def _normalize_phone(cls, value: str) -> str:
        return normalize_indian_phone(value)


class CallbackResult(BaseModel):
    callback_id: str
    logged_at: datetime

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]


# Exceptions
class BookingStoreError(Exception):
    ...


class BookingValidationError(BookingStoreError):
    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


class SlotUnavailableError(BookingStoreError):
    def __init__(self, alternatives: list[Slot]) -> None:
        self.alternatives = alternatives
        super().__init__("slot_unavailable")


class StoreUnavailableError(BookingStoreError):
    ...
