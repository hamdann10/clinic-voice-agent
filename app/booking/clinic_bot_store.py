"""Single-writer booking store backed by the Railway-hosted ``clinic-bot``.

Every availability, booking, cancellation, reschedule, callback and unbooked
call is sent to ``clinic-bot`` over HTTPS with ``X-Internal-Key``. The backend
owns the calendar and the Weekly Clinic Report, so this module never keeps a
second copy of the truth.

Response handling is intentionally strict: HTTP 200 is not success unless the
JSON body contains ``"ok": true``. Every network path returns a structured
``{"ok": false, ...}`` payload instead of raising into the voice session.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date as date_type
from datetime import datetime, time as time_type, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from app.booking.base import BookingStore
from app.booking.models import (
    AvailabilityQuery,
    AvailabilityResult,
    BookingRequest,
    BookingResult,
    BookingValidationError,
    CallbackRequest,
    CallbackResult,
    Slot,
    SlotUnavailableError,
    StoreUnavailableError,
)
from app.config import ClinicConfig, Doctor
from app.doctors import normalize_roster_payload

logger = logging.getLogger(__name__)

TIMEOUT_S = 10.0
ROSTER_TIMEOUT_S = 5.0
CLINIC_TZ = "Asia/Kolkata"
# clinic-bot defaults a blank service to this value; send it ourselves so the
# payload always carries a non-empty service string.
DEFAULT_SERVICE = "Skin Consultation"
DOCTORS_PATH = "/internal/doctors"
BOOKING_PATH = "/internal/voice-booking"
CANCEL_PATH = "/internal/voice-cancel"
RESCHEDULE_PATH = "/internal/voice-reschedule"
_MAX_LOG_BODY = 300

_DIGITS_RE = re.compile(r"\D")
_MOBILE_RE = re.compile(r"^[6-9]\d{9}$")
_AMPM_RE = re.compile(r"(?i)\b(?:am|pm)\b")

_UNAVAILABLE_ERRORS = {"backend_unavailable", "store_unavailable"}
_INACTIVE_STATUSES = {
    "cancelled",
    "canceled",
    "completed",
    "done",
    "no_show",
    "noshow",
    "expired",
}


def normalize_indian_phone(raw: str) -> str:
    """Normalize a caller number to the ``91XXXXXXXXXX`` form used by clinic-bot.

    Accepts ``9876543210``, ``09876543210``, ``919876543210``,
    ``+91 98765-43210`` and similar values. Returns ``""`` for anything that is
    not a valid Indian mobile number; callers surface ``invalid_phone``.
    """
    if raw is None:
        return ""
    digits = _DIGITS_RE.sub("", str(raw)).lstrip("0")
    if len(digits) == 12 and digits.startswith("91"):
        candidate = digits[2:]
    elif len(digits) == 10:
        candidate = digits
    else:
        return ""
    if not _MOBILE_RE.fullmatch(candidate):
        return ""
    return "91" + candidate


def format_12h_time(hhmm: str) -> str:
    """Convert 24-hour ``"16:00"`` to ``"4:00 PM"``.

    Values that already contain AM/PM are passed through unchanged, so the
    helper is safe to apply twice.
    """
    raw = str(hhmm or "").strip()
    if not raw:
        return ""
    if _AMPM_RE.search(raw):
        return raw
    parts = raw.split(":")
    if len(parts) < 2:
        return raw
    try:
        hour = int(parts[0])
        minute = int(parts[1][:2])
    except (TypeError, ValueError):
        return raw
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return raw
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    return f"{hour12}:{minute:02d} {suffix}"


def _parse_clock_value(value: object) -> time_type | None:
    """Best-effort parse of ``"16:00"``, ``"4:00 PM"`` or ``"4 PM"``."""
    raw = str(value or "").strip()
    if not raw:
        return None
    if _AMPM_RE.search(raw):
        upper = raw.upper()
        for pattern in ("%I:%M %p", "%I:%M%p", "%I %p"):
            try:
                return datetime.strptime(upper, pattern).time()
            except ValueError:
                continue
        return None
    try:
        return time_type.fromisoformat(raw[:5])
    except ValueError:
        return None


def to_hhmm(raw: object) -> str:
    """Normalize a spoken or ISO clock value to clinic-bot's ``HH:MM``.

    ``"16:00"``, ``"16:00:00"``, ``"4:00 PM"`` and ``"4 PM"`` all become
    ``"16:00"``. Returns ``""`` when the value is not a clock time, so callers
    can fall back to the raw string and let the backend report ``invalid_time``.
    """
    value = _parse_clock_value(raw)
    return value.strftime("%H:%M") if value is not None else ""


def _extract_suggested_times(raw_slots: object) -> list[str]:
    """Return display-ready suggested times from either backend shape.

    Handles ``[{"display_time": "11:30 AM", ...}]`` and plain
    ``["11:30"]``/``["4:00 PM"]`` lists without trusting field names.
    """
    if isinstance(raw_slots, dict):
        raw_slots = (
            raw_slots.get("suggested_slots")
            or raw_slots.get("suggested_times")
            or raw_slots.get("slots")
            or raw_slots.get("alternatives")
            or []
        )
    if not isinstance(raw_slots, (list, tuple)):
        return []

    times: list[str] = []
    for item in raw_slots:
        value = ""
        if isinstance(item, dict):
            for key in ("display_time", "time", "start_time", "start", "slot"):
                candidate = item.get(key)
                if candidate:
                    value = str(candidate).strip()
                    break
        elif item is not None:
            value = str(item).strip()
        if not value:
            continue
        display = value if _AMPM_RE.search(value) else format_12h_time(value)
        if display and display not in times:
            times.append(display)
    return times


def _error_payload(error: str, **extra: Any) -> dict:
    payload: dict = {"ok": False, "error": error or "request_failed"}
    payload.update(extra)
    return payload


def _detail_text(value: object) -> str:
    """Flatten a FastAPI ``detail`` value into one readable ASCII string.

    Handles ``"invalid_time"``, ``{"detail": "..."}`` and the 422 shape
    ``[{"loc": ["body", "service"], "msg": "Field required"}]``.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        message = str(value.get("msg") or value.get("message") or "").strip()
        location = value.get("loc") or value.get("location")
        if location:
            parts = (
                location
                if isinstance(location, (list, tuple))
                else [location]
            )
            path = ".".join(str(part) for part in parts)
            return f"{path}: {message}" if message else path
        return message
    if isinstance(value, (list, tuple)):
        parts = [part for part in (_detail_text(item) for item in value) if part]
        return "; ".join(parts)
    if value is None:
        return ""
    return str(value).strip()


def _error_code(data: dict, status: int) -> str:
    """Pick the most specific error code clinic-bot supplied for a failure."""
    for key in ("error", "detail", "message", "msg"):
        code = _detail_text(data.get(key))
        if code:
            return code
    return f"http_{status}"


def _ascii_snippet(raw: object) -> str:
    """ASCII-safe, length-capped text for logs (never logs Malayalam)."""
    text = " ".join(str(raw or "").split())
    if not text:
        return ""
    return text.encode("ascii", "replace").decode("ascii")[:_MAX_LOG_BODY]


def _log_outcome(path: str, result: dict) -> None:
    """One ASCII INFO line per write, so uvicorn shows 200-with-ok-false.

    Only the path, the boolean outcome and the error code are logged; patient
    names and phone numbers never reach the log.
    """
    logger.info(
        "clinic_bot_result path=%s ok=%s error=%s",
        path,
        str(bool(result.get("ok"))).lower(),
        _ascii_snippet(result.get("error") or "-") or "-",
    )


class ClinicBotStore(BookingStore):
    """Async client for the clinic-bot single-writer internal API.

    The class also implements the legacy :class:`BookingStore` methods so the
    existing tool executor keeps working against the same instance.
    """

    def __init__(
        self,
        base_url: str = "",
        internal_api_key: str = "",
        cfg: ClinicConfig | None = None,
        *,
        timeout_s: float = TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = (base_url or "").strip().rstrip("/")
        self._internal_api_key = (internal_api_key or "").strip()
        self._cfg = cfg
        # Strong references keep fire-and-forget tasks alive until completion.
        self._tasks: set[asyncio.Task[Any]] = set()
        client_kwargs: dict[str, Any] = {"timeout": timeout_s}
        if self._base_url:
            client_kwargs["base_url"] = self._base_url
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.AsyncClient(**client_kwargs)

    @property
    def enabled(self) -> bool:
        return bool(self._base_url and self._internal_api_key)

    def set_config(self, cfg: ClinicConfig) -> None:
        """Use an updated clinic config (for example a fetched doctor roster)."""
        self._cfg = cfg

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch_doctors(self) -> list[dict[str, str]]:
        """Fetch the active doctor roster, returning ``[]`` on any failure."""
        if not self.enabled:
            return []
        try:
            response = await self._client.get(
                DOCTORS_PATH,
                headers={"X-Internal-Key": self._internal_api_key},
                timeout=ROSTER_TIMEOUT_S,
            )
        except (httpx.HTTPError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "clinic_bot_doctors_unavailable error=%s",
                type(exc).__name__,
            )
            return []
        except Exception as exc:  # noqa: BLE001 - startup must never crash
            logger.warning(
                "clinic_bot_doctors_unavailable error=%s",
                type(exc).__name__,
            )
            return []
        if response.status_code >= 400:
            logger.warning(
                "clinic_bot_doctors_unavailable status=%s",
                response.status_code,
            )
            return []
        try:
            parsed = response.json()
        except ValueError:
            logger.warning("clinic_bot_doctors_invalid_json")
            return []
        doctors = normalize_roster_payload(parsed)
        if not doctors:
            logger.warning("clinic_bot_doctors_empty")
        return doctors

    # ---- internal HTTP -------------------------------------------------
    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict:
        if not self.enabled:
            logger.warning("clinic_bot_unavailable reason=not_configured")
            return _error_payload("backend_unavailable")

        try:
            response = await self._client.request(
                method,
                path,
                params=params,
                json=payload,
                headers={"X-Internal-Key": self._internal_api_key},
            )
        except (httpx.HTTPError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "clinic_bot_unavailable path=%s error=%s",
                path,
                type(exc).__name__,
            )
            return _error_payload("backend_unavailable")
        except Exception as exc:  # noqa: BLE001 - never break a voice turn
            logger.warning(
                "clinic_bot_unavailable path=%s error=%s",
                path,
                type(exc).__name__,
            )
            return _error_payload("backend_unavailable")

        data: dict = {}
        try:
            parsed = response.json()
        except ValueError:
            logger.warning(
                "clinic_bot_unavailable path=%s error=invalid_json", path
            )
            return _error_payload("backend_unavailable")
        if not isinstance(parsed, dict):
            logger.warning(
                "clinic_bot_unavailable path=%s error=invalid_json_shape", path
            )
            return _error_payload("backend_unavailable")
        data = parsed

        suggested = _extract_suggested_times(
            data.get("suggested_slots")
            or data.get("suggested_times")
            or data.get("alternatives")
        )

        if response.status_code >= 500:
            logger.warning(
                "clinic_bot_unavailable path=%s status=%s",
                path,
                response.status_code,
            )
            return _error_payload("backend_unavailable")

        if response.status_code >= 400:
            # FastAPI puts the reason in ``detail``, the legacy bridge used
            # ``error``; preserve whichever the backend actually sent instead
            # of collapsing every 4xx into a generic ``invalid_request``.
            result = _error_payload(
                _error_code(data, response.status_code)
            )
            if suggested:
                result["suggested_slots"] = suggested
            logger.warning(
                "clinic_bot_rejected path=%s status=%s body=%s",
                path,
                response.status_code,
                _ascii_snippet(response.text or result.get("error")),
            )
            return result

        # HTTP 200 is only success when the body explicitly says ok is true.
        if data.get("ok") is not True:
            result = _error_payload(
                _detail_text(
                    data.get("error") or data.get("detail") or ""
                )
                or "request_failed"
            )
            if data.get("message"):
                result["message"] = _ascii_snippet(data["message"])
            if suggested:
                result["suggested_slots"] = suggested
            return result

        result = dict(data)
        result["ok"] = True
        if suggested:
            result["suggested_slots"] = suggested
        return result

    # ---- 1. availability ----------------------------------------------
    async def check_availability(self, date: str, service: str = "") -> dict:
        params: dict[str, str] = {"date": date}
        if service and service.strip():
            params["service"] = service.strip()

        data = await self._request(
            "GET", "/internal/availability", params=params
        )
        if data.get("ok") is not True:
            return data

        clinic_open = bool(data.get("clinic_open", True))
        raw_slots = data.get("slots") or []
        # Keep every returned slot (up to 18 thirty-minute slots across
        # 09:00-13:00 and 14:00-19:00); never slice or truncate here so the
        # LLM can verify any requested time across the full day.
        slots: list[dict] = []
        if clinic_open and isinstance(raw_slots, (list, tuple)):
            for item in raw_slots:
                slot = self._slot_payload(item)
                if slot is not None:
                    slots.append(slot)

        resolved_date = str(data.get("date") or date)
        return {
            "ok": True,
            "date": resolved_date,
            "weekday": self._weekday_name(resolved_date),
            "clinic_open": clinic_open,
            "slots": slots,
            "suggested_slots": [slot["display_time"] for slot in slots],
            "message": str(data.get("message") or ""),
        }

    @staticmethod
    def _weekday_name(iso_date: str) -> str:
        try:
            return date_type.fromisoformat(iso_date).strftime("%A")
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _slot_payload(item: object) -> dict | None:
        if isinstance(item, dict):
            raw_time = (
                item.get("time")
                or item.get("start_time")
                or item.get("start")
                or ""
            )
            display = str(item.get("display_time") or "").strip()
            payload = {
                "time": str(raw_time).strip(),
                "display_time": display or format_12h_time(str(raw_time)),
            }
            for key in ("doctor", "doctor_name", "service", "status"):
                if item.get(key):
                    payload[key] = str(item[key])
            return payload if payload["time"] or payload["display_time"] else None
        raw_time = str(item or "").strip()
        if not raw_time:
            return None
        return {
            "time": raw_time,
            "display_time": format_12h_time(raw_time),
        }

    # ---- 2. lookup ------------------------------------------------------
    async def lookup_bookings(self, phone: str) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return _error_payload("invalid_phone")

        data = await self._request(
            "GET", "/internal/bookings", params={"phone": normalized}
        )
        if data.get("ok") is not True:
            return data

        raw = data.get("bookings")
        if raw is None:
            nested = data.get("data")
            if isinstance(nested, dict):
                raw = nested.get("bookings") or nested.get("appointments")
        if raw is None:
            raw = data.get("appointments") or []

        bookings: list[dict] = []
        if isinstance(raw, (list, tuple)):
            for item in raw:
                booking = self._booking_payload(item)
                if booking is not None:
                    bookings.append(booking)

        return {
            "ok": True,
            "phone": normalized,
            "bookings": bookings,
            "count": len(bookings),
        }

    @staticmethod
    def _booking_payload(item: object) -> dict | None:
        if not isinstance(item, dict):
            return None
        status = str(item.get("status") or "confirmed").strip()
        if status.casefold() in _INACTIVE_STATUSES:
            return None
        start = str(
            item.get("start_time") or item.get("time") or ""
        ).strip()
        return {
            "booking_id": str(item.get("booking_id") or item.get("id") or ""),
            "patient_name": str(
                item.get("patient_name") or item.get("name") or ""
            ),
            "service": str(
                item.get("service") or item.get("treatment") or ""
            ),
            "doctor_name": str(
                item.get("doctor_name") or item.get("doctor") or ""
            ).strip(),
            "appointment_date": str(
                item.get("appointment_date") or item.get("date") or ""
            ),
            "start_time": start,
            "end_time": str(item.get("end_time") or ""),
            "display_time": (
                start if _AMPM_RE.search(start) else format_12h_time(start)
            ),
            "status": status,
        }

    # ---- 3. booking -----------------------------------------------------
    async def book_appointment(
        self,
        phone: str,
        patient_name: str,
        service: str = "",
        date: str = "",
        start_time: str = "",
        notes: str = "",
        doctor: str = "",
    ) -> dict:
        """Create a booking with the exact payload ``clinic-bot`` validates.

        The body must carry ``start_time`` (not ``time``), a non-empty
        ``service`` and the canonical doctor name. A blank service falls back
        to ``notes``/``reason`` and then to ``Skin Consultation``.
        """
        normalized = normalize_indian_phone(phone)
        if not normalized:
            result = _error_payload("invalid_phone")
            _log_outcome(BOOKING_PATH, result)
            return result

        resolved_doctor = (doctor or "").strip()
        if not resolved_doctor:
            result = _error_payload("missing_doctor")
            _log_outcome(BOOKING_PATH, result)
            return result

        resolved_service = (
            (service or "").strip()
            or (notes or "").strip()
            or (
                self._cfg.default_service
                if self._cfg is not None
                else DEFAULT_SERVICE
            )
        )
        resolved_time = to_hhmm(start_time) or str(start_time or "").strip()
        payload = {
            "booked": True,
            "phone": normalized,
            "patient_name": (patient_name or "").strip(),
            "service": resolved_service,
            "date": str(date or "").strip(),
            "start_time": resolved_time,
            "doctor": resolved_doctor,
            "notes": (notes or "").strip(),
        }
        data = await self._request(
            "POST", BOOKING_PATH, payload=payload
        )
        if data.get("ok") is not True:
            _log_outcome(BOOKING_PATH, data)
            return data

        stored_time = str(
            data.get("start_time") or data.get("time") or resolved_time
        )
        result = {
            "ok": True,
            "booked": True,
            "booking_id": str(
                data.get("booking_id") or data.get("id") or ""
            ),
            "calendar_event_id": str(data.get("calendar_event_id") or ""),
            "doctor": str(
                data.get("doctor")
                or data.get("doctor_name")
                or resolved_doctor
            ),
            "service": str(data.get("service") or resolved_service),
            "date": str(data.get("date") or date),
            "start_time": stored_time,
            "time": stored_time,
            "display_time": format_12h_time(stored_time),
            "already_existed": bool(data.get("already_existed", False)),
            "message": str(data.get("message") or ""),
        }
        _log_outcome(BOOKING_PATH, result)
        return result

    # ---- 4. unbooked call ----------------------------------------------
    async def log_unbooked_call(
        self, phone: str, patient_name: str = ""
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return _error_payload("invalid_phone")

        payload = {
            "booked": False,
            "phone": normalized,
            "patient_name": (patient_name or "").strip(),
            "service": "",
            "date": "",
            "start_time": "",
            "notes": "",
        }
        data = await self._request(
            "POST", "/internal/voice-booking", payload=payload
        )
        if data.get("ok") is not True:
            return data
        return {"ok": True, "logged": True, "phone": normalized}

    def fire_unbooked_call(
        self, phone: str, patient_name: str = ""
    ) -> asyncio.Task[Any] | None:
        """Schedule unbooked-call logging without blocking session cleanup."""
        return self._schedule(
            self.log_unbooked_call(phone=phone, patient_name=patient_name)
        )

    async def drain(self) -> None:
        """Await every in-flight fire-and-forget request."""
        while True:
            pending = [task for task in self._tasks if not task.done()]
            if not pending:
                self._tasks = {task for task in self._tasks if not task.done()}
                return
            await asyncio.gather(*pending, return_exceptions=True)

    def _schedule(self, coro: Any) -> asyncio.Task[Any] | None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            logger.warning("clinic_bot_schedule_failed reason=no_running_loop")
            coro.close()
            return None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ---- 5. cancel ------------------------------------------------------
    async def cancel_appointment(
        self, phone: str, booking_id: str, reason: str = "caller requested"
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            result = _error_payload("invalid_phone")
            _log_outcome(CANCEL_PATH, result)
            return result
        if not (booking_id or "").strip():
            result = _error_payload("invalid_booking_id")
            _log_outcome(CANCEL_PATH, result)
            return result

        payload = {
            "phone": normalized,
            "booking_id": booking_id.strip(),
            "reason": (reason or "caller requested").strip(),
        }
        data = await self._request(
            "POST", CANCEL_PATH, payload=payload
        )
        if data.get("ok") is not True:
            _log_outcome(CANCEL_PATH, data)
            return data
        result = {
            "ok": True,
            "booking_id": str(data.get("booking_id") or booking_id),
            "status": str(data.get("status") or "cancelled"),
            "message": str(data.get("message") or ""),
        }
        _log_outcome(CANCEL_PATH, result)
        return result

    # ---- 6. reschedule --------------------------------------------------
    async def reschedule_appointment(
        self,
        phone: str,
        booking_id: str,
        new_date: str,
        new_start_time: str,
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            result = _error_payload("invalid_phone")
            _log_outcome(RESCHEDULE_PATH, result)
            return result
        if not (booking_id or "").strip():
            result = _error_payload("invalid_booking_id")
            _log_outcome(RESCHEDULE_PATH, result)
            return result

        payload = {
            "phone": normalized,
            "booking_id": booking_id.strip(),
            "new_date": new_date,
            "new_start_time": new_start_time,
        }
        data = await self._request(
            "POST", RESCHEDULE_PATH, payload=payload
        )
        if data.get("ok") is not True:
            _log_outcome(RESCHEDULE_PATH, data)
            return data

        resolved_time = str(
            data.get("start_time") or data.get("time") or new_start_time
        )
        result = {
            "ok": True,
            "booking_id": str(data.get("booking_id") or booking_id),
            "appointment_date": str(
                data.get("appointment_date") or data.get("date") or new_date
            ),
            "start_time": resolved_time,
            "time": resolved_time,
            "display_time": format_12h_time(resolved_time),
            "status": str(data.get("status") or "confirmed"),
            "message": str(data.get("message") or ""),
        }
        _log_outcome(RESCHEDULE_PATH, result)
        return result

    # ---- 7. callback ----------------------------------------------------
    async def request_callback(
        self,
        phone: str,
        patient_name: str = "",
        reason: str = "",
        preferred_time: str = "",
    ) -> dict:
        """Ask clinic staff to call the caller back through clinic-bot."""
        return await self.log_callback(
            phone=phone,
            patient_name=patient_name,
            reason=reason,
            preferred_time=preferred_time,
        )

    async def log_callback(
        self,
        phone: str | CallbackRequest,
        patient_name: str = "",
        reason: str = "",
        preferred_time: str = "",
    ) -> dict | CallbackResult:
        # The tool executor calls the legacy ``log_callback(request)`` shape;
        # the brain-facing API uses keyword fields instead.
        if isinstance(phone, CallbackRequest):
            return await self._log_callback_request(phone)

        normalized = normalize_indian_phone(phone)
        if not normalized:
            return _error_payload("invalid_phone")

        payload = {
            "phone": normalized,
            "patient_name": (patient_name or "").strip(),
            "reason": (reason or "").strip(),
            "preferred_time": (preferred_time or "").strip(),
        }
        data = await self._request(
            "POST", "/internal/voice-callback", payload=payload
        )
        if data.get("ok") is not True:
            return data
        return {
            "ok": True,
            "callback_id": str(data.get("callback_id") or data.get("id") or ""),
            "message": str(data.get("message") or ""),
        }

    # ---- legacy BookingStore interface ---------------------------------
    def _doctor(self, doctor_id: str | None) -> Doctor | None:
        if self._cfg is None or doctor_id is None:
            return None
        for doctor in self._cfg.doctors:
            if doctor.id == doctor_id:
                return doctor
        return None

    def _default_doctor(self) -> Doctor | None:
        if self._cfg is None or not self._cfg.doctors:
            return None
        return self._cfg.doctors[0]

    def _slot_minutes(self) -> int:
        return self._cfg.slot_minutes if self._cfg is not None else 15

    def _raise_for_error(self, data: dict) -> None:
        code = str(data.get("error") or "store_unavailable")
        if code in _UNAVAILABLE_ERRORS:
            raise StoreUnavailableError(code)
        raise BookingValidationError(code)

    def _alternatives(
        self, day: date_type, doctor: Doctor | None, suggestions: list[str]
    ) -> list[Slot]:
        slot_minutes = self._slot_minutes()
        slots: list[Slot] = []
        for raw in suggestions[: self._cfg.max_slots_offered if self._cfg else 5]:
            start = _parse_clock_value(raw)
            if start is None:
                continue
            end_dt = datetime.combine(day, start) + timedelta(
                minutes=slot_minutes
            )
            slots.append(
                Slot(
                    doctor_id=doctor.id if doctor else "clinic",
                    doctor_name=doctor.display_name if doctor else "Clinic",
                    date=day,
                    start=start,
                    end=end_dt.time(),
                )
            )
        return slots

    async def get_availability(
        self, query: AvailabilityQuery
    ) -> AvailabilityResult:
        doctor = self._doctor(query.doctor_id)
        service = doctor.specialty if doctor else ""
        data = await self.check_availability(
            query.date.isoformat(), service=service
        )
        if data.get("ok") is not True:
            self._raise_for_error(data)

        target = doctor or self._default_doctor()
        slot_minutes = self._slot_minutes()
        slots: list[Slot] = []
        for item in data.get("slots") or []:
            start = _parse_clock_value(item.get("time"))
            if start is None:
                continue
            end_dt = datetime.combine(query.date, start) + timedelta(
                minutes=slot_minutes
            )
            slots.append(
                Slot(
                    doctor_id=target.id if target else "clinic",
                    doctor_name=target.display_name if target else "Clinic",
                    date=query.date,
                    start=start,
                    end=end_dt.time(),
                )
            )

        reason = None
        if not slots:
            reason = (
                "closed"
                if not data.get("clinic_open", True)
                else "fully_booked"
            )
        return AvailabilityResult(
            date=query.date, slots=slots, reason_if_empty=reason
        )

    async def book(self, req: BookingRequest) -> BookingResult:
        doctor = self._doctor(req.doctor_id)
        # The caller's stated treatment is the closest match to the Services
        # tab entry clinic-bot canonicalizes; the clinic default is the
        # fallback when the caller gave no reason.
        service = (req.reason or "").strip() or (
            self._cfg.default_service
            if self._cfg is not None
            else DEFAULT_SERVICE
        )
        data = await self.book_appointment(
            phone=req.phone_number,
            patient_name=req.patient_name,
            service=service,
            date=req.date.isoformat(),
            start_time=req.start.strftime("%H:%M"),
            notes=req.reason,
            doctor=doctor.display_name if doctor else "",
        )
        if data.get("ok") is not True:
            code = str(data.get("error") or "store_unavailable")
            if code == "slot_unavailable":
                raise SlotUnavailableError(
                    alternatives=self._alternatives(
                        req.date,
                        doctor,
                        list(data.get("suggested_slots") or []),
                    )
                )
            self._raise_for_error(data)

        end_dt = datetime.combine(req.date, req.start) + timedelta(
            minutes=self._slot_minutes()
        )
        booking_id = str(data.get("booking_id") or req.booking_key())
        return BookingResult(
            booking_id=booking_id,
            calendar_event_id=booking_id,
            doctor_id=req.doctor_id,
            doctor_name=doctor.display_name if doctor else "",
            date=req.date,
            start=req.start,
            end=end_dt.time(),
            already_existed=bool(data.get("already_existed", False)),
            sheet_logged=True,
        )

    async def _log_callback_request(
        self, req: CallbackRequest
    ) -> CallbackResult:
        """Legacy ``BookingStore.log_callback`` adapter for the tool executor."""
        data = await self.log_callback(
            phone=req.phone_number,
            patient_name="",
            reason=req.notes,
        )
        assert isinstance(data, dict)
        if data.get("ok") is not True:
            self._raise_for_error(data)
        return CallbackResult(
            callback_id=str(data.get("callback_id") or CallbackResult.new_id()),
            logged_at=datetime.now(ZoneInfo(CLINIC_TZ)),
        )
