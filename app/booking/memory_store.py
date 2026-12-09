import asyncio
import uuid
from datetime import datetime, time, timedelta
from typing import Any

from app.booking.base import BookingStore
from app.booking.clinic_bot_store import (
    format_12h_time,
    normalize_indian_phone,
)
from app.booking.models import (
    AvailabilityQuery,
    AvailabilityResult,
    BookingRequest,
    BookingResult,
    BookingValidationError,
    CallbackRequest,
    CallbackResult,
    SlotUnavailableError,
)
from app.booking.slots import (
    WEEKDAY_KEYS,
    compute_free_slots,
    pick_offer_slots,
    validate_request_date,
)
from app.clock import Clock
from app.config import ClinicConfig, Doctor

_INACTIVE_STATUSES = {
    "cancelled",
    "canceled",
    "completed",
    "done",
    "no_show",
    "noshow",
    "expired",
}


def _weekday_key(day) -> str:
    return WEEKDAY_KEYS[day.weekday()]


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


class InMemoryBookingStore(BookingStore):
    """Offline store with the same record shape as ``ClinicBotStore``.

    ``--store memory`` and the unit tests use this class, so prompt and tool
    flows can run without touching Railway, Google Calendar or Sheets.
    """

    def __init__(self, cfg: ClinicConfig, clock: Clock) -> None:
        self._cfg = cfg
        self._clock = clock
        self.bookings: dict[str, BookingResult] = {}
        self.booking_records: dict[str, dict[str, Any]] = {}
        self.callbacks: list[CallbackRequest] = []
        self.unbooked_calls: list[dict[str, str]] = []
        self._busy: dict[str, list[tuple[datetime, datetime]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[Any]] = set()

    # ---- test helpers -------------------------------------------------
    def seed_busy(self, doctor_id: str, start: datetime, end: datetime) -> None:
        self._busy.setdefault(doctor_id, []).append((start, end))

    # ---- internals ----------------------------------------------------
    def _lock_for(self, doctor_id: str) -> asyncio.Lock:
        lock = self._locks.get(doctor_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[doctor_id] = lock
        return lock

    def _find_doctor(self, doctor_id: str) -> Doctor | None:
        for doctor in self._cfg.doctors:
            if doctor.id == doctor_id:
                return doctor
        return None

    def _validate_slot_time(
        self, day, start: time, doctor: Doctor, now: datetime
    ) -> None:
        windows = self._cfg.hours_for(doctor, _weekday_key(day))
        if not windows:
            raise BookingValidationError("outside_hours")

        start_m = _minutes(start)
        end_m = start_m + self._cfg.slot_minutes

        matched_window_start: int | None = None
        for window_start, window_end in windows:
            ws_m, we_m = _minutes(window_start), _minutes(window_end)
            if ws_m <= start_m and end_m <= we_m:
                matched_window_start = ws_m
                break

        if matched_window_start is None:
            raise BookingValidationError("outside_hours")
        if (start_m - matched_window_start) % self._cfg.slot_minutes != 0:
            raise BookingValidationError("not_on_slot_grid")

        start_dt = datetime.combine(day, start, tzinfo=now.tzinfo)
        if start_dt < now + timedelta(minutes=self._cfg.min_lead_minutes):
            raise BookingValidationError("invalid_time")

    def _validate_slot(
        self, req: BookingRequest, doctor: Doctor, now: datetime
    ) -> None:
        self._validate_slot_time(req.date, req.start, doctor, now)

    # ---- BookingStore -------------------------------------------------
    async def get_availability(self, query: AvailabilityQuery) -> AvailabilityResult:
        now = self._clock.now()
        validate_request_date(query.date, self._cfg, now)

        if query.doctor_id is not None:
            doctor = self._find_doctor(query.doctor_id)
            if doctor is None:
                raise BookingValidationError("unknown_doctor")
            doctors = [doctor]
        else:
            doctors = list(self._cfg.doctors)

        slots = []
        for doctor in doctors:
            busy = self._busy.get(doctor.id, [])
            slots.extend(
                compute_free_slots(query.date, doctor, self._cfg, busy, now)
            )
        slots.sort(key=lambda slot: (slot.start, slot.doctor_id))

        reason = None
        if not slots:
            if query.date in self._cfg.holidays:
                reason = "holiday"
            elif not any(
                self._cfg.hours_for(d, _weekday_key(query.date)) for d in doctors
            ):
                reason = "closed"
            else:
                reason = "fully_booked"

        return AvailabilityResult(
            date=query.date, slots=slots, reason_if_empty=reason
        )

    async def book(self, req: BookingRequest) -> BookingResult:
        now = self._clock.now()
        validate_request_date(req.date, self._cfg, now)

        doctor = self._find_doctor(req.doctor_id)
        if doctor is None:
            raise BookingValidationError("unknown_doctor")
        self._validate_slot(req, doctor, now)

        key = req.booking_key()
        end_dt_naive = datetime.combine(req.date, req.start) + timedelta(
            minutes=self._cfg.slot_minutes
        )
        end_time = end_dt_naive.time()
        start_dt = datetime.combine(req.date, req.start, tzinfo=now.tzinfo)
        end_dt = datetime.combine(req.date, end_time, tzinfo=now.tzinfo)

        async with self._lock_for(doctor.id):
            # Idempotency lookup first so a retry never looks like a conflict.
            existing = self.bookings.get(key)
            if existing is not None:
                return existing.model_copy(update={"already_existed": True})

            busy = self._busy.get(doctor.id, [])
            if any(start_dt < busy_end and end_dt > busy_start for busy_start, busy_end in busy):
                free = compute_free_slots(req.date, doctor, self._cfg, busy, now)
                alternatives = pick_offer_slots(
                    free, self._cfg.max_slots_offered
                )
                raise SlotUnavailableError(alternatives=alternatives)

            result = BookingResult(
                booking_id=key,
                calendar_event_id=f"mem_{uuid.uuid4().hex[:12]}",
                doctor_id=doctor.id,
                doctor_name=doctor.display_name,
                date=req.date,
                start=req.start,
                end=end_time,
                already_existed=False,
                sheet_logged=True,
            )
            self.bookings[key] = result
            self._busy.setdefault(doctor.id, []).append((start_dt, end_dt))
            self.booking_records[key] = {
                "booking_id": key,
                "patient_name": req.patient_name,
                "phone": normalize_indian_phone(req.phone_number),
                "service": doctor.specialty,
                "appointment_date": req.date.isoformat(),
                "start_time": req.start.strftime("%H:%M"),
                "end_time": end_time.strftime("%H:%M"),
                "display_time": format_12h_time(req.start.strftime("%H:%M")),
                "status": "confirmed",
                "doctor_id": doctor.id,
                "doctor_name": doctor.display_name,
            }
            return result

    async def log_callback(self, req: CallbackRequest) -> CallbackResult:
        result = CallbackResult(
            callback_id=uuid.uuid4().hex[:12], logged_at=self._clock.now()
        )
        self.callbacks.append(req)
        return result

    # ---- clinic-bot parity API -----------------------------------------
    def _interval(
        self, record: dict[str, Any]
    ) -> tuple[datetime, datetime]:
        tzinfo = self._clock.now().tzinfo
        day = datetime.strptime(
            record["appointment_date"], "%Y-%m-%d"
        ).date()
        start = time.fromisoformat(record["start_time"])
        end = time.fromisoformat(record["end_time"])
        return (
            datetime.combine(day, start, tzinfo=tzinfo),
            datetime.combine(day, end, tzinfo=tzinfo),
        )

    def _remove_busy(self, record: dict[str, Any]) -> None:
        interval = self._interval(record)
        busy = self._busy.get(record["doctor_id"], [])
        if interval in busy:
            busy.remove(interval)

    async def lookup_bookings(self, phone: str) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return {"ok": False, "error": "invalid_phone"}

        active = [
            dict(record)
            for record in self.booking_records.values()
            if record["phone"] == normalized
            and str(record["status"]).casefold() not in _INACTIVE_STATUSES
        ]
        active.sort(
            key=lambda record: (
                record["appointment_date"],
                record["start_time"],
            )
        )
        return {
            "ok": True,
            "phone": normalized,
            "bookings": active,
            "count": len(active),
        }

    async def cancel_appointment(
        self, phone: str, booking_id: str, reason: str = "caller requested"
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return {"ok": False, "error": "invalid_phone"}
        if not (booking_id or "").strip():
            return {"ok": False, "error": "invalid_booking_id"}

        record = self.booking_records.get(booking_id.strip())
        if record is None or record["phone"] != normalized:
            return {"ok": False, "error": "not_found"}

        record["status"] = "cancelled"
        self._remove_busy(record)
        return {
            "ok": True,
            "booking_id": record["booking_id"],
            "status": "cancelled",
            "message": "appointment cancelled",
        }

    async def reschedule_appointment(
        self,
        phone: str,
        booking_id: str,
        new_date: str,
        new_start_time: str,
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return {"ok": False, "error": "invalid_phone"}
        if not (booking_id or "").strip():
            return {"ok": False, "error": "invalid_booking_id"}

        record = self.booking_records.get(booking_id.strip())
        if record is None or record["phone"] != normalized:
            return {"ok": False, "error": "not_found"}

        try:
            day = datetime.strptime(new_date, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_date"}
        try:
            start = time.fromisoformat(new_start_time)
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_time"}

        doctor = self._find_doctor(record["doctor_id"])
        if doctor is None:
            return {"ok": False, "error": "not_found"}

        now = self._clock.now()
        try:
            validate_request_date(day, self._cfg, now)
            self._validate_slot_time(day, start, doctor, now)
        except BookingValidationError as exc:
            return {"ok": False, "error": exc.code}

        end = (
            datetime.combine(day, start)
            + timedelta(minutes=self._cfg.slot_minutes)
        ).time()
        start_dt = datetime.combine(day, start, tzinfo=now.tzinfo)
        end_dt = datetime.combine(day, end, tzinfo=now.tzinfo)
        old_interval = self._interval(record)
        others = [
            interval
            for interval in self._busy.get(doctor.id, [])
            if interval != old_interval
        ]
        if any(
            start_dt < busy_end and end_dt > busy_start
            for busy_start, busy_end in others
        ):
            free = compute_free_slots(day, doctor, self._cfg, others, now)
            alternatives = pick_offer_slots(
                free, self._cfg.max_slots_offered
            )
            return {
                "ok": False,
                "error": "slot_unavailable",
                "message": "That slot is no longer available.",
                "suggested_slots": [
                    format_12h_time(slot.start.strftime("%H:%M"))
                    for slot in alternatives
                ],
            }

        self._remove_busy(record)
        self._busy.setdefault(doctor.id, []).append((start_dt, end_dt))
        record.update(
            {
                "appointment_date": day.isoformat(),
                "start_time": start.strftime("%H:%M"),
                "end_time": end.strftime("%H:%M"),
                "display_time": format_12h_time(start.strftime("%H:%M")),
                "status": "confirmed",
            }
        )
        return {
            "ok": True,
            "booking_id": record["booking_id"],
            "appointment_date": record["appointment_date"],
            "start_time": record["start_time"],
            "time": record["start_time"],
            "display_time": record["display_time"],
            "status": "confirmed",
            "message": "appointment rescheduled",
        }

    async def log_unbooked_call(
        self, phone: str, patient_name: str = ""
    ) -> dict:
        normalized = normalize_indian_phone(phone)
        if not normalized:
            return {"ok": False, "error": "invalid_phone"}
        self.unbooked_calls.append(
            {
                "phone": normalized,
                "patient_name": (patient_name or "").strip(),
            }
        )
        return {"ok": True, "logged": True, "phone": normalized}

    def fire_unbooked_call(
        self, phone: str, patient_name: str = ""
    ) -> asyncio.Task[Any] | None:
        return self._schedule(
            self.log_unbooked_call(phone=phone, patient_name=patient_name)
        )

    async def drain(self) -> None:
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
            coro.close()
            return None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task
