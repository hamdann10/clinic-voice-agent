import asyncio
import uuid
from datetime import datetime, time, timedelta

from app.booking.base import BookingStore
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


def _weekday_key(day) -> str:
    return WEEKDAY_KEYS[day.weekday()]


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


class InMemoryBookingStore(BookingStore):
    def __init__(self, cfg: ClinicConfig, clock: Clock) -> None:
        self._cfg = cfg
        self._clock = clock
        self.bookings: dict[str, BookingResult] = {}
        self.callbacks: list[CallbackRequest] = []
        self._busy: dict[str, list[tuple[datetime, datetime]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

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

    def _validate_slot(
        self, req: BookingRequest, doctor: Doctor, now: datetime
    ) -> None:
        windows = self._cfg.hours_for(doctor, _weekday_key(req.date))
        if not windows:
            raise BookingValidationError("outside_hours")

        start_m = _minutes(req.start)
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

        start_dt = datetime.combine(req.date, req.start, tzinfo=now.tzinfo)
        if start_dt < now + timedelta(minutes=self._cfg.min_lead_minutes):
            raise BookingValidationError("invalid_time")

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
            return result

    async def log_callback(self, req: CallbackRequest) -> CallbackResult:
        result = CallbackResult(
            callback_id=uuid.uuid4().hex[:12], logged_at=self._clock.now()
        )
        self.callbacks.append(req)
        return result
