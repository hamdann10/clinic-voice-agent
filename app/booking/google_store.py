import asyncio
import json
import logging
import random
import re
import socket
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httplib2
from google.oauth2 import service_account
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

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
    StoreUnavailableError,
)
from app.booking.slots import (
    WEEKDAY_KEYS,
    compute_free_slots,
    pick_offer_slots,
    validate_request_date,
)
from app.clock import Clock
from app.config import ClinicConfig, Doctor, IntegrationSettings
from app.notifications.clinic_bot import normalize_indian_phone
from app.settings import Settings

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/spreadsheets",
]

APPOINTMENT_COLUMNS = [
    "logged_at_ist",
    "booking_id",
    "patient_name",
    "phone",
    "date",
    "time",
    "doctor_id",
    "doctor_name",
    "reason",
    "calendar_event_id",
    "status",
    "session_id",
]

CALLBACK_COLUMNS = [
    "logged_at_ist",
    "callback_id",
    "phone",
    "notes",
    "status",
    "session_id",
]

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_RETRY_DELAYS = (0.5, 1.0, 2.0)
_MAX_ATTEMPTS = 3

IST = ZoneInfo("Asia/Kolkata")
_BOOKING_ID_RE = re.compile(r"DERO-\d{4}")


def _weekday_key(day: date) -> str:
    return WEEKDAY_KEYS[day.weekday()]


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


class GoogleBookingStore(BookingStore):
    def __init__(
        self,
        settings: Settings,
        cfg: ClinicConfig,
        clock: Clock,
        calendar_service: object | None = None,
        sheets_service: object | None = None,
    ) -> None:
        self._settings = settings
        self._cfg = cfg
        self._clock = clock

        if calendar_service is None or sheets_service is None:
            credentials = self._load_credentials(settings)
            http = AuthorizedHttp(credentials, http=httplib2.Http(timeout=10))
            if calendar_service is None:
                calendar_service = build(
                    "calendar", "v3", http=http, cache_discovery=False
                )
            if sheets_service is None:
                sheets_service = build(
                    "sheets", "v4", http=http, cache_discovery=False
                )

        self._calendar = calendar_service
        self._sheets = sheets_service
        self._calendar_lock = asyncio.Lock()
        self._sheets_lock = asyncio.Lock()
        self._doctor_locks: dict[str, asyncio.Lock] = {}
        self._used_booking_ids: set[str] = set()

    @staticmethod
    def _load_credentials(settings: Settings):
        """Prefer inline Railway credentials, then the local service file."""
        integration = IntegrationSettings()
        raw = integration.GOOGLE_CREDENTIALS_JSON.strip()
        if raw:
            info = json.loads(raw)
            return service_account.Credentials.from_service_account_info(
                info, scopes=SCOPES
            )
        return service_account.Credentials.from_service_account_file(
            str(settings.google_service_account_file), scopes=SCOPES
        )

    # ---- infrastructure ----------------------------------------------
    def _lock_for(self, doctor_id: str) -> asyncio.Lock:
        lock = self._doctor_locks.get(doctor_id)
        if lock is None:
            lock = asyncio.Lock()
            self._doctor_locks[doctor_id] = lock
        return lock

    async def _call(
        self,
        fn,
        *,
        lock: asyncio.Lock,
        calendar_access_doctor_id: str | None = None,
    ):
        """Run a blocking googleapiclient call off-loop, with retries.

        googleapiclient objects are not thread-safe, so calls are serialized
        through a per-service lock. Retries 503/429/timeout style failures up to
        `_MAX_ATTEMPTS` times, then raises ``StoreUnavailableError``.
        """
        async with lock:
            last_exc: BaseException | None = None
            for attempt in range(_MAX_ATTEMPTS):
                if attempt > 0:
                    await asyncio.sleep(_RETRY_DELAYS[attempt - 1])
                try:
                    return await asyncio.to_thread(fn)
                except HttpError as exc:
                    status = getattr(getattr(exc, "resp", None), "status", None)
                    if status in (403, 404) and calendar_access_doctor_id is not None:
                        raise StoreUnavailableError(
                            f"calendar_access_denied:{calendar_access_doctor_id}"
                        ) from exc
                    if status in _RETRY_STATUSES:
                        last_exc = exc
                        continue
                    raise StoreUnavailableError(
                        f"google_error:{status}"
                    ) from exc
                except (
                    TimeoutError,
                    socket.timeout,
                    httplib2.ServerNotFoundError,
                ) as exc:
                    last_exc = exc
                    continue
            raise StoreUnavailableError("google_unavailable") from last_exc

    # ---- domain helpers ----------------------------------------------
    def _find_doctor(self, doctor_id: str) -> Doctor | None:
        for doctor in self._cfg.doctors:
            if doctor.id == doctor_id:
                return doctor
        return None

    @staticmethod
    def _booking_id_from_event(event: dict) -> str | None:
        private = (event.get("extendedProperties") or {}).get("private") or {}
        candidate = str(private.get("booking_id") or "")
        if _BOOKING_ID_RE.fullmatch(candidate):
            return candidate
        match = _BOOKING_ID_RE.search(str(event.get("description") or ""))
        return match.group(0) if match else None

    @staticmethod
    def _stable_booking_id(key: str) -> str:
        """Derive a stable DERO id for events created before this format."""
        return f"DERO-{1000 + int(key[:8], 16) % 9000}"

    def _new_booking_id(self, existing: set[str] | None = None) -> str:
        taken = set(self._used_booking_ids)
        if existing:
            taken.update(existing)
        while True:
            candidate = f"DERO-{random.randint(1000, 9999)}"
            if candidate not in taken:
                self._used_booking_ids.add(candidate)
                return candidate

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

    @staticmethod
    def _parse_busy(resp: dict, calendar_id: str) -> list[tuple[datetime, datetime]]:
        calendars = (resp or {}).get("calendars", {})
        entry = calendars.get(calendar_id)
        if entry is None and len(calendars) == 1:
            entry = next(iter(calendars.values()))
        if not entry:
            return []

        intervals: list[tuple[datetime, datetime]] = []
        for item in entry.get("busy", []):
            start = datetime.fromisoformat(str(item["start"]).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(item["end"]).replace("Z", "+00:00"))
            intervals.append((start, end))
        return intervals

    async def _freebusy(
        self, doctor: Doctor, time_min: datetime, time_max: datetime
    ) -> list[tuple[datetime, datetime]]:
        body = {
            "timeMin": time_min.isoformat(),
            "timeMax": time_max.isoformat(),
            "timeZone": self._cfg.clinic.timezone,
            "items": [{"id": doctor.calendar_id}],
        }
        resp = await self._call(
            lambda: self._calendar.freebusy().query(body=body).execute(),
            lock=self._calendar_lock,
            calendar_access_doctor_id=doctor.id,
        )
        return self._parse_busy(resp, doctor.calendar_id)

    def _append_failed_log(self, payload: dict) -> None:
        path = Path(self._settings.sheets_failed_log_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("could not write sheets_failed log to %s", path)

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

        tz = now.tzinfo
        day_start = datetime.combine(query.date, time.min, tzinfo=tz)
        day_end = day_start + timedelta(days=1)

        slots = []
        for doctor in doctors:
            busy = await self._freebusy(doctor, day_start, day_end)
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

        tz = now.tzinfo
        key = req.booking_key()
        start_dt = datetime.combine(req.date, req.start, tzinfo=tz)
        end_dt = start_dt + timedelta(minutes=self._cfg.slot_minutes)
        day_start = datetime.combine(req.date, time.min, tzinfo=tz)
        day_end = day_start + timedelta(days=1)

        async with self._lock_for(doctor.id):
            # 1) Idempotency lookup.
            list_resp = await self._call(
                lambda: self._calendar.events()
                .list(
                    calendarId=doctor.calendar_id,
                    privateExtendedProperty=f"booking_key={key}",
                    timeMin=day_start.isoformat(),
                    timeMax=day_end.isoformat(),
                    singleEvents=True,
                )
                .execute(),
                lock=self._calendar_lock,
                calendar_access_doctor_id=doctor.id,
            )
            for event in (list_resp or {}).get("items", []):
                if event.get("status") != "cancelled":
                    booking_id = (
                        self._booking_id_from_event(event)
                        or self._stable_booking_id(key)
                    )
                    self._used_booking_ids.add(booking_id)
                    return BookingResult(
                        booking_id=booking_id,
                        calendar_event_id=event.get("id", ""),
                        doctor_id=doctor.id,
                        doctor_name=doctor.display_name,
                        date=req.date,
                        start=req.start,
                        end=end_dt.time(),
                        already_existed=True,
                        sheet_logged=True,
                    )

            # 2) Freebusy re-check for [start, end).
            slot_busy = await self._freebusy(doctor, start_dt, end_dt)
            if slot_busy:
                day_busy = await self._freebusy(doctor, day_start, day_end)
                free = compute_free_slots(
                    req.date, doctor, self._cfg, day_busy, now
                )
                alternatives = pick_offer_slots(
                    free, self._cfg.max_slots_offered
                )
                raise SlotUnavailableError(alternatives=alternatives)

            # 3) Insert the event (never with attendees).
            booking_id = self._new_booking_id()
            phone = normalize_indian_phone(req.phone_number) or req.phone_number
            body = {
                "summary": f"{req.patient_name} - "
                f"{req.reason or 'Consultation'}",
                "description": (
                    f"Booking ID: {booking_id}\n"
                    f"Phone: {phone}\nReason: {req.reason}\n"
                    f"Booked by AI receptionist (session {req.session_id})"
                ),
                "start": {
                    "dateTime": start_dt.isoformat(),
                    "timeZone": self._cfg.clinic.timezone,
                },
                "end": {
                    "dateTime": end_dt.isoformat(),
                    "timeZone": self._cfg.clinic.timezone,
                },
                "extendedProperties": {
                    "private": {
                        "booking_key": key,
                        "booking_id": booking_id,
                        "phone": phone,
                        "session_id": req.session_id,
                    }
                },
            }
            insert_resp = await self._call(
                lambda: self._calendar.events()
                .insert(calendarId=doctor.calendar_id, body=body)
                .execute(),
                lock=self._calendar_lock,
                calendar_access_doctor_id=doctor.id,
            )
            event_id = (insert_resp or {}).get("id", "")

            # 4) Sheets append. A failure here never fails the booking.
            now_ist = (
                now.astimezone(IST)
                if now.tzinfo is not None
                else now.replace(tzinfo=IST)
            )
            row = [
                now_ist.isoformat(timespec="seconds"),
                booking_id,
                req.patient_name,
                phone,
                req.date.isoformat(),
                req.start.strftime("%H:%M"),
                doctor.id,
                doctor.display_name,
                req.reason,
                event_id,
                "booked",
                req.session_id,
            ]
            sheet_logged = True
            try:
                await self._call(
                    lambda: self._sheets.spreadsheets()
                    .values()
                    .append(
                        spreadsheetId=self._settings.google_sheet_id,
                        range=(
                            f"{self._settings.google_sheet_appointments_tab}"
                            "!A:L"
                        ),
                        valueInputOption="RAW",
                        insertDataOption="INSERT_ROWS",
                        body={"values": [row]},
                    )
                    .execute(),
                    lock=self._sheets_lock,
                )
            except StoreUnavailableError as exc:
                sheet_logged = False
                self._append_failed_log(
                    {
                        "kind": "appointment",
                        "booking_key": key,
                        "calendar_event_id": event_id,
                        "error": str(exc),
                        "row": row,
                    }
                )

            return BookingResult(
                booking_id=booking_id,
                calendar_event_id=event_id,
                doctor_id=doctor.id,
                doctor_name=doctor.display_name,
                date=req.date,
                start=req.start,
                end=end_dt.time(),
                already_existed=False,
                sheet_logged=sheet_logged,
            )

    async def log_callback(self, req: CallbackRequest) -> CallbackResult:
        now = self._clock.now()
        callback_id = uuid.uuid4().hex[:12]
        row = [
            now.isoformat(timespec="seconds"),
            callback_id,
            req.phone_number,
            req.notes,
            "pending",
            req.session_id,
        ]
        try:
            await self._call(
                lambda: self._sheets.spreadsheets()
                .values()
                .append(
                    spreadsheetId=self._settings.google_sheet_id,
                    range=f"{self._settings.google_sheet_callbacks_tab}!A:F",
                    valueInputOption="RAW",
                    insertDataOption="INSERT_ROWS",
                    body={"values": [row]},
                )
                .execute(),
                lock=self._sheets_lock,
            )
        except StoreUnavailableError as exc:
            # SPEC §3: a failed callback write must survive for replay.
            self._append_failed_log(
                {
                    "kind": "callback",
                    "callback_id": callback_id,
                    "phone": req.phone_number,
                    "notes": req.notes,
                    "session_id": req.session_id,
                    "error": str(exc),
                    "row": row,
                }
            )
            raise
        return CallbackResult(callback_id=callback_id, logged_at=now)

    async def ensure_sheet_headers(self) -> None:
        await self._ensure_tab_headers(
            self._settings.google_sheet_appointments_tab,
            APPOINTMENT_COLUMNS,
            "A1:L1",
        )
        await self._ensure_tab_headers(
            self._settings.google_sheet_callbacks_tab,
            CALLBACK_COLUMNS,
            "A1:F1",
        )

    async def _ensure_tab_headers(
        self, tab: str, columns: list[str], a1: str
    ) -> None:
        resp = await self._call(
            lambda: self._sheets.spreadsheets()
            .values()
            .get(
                spreadsheetId=self._settings.google_sheet_id,
                range=f"{tab}!{a1}",
            )
            .execute(),
            lock=self._sheets_lock,
        )
        values = (resp or {}).get("values") or []
        if values and any(values[0]):
            return
        await self._call(
            lambda: self._sheets.spreadsheets()
            .values()
            .update(
                spreadsheetId=self._settings.google_sheet_id,
                range=f"{tab}!{a1}",
                valueInputOption="RAW",
                body={"values": [columns]},
            )
            .execute(),
            lock=self._sheets_lock,
        )
