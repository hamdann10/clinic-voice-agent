import asyncio
import json
from datetime import date, time
from unittest.mock import MagicMock

import httplib2
import pytest
from googleapiclient.errors import HttpError

from app.booking.google_store import GoogleBookingStore
from app.booking.models import (
    AvailabilityQuery,
    BookingRequest,
    CallbackRequest,
    SlotUnavailableError,
    StoreUnavailableError,
)
from app.settings import Settings


def _http_error(status: int) -> HttpError:
    response = httplib2.Response({"status": status})
    response.reason = "error"
    return HttpError(response, b"boom")


def _settings(tmp_path) -> Settings:
    return Settings(
        booking_store="google",
        google_sheet_id="sheet123",
        google_sheet_appointments_tab="Appointments",
        google_sheet_callbacks_tab="Callbacks",
        google_service_account_file=tmp_path / "service_account.json",
        sheets_failed_log_path=tmp_path / "sheets_failed.jsonl",
        sarvam_api_key="test-sarvam-key",
        groq_api_key="test-groq-key",
    )


def _calendar(doctor, *, busy=None, items=None, insert_id="evt_new") -> MagicMock:
    calendar = MagicMock()
    calendar.events.return_value.list.return_value.execute.return_value = {
        "items": items or []
    }
    calendar.freebusy.return_value.query.return_value.execute.return_value = {
        "calendars": {doctor.calendar_id: {"busy": busy or []}}
    }
    calendar.events.return_value.insert.return_value.execute.return_value = {
        "id": insert_id
    }
    return calendar


def _sheets() -> MagicMock:
    sheets = MagicMock()
    (
        sheets.spreadsheets.return_value.values.return_value.append.return_value.execute.return_value
    ) = {}
    return sheets


def _request(**overrides) -> BookingRequest:
    data = dict(
        patient_name="Rahul Menon",
        phone_number="9876543210",
        date=date(2026, 11, 25),
        start=time(10, 30),
        doctor_id="dr_meera_nair",
        reason="fever",
        session_id="sess123",
    )
    data.update(overrides)
    return BookingRequest(**data)


def _store(tmp_path, cfg, clock, calendar, sheets) -> GoogleBookingStore:
    return GoogleBookingStore(
        _settings(tmp_path),
        cfg,
        clock,
        calendar_service=calendar,
        sheets_service=sheets,
    )


async def test_freebusy_body_uses_calendar_id_and_timezone(
    cfg, fixed_clock, tmp_path
):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    calendar = _calendar(doctor)
    store = _store(tmp_path, cfg, fixed_clock, calendar, _sheets())

    await store.get_availability(
        AvailabilityQuery(date=date(2026, 11, 25), doctor_id="dr_meera_nair")
    )

    _, kwargs = calendar.freebusy.return_value.query.call_args
    body = kwargs["body"]
    assert body["timeZone"] == "Asia/Kolkata"
    assert body["items"] == [{"id": doctor.calendar_id}]


async def test_busy_freebusy_raises_slot_unavailable(cfg, fixed_clock, tmp_path):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    busy = [
        {
            "start": "2026-11-25T10:30:00+05:30",
            "end": "2026-11-25T10:45:00+05:30",
        }
    ]
    calendar = _calendar(doctor, busy=busy)
    store = _store(tmp_path, cfg, fixed_clock, calendar, _sheets())

    with pytest.raises(SlotUnavailableError):
        await store.book(_request())

    calendar.events.return_value.insert.assert_not_called()


async def test_idempotency_hit_returns_existing(cfg, fixed_clock, tmp_path):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    calendar = _calendar(
        doctor, items=[{"id": "evt_existing", "status": "confirmed"}]
    )
    store = _store(tmp_path, cfg, fixed_clock, calendar, _sheets())

    result = await store.book(_request())

    assert result.already_existed is True
    assert result.calendar_event_id == "evt_existing"
    calendar.events.return_value.insert.assert_not_called()


async def test_insert_body_has_booking_key_and_no_attendees(
    cfg, fixed_clock, tmp_path
):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    calendar = _calendar(doctor)
    store = _store(tmp_path, cfg, fixed_clock, calendar, _sheets())

    req = _request()
    result = await store.book(req)

    _, kwargs = calendar.events.return_value.insert.call_args
    body = kwargs["body"]
    assert body["extendedProperties"]["private"]["booking_key"] == req.booking_key()
    assert "attendees" not in body
    assert result.sheet_logged is True
    assert result.calendar_event_id == "evt_new"


async def test_sheets_5xx_logs_and_keeps_booking(
    cfg, fixed_clock, tmp_path, monkeypatch
):
    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    doctor = cfg.resolve_doctor("dr_meera_nair")
    calendar = _calendar(doctor)
    sheets = _sheets()
    (
        sheets.spreadsheets.return_value.values.return_value.append.return_value
    ).execute.side_effect = [_http_error(500) for _ in range(3)]
    store = _store(tmp_path, cfg, fixed_clock, calendar, sheets)

    result = await store.book(_request())

    assert result.sheet_logged is False
    log_path = tmp_path / "sheets_failed.jsonl"
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["kind"] == "appointment"


async def test_calendar_5xx_retries_then_store_unavailable(
    cfg, fixed_clock, tmp_path, monkeypatch
):
    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    doctor = cfg.resolve_doctor("dr_meera_nair")
    calendar = _calendar(doctor)
    execute = calendar.freebusy.return_value.query.return_value.execute
    execute.side_effect = [_http_error(503) for _ in range(3)]
    store = _store(tmp_path, cfg, fixed_clock, calendar, _sheets())

    with pytest.raises(StoreUnavailableError):
        await store.get_availability(
            AvailabilityQuery(date=date(2026, 11, 25), doctor_id="dr_meera_nair")
        )

    assert execute.call_count == 3


async def test_callback_failure_logs_kind_callback(
    cfg, fixed_clock, tmp_path, monkeypatch
):
    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    doctor = cfg.resolve_doctor("dr_meera_nair")
    sheets = _sheets()
    (
        sheets.spreadsheets.return_value.values.return_value.append.return_value
    ).execute.side_effect = [_http_error(503) for _ in range(3)]
    store = _store(tmp_path, cfg, fixed_clock, _calendar(doctor), sheets)

    with pytest.raises(StoreUnavailableError):
        await store.log_callback(
            CallbackRequest(
                phone_number="9876543210",
                notes="caller wants staff",
                session_id="sess123",
            )
        )

    log_path = tmp_path / "sheets_failed.jsonl"
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["kind"] == "callback"
    assert payload["phone"] == "+919876543210"
    assert payload["notes"] == "caller wants staff"
