from datetime import date, time

import pytest

from app.booking.models import (
    AvailabilityQuery,
    BookingRequest,
    BookingValidationError,
    SlotUnavailableError,
)


def make_request(**overrides) -> BookingRequest:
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


async def test_book_success(memory_store):
    req = make_request()
    result = await memory_store.book(req)

    assert result.booking_id == req.booking_key()
    assert result.already_existed is False
    assert result.doctor_id == "dr_meera_nair"
    assert result.start == time(10, 30)
    assert result.end == time(10, 45)
    assert req.booking_key() in memory_store.bookings


async def test_retry_is_idempotent(memory_store):
    req = make_request()
    first = await memory_store.book(req)
    second = await memory_store.book(req)

    assert first.already_existed is False
    assert second.already_existed is True
    assert second.booking_id == first.booking_id
    assert len(memory_store.bookings) == 1


async def test_slot_taken_returns_alternatives(memory_store, cfg):
    await memory_store.book(make_request())

    with pytest.raises(SlotUnavailableError) as exc:
        await memory_store.book(make_request(phone_number="9123456789"))

    alternatives = exc.value.alternatives
    assert 1 <= len(alternatives) <= cfg.max_slots_offered
    assert all(slot.date == date(2026, 11, 25) for slot in alternatives)
    assert len(memory_store.bookings) == 1


def test_invalid_phone_rejected():
    with pytest.raises(BookingValidationError) as exc:
        make_request(phone_number="12345")
    assert exc.value.code == "invalid_phone"


async def test_past_date_rejected(memory_store):
    with pytest.raises(BookingValidationError) as exc:
        await memory_store.book(make_request(date=date(2026, 11, 23)))
    assert exc.value.code == "date_in_past"


async def test_off_grid_time_rejected(memory_store):
    with pytest.raises(BookingValidationError) as exc:
        await memory_store.book(make_request(start=time(9, 7)))
    assert exc.value.code == "not_on_slot_grid"


async def test_get_availability_lists_slots(memory_store):
    result = await memory_store.get_availability(
        AvailabilityQuery(date=date(2026, 11, 25), doctor_id="dr_meera_nair")
    )
    assert len(result.slots) == 36
    assert result.reason_if_empty is None
