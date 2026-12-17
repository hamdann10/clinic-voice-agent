from datetime import date, datetime, time

import pytest

from app.booking.models import BookingValidationError
from app.booking.slots import (
    compute_free_slots,
    pick_offer_slots,
    validate_request_date,
)


def test_wednesday_dr_meera_nair_full_grid(cfg, fixed_clock):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    slots = compute_free_slots(date(2026, 11, 25), doctor, cfg, [], fixed_clock.now())
    assert len(slots) == 36
    assert slots[0].start == time(9, 0)
    assert slots[-1].start == time(18, 45)


def test_sunday_has_no_slots(cfg, fixed_clock):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    slots = compute_free_slots(date(2026, 11, 29), doctor, cfg, [], fixed_clock.now())
    assert slots == []


def test_holiday_has_no_slots(cfg, fixed_clock):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    slots = compute_free_slots(date(2026, 12, 25), doctor, cfg, [], fixed_clock.now())
    assert slots == []


def test_today_respects_min_lead(cfg, fixed_clock):
    now = fixed_clock.now()
    doctor = cfg.resolve_doctor("dr_meera_nair")
    slots = compute_free_slots(now.date(), doctor, cfg, [], now)
    assert slots[0].start == time(10, 30)


def test_busy_interval_removes_two_slots(cfg, fixed_clock):
    now = fixed_clock.now()
    tz = now.tzinfo
    doctor = cfg.resolve_doctor("dr_meera_nair")
    day = date(2026, 11, 25)
    busy = [
        (
            datetime(2026, 11, 25, 9, 0, tzinfo=tz),
            datetime(2026, 11, 25, 9, 30, tzinfo=tz),
        )
    ]
    slots = compute_free_slots(day, doctor, cfg, busy, now)
    starts = [slot.start for slot in slots]
    assert time(9, 0) not in starts
    assert time(9, 15) not in starts
    assert len(slots) == 34


def test_doctor_override_hours_closes_tuesday(cfg, fixed_clock):
    doctor = cfg.resolve_doctor("dr_priya_varma").model_copy(
        update={"working_hours": {"tue": []}}
    )
    slots = compute_free_slots(date(2026, 11, 24), doctor, cfg, [], fixed_clock.now())
    assert slots == []


def test_validate_request_date_rejects_past(cfg, fixed_clock):
    with pytest.raises(BookingValidationError) as exc:
        validate_request_date(date(2026, 11, 23), cfg, fixed_clock.now())
    assert exc.value.code == "date_in_past"


def test_validate_request_date_rejects_beyond_horizon(cfg, fixed_clock):
    with pytest.raises(BookingValidationError) as exc:
        validate_request_date(date(2026, 12, 20), cfg, fixed_clock.now())
    assert exc.value.code == "beyond_horizon"


def test_pick_offer_slots_first_middle_last(cfg, fixed_clock):
    doctor = cfg.resolve_doctor("dr_meera_nair")
    slots = compute_free_slots(date(2026, 11, 25), doctor, cfg, [], fixed_clock.now())
    picked = pick_offer_slots(slots, 3)
    assert [slot.start for slot in picked] == [time(9, 0), time(14, 30), time(18, 45)]
