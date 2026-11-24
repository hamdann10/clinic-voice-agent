from datetime import date, datetime, time, timedelta

from app.booking.models import BookingValidationError, Slot
from app.config import ClinicConfig, Doctor

WEEKDAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _weekday_key(day: date) -> str:
    return WEEKDAY_KEYS[day.weekday()]


def _aware(day: date, clock_time: time, tz) -> datetime:
    return datetime.combine(day, clock_time, tzinfo=tz)


def validate_request_date(d: date, cfg: ClinicConfig, now: datetime) -> None:
    today = now.date()
    if d < today:
        raise BookingValidationError("date_in_past")
    if d > today + timedelta(days=cfg.booking_horizon_days):
        raise BookingValidationError("beyond_horizon")


def compute_free_slots(
    day: date,
    doctor: Doctor,
    cfg: ClinicConfig,
    busy: list[tuple[datetime, datetime]],
    now: datetime,
) -> list[Slot]:
    if day in cfg.holidays:
        return []

    windows = cfg.hours_for(doctor, _weekday_key(day))
    if not windows:
        return []

    tz = now.tzinfo
    slot_delta = timedelta(minutes=cfg.slot_minutes)

    candidates: list[tuple[datetime, datetime]] = []
    for window_start, window_end in windows:
        cursor = _aware(day, window_start, tz)
        end_bound = _aware(day, window_end, tz)
        while cursor + slot_delta <= end_bound:
            candidates.append((cursor, cursor + slot_delta))
            cursor += slot_delta

    def overlaps_busy(start: datetime, end: datetime) -> bool:
        for busy_start, busy_end in busy:
            if start < busy_end and end > busy_start:
                return True
        return False

    lead_cutoff = now + timedelta(minutes=cfg.min_lead_minutes)
    is_today = day == now.date()

    result: list[Slot] = []
    for start, end in candidates:
        if overlaps_busy(start, end):
            continue
        if is_today and start < lead_cutoff:
            continue
        result.append(
            Slot(
                doctor_id=doctor.id,
                doctor_name=doctor.display_name,
                date=day,
                start=start.time(),
                end=end.time(),
            )
        )

    result.sort(key=lambda slot: slot.start)
    return result


def pick_offer_slots(slots: list[Slot], n: int) -> list[Slot]:
    """Return up to ``n`` spread-out picks: first, middle, last when len > n."""
    if n <= 0:
        return []
    slots = list(slots)
    if len(slots) <= n:
        return slots
    if n == 1:
        return [slots[0]]
    if n == 2:
        return [slots[0], slots[-1]]
    if n == 3:
        return [slots[0], slots[len(slots) // 2], slots[-1]]

    last = len(slots) - 1
    indices: list[int] = []
    for i in range(n):
        idx = round(i * last / (n - 1))
        if idx not in indices:
            indices.append(idx)
    filler = 0
    while len(indices) < n and filler <= last:
        if filler not in indices:
            indices.append(filler)
        filler += 1
    indices.sort()
    return [slots[i] for i in indices[:n]]
