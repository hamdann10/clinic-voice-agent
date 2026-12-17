"""Contract tests for the clinic-bot single-writer store client.

All HTTP is mocked with ``httpx.MockTransport``; nothing here touches Railway.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.booking.clinic_bot_store import (
    DEFAULT_SERVICE,
    ClinicBotStore,
    _extract_suggested_times,
    format_12h_time,
    normalize_indian_phone,
    to_hhmm,
)

BASE_URL = "https://clinic-bot.up.railway.app"
API_KEY = "secret-key"


def make_store(handler, *, key: str = API_KEY) -> ClinicBotStore:
    return ClinicBotStore(
        base_url=BASE_URL,
        internal_api_key=key,
        transport=httpx.MockTransport(handler),
    )


def json_handler(
    captured: dict,
    body: dict,
    *,
    status: int = 200,
):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        captured["header"] = request.headers.get("X-Internal-Key")
        captured["timeout"] = request.extensions.get("timeout")
        if request.content:
            captured["payload"] = json.loads(request.content)
        else:
            captured["payload"] = None
        return httpx.Response(status, json=body)

    return handler


# ---- helpers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("9876543210", "919876543210"),
        ("09876543210", "919876543210"),
        ("919876543210", "919876543210"),
        ("+919876543210", "919876543210"),
        ("+91 98765-43210", "919876543210"),
        ("91 98765 43210", "919876543210"),
    ],
)
def test_normalize_indian_phone_accepts_common_forms(raw, expected):
    assert normalize_indian_phone(raw) == expected


@pytest.mark.parametrize(
    "raw", ["", "12345", "1234567890", "5876543210", None, "abcdefghij"]
)
def test_normalize_indian_phone_rejects_invalid_values(raw):
    assert normalize_indian_phone(raw) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("16:00", "4:00 PM"),
        ("09:30", "9:30 AM"),
        ("00:15", "12:15 AM"),
        ("12:00", "12:00 PM"),
        ("23:59", "11:59 PM"),
        ("11:30 AM", "11:30 AM"),
        ("4:00 pm", "4:00 pm"),
        ("", ""),
        ("not-a-time", "not-a-time"),
    ],
)
def test_format_12h_time(raw, expected):
    assert format_12h_time(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("16:00", "16:00"),
        ("16:00:00", "16:00"),
        ("09:30", "09:30"),
        ("4:00 PM", "16:00"),
        ("11:30 am", "11:30"),
        ("4 PM", "16:00"),
        ("12:00 AM", "00:00"),
        ("", ""),
        ("not-a-time", ""),
        (None, ""),
    ],
)
def test_to_hhmm_normalizes_clock_values(raw, expected):
    assert to_hhmm(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (["11:30", "16:00"], ["11:30 AM", "4:00 PM"]),
        ([{"display_time": "11:30 AM"}, {"time": "16:00"}], ["11:30 AM", "4:00 PM"]),
        ([{"start_time": "09:30"}], ["9:30 AM"]),
        ([], []),
        (None, []),
    ],
)
def test_extract_suggested_times_handles_both_shapes(raw, expected):
    assert _extract_suggested_times(raw) == expected


# ---- 1. availability --------------------------------------------------------


async def test_check_availability_sends_key_and_converts_times():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": True, "clinic_open": True, "slots": ["09:30", "16:00"]},
        )
    )

    result = await store.check_availability("2026-11-25", service="Skin")

    assert result["ok"] is True
    assert captured["method"] == "GET"
    assert captured["path"] == "/internal/availability"
    assert captured["params"] == {"date": "2026-11-25", "service": "Skin"}
    assert captured["header"] == API_KEY
    assert [slot["time"] for slot in result["slots"]] == ["09:30", "16:00"]
    assert [slot["display_time"] for slot in result["slots"]] == [
        "9:30 AM",
        "4:00 PM",
    ]
    assert result["suggested_slots"] == ["9:30 AM", "4:00 PM"]
    await store.aclose()


async def test_check_availability_respects_clinic_open_false():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": True, "clinic_open": False, "slots": ["10:00"]},
        )
    )

    result = await store.check_availability("2026-12-25")

    assert result["ok"] is True
    assert result["clinic_open"] is False
    assert result["slots"] == []
    await store.aclose()


async def test_check_availability_preserves_display_time_objects():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "ok": True,
                "clinic_open": True,
                "slots": [
                    {"time": "11:30", "display_time": "11:30 AM"},
                    {"start_time": "16:00", "doctor": "Dr. Meera Nair"},
                ],
            },
        )
    )

    result = await store.check_availability("2026-11-25")

    assert result["slots"][0]["display_time"] == "11:30 AM"
    assert result["slots"][1]["display_time"] == "4:00 PM"
    assert result["slots"][1]["doctor"] == "Dr. Meera Nair"
    await store.aclose()


# ---- 2. lookup --------------------------------------------------------------


async def test_lookup_bookings_returns_active_bookings_with_display_time():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "ok": True,
                "bookings": [
                    {
                        "booking_id": "DERO-1001",
                        "patient_name": "Rahul Menon",
                        "service": "Skin",
                        "appointment_date": "2026-11-25",
                        "start_time": "16:00",
                        "end_time": "16:15",
                        "status": "confirmed",
                    },
                    {
                        "booking_id": "DERO-1002",
                        "appointment_date": "2026-11-26",
                        "start_time": "10:00",
                        "status": "cancelled",
                    },
                ],
            },
        )
    )

    result = await store.lookup_bookings("+91 98765-43210")

    assert result["ok"] is True
    assert captured["path"] == "/internal/bookings"
    assert captured["params"] == {"phone": "919876543210"}
    assert result["count"] == 1
    booking = result["bookings"][0]
    assert booking["booking_id"] == "DERO-1001"
    assert booking["patient_name"] == "Rahul Menon"
    assert booking["service"] == "Skin"
    assert booking["appointment_date"] == "2026-11-25"
    assert booking["start_time"] == "16:00"
    assert booking["end_time"] == "16:15"
    assert booking["display_time"] == "4:00 PM"
    assert booking["status"] == "confirmed"
    await store.aclose()


async def test_lookup_bookings_invalid_phone_never_calls_backend():
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("invalid phone must not hit the backend")

    store = make_store(handler)
    result = await store.lookup_bookings("12345")

    assert result["ok"] is False
    assert result["error"] == "invalid_phone"
    await store.aclose()


# ---- 3. booking -------------------------------------------------------------


async def test_book_appointment_posts_payload_and_returns_display_time():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": True, "booking_id": "DERO-2002", "date": "2026-11-25"},
        )
    )

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul Menon",
        service="Skin",
        date="2026-11-25",
        start_time="16:00",
        notes="fever",
        doctor="Dr. Meera Nair",
    )

    assert result["ok"] is True
    assert result["booking_id"] == "DERO-2002"
    assert result["doctor"] == "Dr. Meera Nair"
    assert result["display_time"] == "4:00 PM"
    assert captured["method"] == "POST"
    assert captured["path"] == "/internal/voice-booking"
    # Exact clinic-bot body: ``start_time`` (never ``time``/``treatment``).
    assert captured["payload"] == {
        "booked": True,
        "phone": "919876543210",
        "patient_name": "Rahul Menon",
        "service": "Skin",
        "date": "2026-11-25",
        "start_time": "16:00",
        "doctor": "Dr. Meera Nair",
        "notes": "fever",
    }
    await store.aclose()


async def test_book_appointment_requires_doctor_before_posting():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True, "booking_id": "B1"}))

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="Skin",
        date="2026-11-25",
        start_time="16:00",
        doctor="   ",
    )

    assert result["ok"] is False
    assert result["error"] == "missing_doctor"
    assert captured == {}
    await store.aclose()


async def test_book_appointment_normalizes_spoken_start_time():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True, "booking_id": "B1"}))

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="Skin",
        date="2026-11-25",
        start_time="4:00 PM",
        doctor="Dr. Arjun Menon",
    )

    assert result["ok"] is True
    assert captured["payload"]["start_time"] == "16:00"
    assert captured["payload"]["doctor"] == "Dr. Arjun Menon"
    assert result["display_time"] == "4:00 PM"
    await store.aclose()


async def test_book_appointment_falls_back_to_reason_for_service():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True, "booking_id": "B1"}))

    await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="",
        date="2026-11-25",
        start_time="16:00",
        notes="skin allergy",
        doctor="Dr. Meera Nair",
    )

    assert captured["payload"]["service"] == "skin allergy"
    await store.aclose()


async def test_book_appointment_never_sends_blank_service():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True, "booking_id": "B1"}))

    await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="",
        date="2026-11-25",
        start_time="16:00",
        doctor="Dr. Meera Nair",
    )

    assert captured["payload"]["service"] == DEFAULT_SERVICE
    assert captured["payload"]["service"].strip()
    await store.aclose()


async def test_http_200_ok_false_slot_unavailable_is_failure():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "ok": False,
                "error": "slot_unavailable",
                "suggested_slots": [
                    {"display_time": "11:30 AM", "time": "11:30"},
                    {"time": "09:30"},
                ],
            },
        )
    )

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="Skin",
        date="2026-11-25",
        start_time="16:00",
        doctor="Dr. Meera Nair",
    )

    assert result["ok"] is False
    assert result["error"] == "slot_unavailable"
    assert result["suggested_slots"] == ["11:30 AM", "9:30 AM"]
    await store.aclose()


# ---- 4. unbooked call -------------------------------------------------------


async def test_log_unbooked_call_posts_booked_false():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True}))

    result = await store.log_unbooked_call(
        phone="09876543210", patient_name="Rahul"
    )

    assert result["ok"] is True
    assert captured["path"] == "/internal/voice-booking"
    assert captured["payload"] == {
        "booked": False,
        "phone": "919876543210",
        "patient_name": "Rahul",
        "service": "",
        "date": "",
        "start_time": "",
        "notes": "",
    }
    await store.aclose()


async def test_fire_unbooked_call_is_held_alive_until_drain():
    captured: dict = {}
    store = make_store(json_handler(captured, {"ok": True}))

    task = store.fire_unbooked_call(phone="9876543210", patient_name="Rahul")

    assert task is not None
    await store.drain()
    assert captured["payload"]["booked"] is False
    assert captured["payload"]["patient_name"] == "Rahul"
    await store.aclose()


# ---- 5. cancel --------------------------------------------------------------


async def test_cancel_appointment_posts_payload():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": True, "booking_id": "DERO-1001", "status": "cancelled"},
        )
    )

    result = await store.cancel_appointment(
        phone="9876543210",
        booking_id="DERO-1001",
        reason="caller requested",
    )

    assert result["ok"] is True
    assert result["status"] == "cancelled"
    assert captured["path"] == "/internal/voice-cancel"
    assert captured["payload"] == {
        "phone": "919876543210",
        "booking_id": "DERO-1001",
        "reason": "caller requested",
    }
    await store.aclose()


async def test_http_200_ok_false_not_found_is_failure():
    captured: dict = {}
    store = make_store(
        json_handler(captured, {"ok": False, "error": "not_found"})
    )

    result = await store.cancel_appointment(
        phone="9876543210", booking_id="DERO-9999"
    )

    assert result["ok"] is False
    assert result["error"] == "not_found"
    await store.aclose()


async def test_http_400_invalid_booking_id_is_failure():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": False, "error": "invalid_booking_id"},
            status=400,
        )
    )

    result = await store.cancel_appointment(
        phone="9876543210", booking_id="nope"
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_booking_id"
    await store.aclose()


# ---- 6. reschedule ----------------------------------------------------------


async def test_reschedule_appointment_posts_payload():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "ok": True,
                "booking_id": "DERO-1001",
                "appointment_date": "2026-11-26",
                "start_time": "09:30",
            },
        )
    )

    result = await store.reschedule_appointment(
        phone="9876543210",
        booking_id="DERO-1001",
        new_date="2026-11-26",
        new_start_time="09:30",
    )

    assert result["ok"] is True
    assert result["appointment_date"] == "2026-11-26"
    assert result["display_time"] == "9:30 AM"
    assert captured["path"] == "/internal/voice-reschedule"
    assert captured["payload"] == {
        "phone": "919876543210",
        "booking_id": "DERO-1001",
        "new_date": "2026-11-26",
        "new_start_time": "09:30",
    }
    await store.aclose()


async def test_reschedule_slot_unavailable_returns_suggestions():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "ok": False,
                "error": "slot_unavailable",
                "suggested_slots": ["11:30", "16:00"],
            },
        )
    )

    result = await store.reschedule_appointment(
        phone="9876543210",
        booking_id="DERO-1001",
        new_date="2026-11-26",
        new_start_time="09:30",
    )

    assert result["ok"] is False
    assert result["error"] == "slot_unavailable"
    assert result["suggested_slots"] == ["11:30 AM", "4:00 PM"]
    await store.aclose()


async def test_reschedule_not_found_is_failure():
    captured: dict = {}
    store = make_store(
        json_handler(captured, {"ok": False, "error": "not_found"})
    )

    result = await store.reschedule_appointment(
        phone="9876543210",
        booking_id="DERO-404",
        new_date="2026-11-26",
        new_start_time="09:30",
    )

    assert result["ok"] is False
    assert result["error"] == "not_found"
    await store.aclose()


# ---- 7. callback ------------------------------------------------------------


async def test_log_callback_posts_payload():
    captured: dict = {}
    store = make_store(
        json_handler(captured, {"ok": True, "callback_id": "CB-77"})
    )

    result = await store.log_callback(
        phone="9876543210",
        patient_name="Rahul",
        reason="wants staff",
        preferred_time="evening",
    )

    assert result["ok"] is True
    assert result["callback_id"] == "CB-77"
    assert captured["path"] == "/internal/voice-callback"
    assert captured["payload"] == {
        "phone": "919876543210",
        "patient_name": "Rahul",
        "reason": "wants staff",
        "preferred_time": "evening",
    }
    await store.aclose()


# ---- HTTP / transport failures ----------------------------------------------


async def test_http_400_invalid_date_is_structured_failure():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"ok": False, "error": "invalid_date"},
            status=400,
        )
    )

    result = await store.check_availability("not-a-date")

    assert result["ok"] is False
    assert result["error"] == "invalid_date"
    await store.aclose()


async def test_http_400_fastapi_detail_is_preserved():
    """FastAPI puts the reason in ``detail``; never rewrite it as generic."""
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {"detail": "invalid_time"},
            status=400,
        )
    )

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="Skin",
        date="2026-11-25",
        start_time="whenever",
        doctor="Dr. Meera Nair",
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_time"
    assert result["error"] != "invalid_request"
    await store.aclose()


async def test_http_422_validation_detail_names_the_field():
    captured: dict = {}
    store = make_store(
        json_handler(
            captured,
            {
                "detail": [
                    {
                        "type": "missing",
                        "loc": ["body", "service"],
                        "msg": "Field required",
                    }
                ]
            },
            status=422,
        )
    )

    result = await store.book_appointment(
        phone="9876543210",
        patient_name="Rahul",
        service="Skin",
        date="2026-11-25",
        start_time="16:00",
        doctor="Dr. Meera Nair",
    )

    assert result["ok"] is False
    assert "body.service" in result["error"]
    assert "Field required" in result["error"]
    await store.aclose()


async def test_http_500_returns_backend_unavailable():
    captured: dict = {}
    store = make_store(
        json_handler(captured, {"ok": False}, status=500)
    )

    result = await store.lookup_bookings("9876543210")

    assert result["ok"] is False
    assert result["error"] == "backend_unavailable"
    await store.aclose()


async def test_timeout_returns_backend_unavailable_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    store = make_store(handler)

    result = await store.check_availability("2026-11-25")

    assert result["ok"] is False
    assert result["error"] == "backend_unavailable"
    await store.aclose()


async def test_client_uses_ten_second_timeout():
    store = make_store(lambda _request: httpx.Response(200, json={"ok": True}))

    assert store._client.timeout.read == 10.0
    assert store._client.timeout.connect == 10.0
    assert store._client.timeout.write == 10.0
    assert store._client.timeout.pool == 10.0
    await store.aclose()
