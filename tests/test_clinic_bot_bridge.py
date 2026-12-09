import json

import httpx
import pytest

from app.notifications.clinic_bot import (
    ClinicBotBridge,
    normalize_indian_phone,
)


def _capture_transport(captured: dict, status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["header"] = request.headers.get("X-Internal-Key")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(status, json={"ok": status < 400})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+91 98765-43210", "919876543210"),
        ("9876543210", "919876543210"),
        ("09876543210", "919876543210"),
        ("+91-98765-43210", "919876543210"),
        ("91 98765 43210", "919876543210"),
    ],
)
def test_normalize_indian_phone_accepts_common_forms(raw, expected):
    assert normalize_indian_phone(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "12345", "98765", "1234567890", "+91 12345-67890", None],
)
def test_normalize_indian_phone_rejects_invalid_values(raw):
    assert normalize_indian_phone(raw) == ""


async def test_notify_booking_posts_exact_payload_and_header():
    captured: dict = {}
    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app/",
        internal_api_key="secret-key",
        transport=_capture_transport(captured),
    )

    ok = await bridge.notify_booking(
        patient_name="Rahul Menon",
        phone="+91 98765-43210",
        booking_id="DERO-1234",
        treatment="fever",
        date_str="12 Dec 2026",
        time_str="11:30 AM",
    )

    assert ok is True
    assert captured["method"] == "POST"
    assert (
        captured["url"]
        == "https://clinic-bot.up.railway.app/internal/voice-booking"
    )
    assert captured["header"] == "secret-key"
    assert captured["payload"] == {
        "patient_name": "Rahul Menon",
        "phone": "919876543210",
        "booking_id": "DERO-1234",
        "treatment": "fever",
        "date": "12 Dec 2026",
        "time": "11:30 AM",
        "booked": True,
    }


async def test_notify_unbooked_call_posts_empty_booking_fields():
    captured: dict = {}
    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app",
        internal_api_key="secret-key",
        transport=_capture_transport(captured),
    )

    ok = await bridge.notify_unbooked_call(phone="09876543210")

    assert ok is True
    assert captured["header"] == "secret-key"
    assert captured["payload"] == {
        "patient_name": "",
        "phone": "919876543210",
        "booking_id": "",
        "treatment": "",
        "date": "",
        "time": "",
        "booked": False,
    }


async def test_blank_config_is_a_disabled_noop():
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("disabled bridge must not perform HTTP calls")

    bridge = ClinicBotBridge(
        base_url="",
        internal_api_key="",
        transport=httpx.MockTransport(handler),
    )

    assert bridge.enabled is False
    assert (
        await bridge.notify_booking(
            patient_name="Rahul",
            phone="9876543210",
            booking_id="DERO-1234",
            treatment="fever",
            date_str="12 Dec 2026",
            time_str="11:30 AM",
        )
        is False
    )
    assert await bridge.notify_unbooked_call(phone="9876543210") is False


async def test_http_500_is_logged_and_returns_false():
    captured: dict = {}
    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app",
        internal_api_key="secret-key",
        transport=_capture_transport(captured, status=500),
    )

    ok = await bridge.notify_booking(
        patient_name="Rahul",
        phone="9876543210",
        booking_id="DERO-1234",
        treatment="fever",
        date_str="12 Dec 2026",
        time_str="11:30 AM",
    )

    assert ok is False
    assert captured["url"].endswith("/internal/voice-booking")


async def test_timeout_returns_false_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app",
        internal_api_key="secret-key",
        transport=httpx.MockTransport(handler),
    )

    ok = await bridge.notify_unbooked_call(phone="9876543210")

    assert ok is False


async def test_fire_booking_is_held_alive_until_drain():
    captured: dict = {}
    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app",
        internal_api_key="secret-key",
        transport=_capture_transport(captured),
    )

    task = bridge.fire_booking(
        patient_name="Rahul",
        phone="9876543210",
        booking_id="DERO-1234",
        treatment="fever",
        date_str="12 Dec 2026",
        time_str="11:30 AM",
    )

    assert task is not None
    await bridge.drain()
    assert captured["payload"]["booked"] is True


async def test_fire_unbooked_call_is_held_alive_until_drain():
    captured: dict = {}
    bridge = ClinicBotBridge(
        base_url="https://clinic-bot.up.railway.app",
        internal_api_key="secret-key",
        transport=_capture_transport(captured),
    )

    task = bridge.fire_unbooked_call(phone="+919876543210", patient_name="Rahul")

    assert task is not None
    await bridge.drain()
    assert captured["payload"]["booked"] is False
    assert captured["payload"]["patient_name"] == "Rahul"
