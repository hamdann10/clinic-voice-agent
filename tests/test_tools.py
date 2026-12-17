import json

from app.brain.tools import TOOL_SCHEMAS, ToolExecutor


def make_executor(memory_store, cfg, fixed_clock, session_id="sess_tools"):
    return ToolExecutor(memory_store, cfg, fixed_clock, session_id)


def book_args(**overrides):
    data = {
        "patient_name": "Rahul Menon",
        "phone_number": "9876543210",
        "date": "2026-11-25",
        "time_slot": "10:30",
        "doctor_name": "meera",
        "reason": "fever",
    }
    data.update(overrides)
    return data


def test_tool_schemas_shape():
    names = [schema["function"]["name"] for schema in TOOL_SCHEMAS]
    assert names == ["check_availability", "book_appointment", "log_callback_request"]
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"


async def test_check_availability_any_doctor(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps({"date": "2026-11-25", "doctor_name": None}),
    )

    assert result["ok"] is True
    assert result["date"] == "2026-11-25"
    assert result["weekday"] == "Wednesday"
    assert 0 < len(result["slots"]) <= cfg.max_slots_offered
    assert result["total_free"] > len(result["slots"])
    assert result["reason_if_empty"] is None


async def test_check_availability_preferred_time_is_returned_alone(
    memory_store, cfg, fixed_clock
):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps(
            {"date": "2026-11-25", "preferred_time": "10:30"}
        ),
    )

    assert result["ok"] is True
    assert result["requested_time"] == "10:30"
    assert result["requested_time_available"] is True
    assert [slot["time"] for slot in result["slots"]] == ["10:30"]


async def test_check_availability_unavailable_time_returns_closest_two(
    memory_store, cfg, fixed_clock
):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps(
            {"date": "2026-11-25", "preferred_time": "13:00"}
        ),
    )

    assert result["ok"] is True
    assert result["requested_time"] == "13:00"
    assert result["requested_time_available"] is False
    assert [slot["time"] for slot in result["slots"]] == ["12:45", "12:30"]


async def test_check_availability_priya_only(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)
    priya = cfg.resolve_doctor("പ്രിയ")

    result = await executor.execute(
        "check_availability",
        json.dumps({"date": "2026-11-25", "doctor_name": "പ്രിയ"}),
    )

    assert result["ok"] is True
    assert result["slots"]
    assert result["doctor"] == priya.display_name
    assert all(slot["doctor"] == priya.display_name for slot in result["slots"])
    assert all(
        slot["doctor_ml"] == priya.display_name_ml for slot in result["slots"]
    )


async def test_check_availability_unknown_doctor(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps({"date": "2026-11-25", "doctor_name": "Dr. Nobody"}),
    )

    assert result["ok"] is False
    assert result["error"] == "unknown_doctor"
    assert result["valid_doctors"] == [d.display_name for d in cfg.doctors]


async def test_check_availability_past_date(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps({"date": "2026-11-23", "doctor_name": None}),
    )

    assert result["ok"] is False
    assert result["error"] == "date_in_past"


async def test_book_appointment_success(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)
    meera = cfg.resolve_doctor("meera")

    result = await executor.execute(
        "book_appointment", json.dumps(book_args())
    )

    assert result["ok"] is True
    assert result["already_existed"] is False
    assert result["time"] == "10:30"
    assert result["date"] == "2026-11-25"
    assert result["doctor"] == "Dr. Meera Nair"
    assert result["doctor_ml"] == meera.display_name_ml
    assert result["booking_id"] in executor.successful_booking_ids
    assert len(memory_store.bookings) == 1


async def test_book_appointment_sends_canonical_doctor_to_store(
    cfg, fixed_clock
):
    class CapturingStore:
        def __init__(self) -> None:
            self.kwargs = None

        async def book_appointment(self, **kwargs):
            self.kwargs = kwargs
            return {
                "ok": True,
                "booked": True,
                "booking_id": "B-canonical",
                "doctor": kwargs["doctor"],
                "service": kwargs["service"],
                "date": kwargs["date"],
                "start_time": kwargs["start_time"],
            }

    store = CapturingStore()
    executor = ToolExecutor(store, cfg, fixed_clock, "sess_canonical")

    result = await executor.execute(
        "book_appointment",
        json.dumps(book_args(doctor_name="priya")),
    )

    assert result["ok"] is True
    assert result["doctor"] == "Dr. Priya Varma"
    assert store.kwargs["doctor"] == "Dr. Priya Varma"


async def test_check_availability_any_doctor_uses_service_match(
    memory_store, cfg, fixed_clock
):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "check_availability",
        json.dumps(
            {
                "date": "2026-11-25",
                "doctor_name": None,
                "service": "Hair & Scalp Consultation",
            }
        ),
    )

    assert result["ok"] is True
    assert result["doctor"] == "Dr. Priya Varma"
    assert all(slot["doctor"] == "Dr. Priya Varma" for slot in result["slots"])


async def test_book_appointment_retry_is_idempotent(
    memory_store, cfg, fixed_clock
):
    executor = make_executor(memory_store, cfg, fixed_clock)

    first = await executor.execute("book_appointment", json.dumps(book_args()))
    second = await executor.execute("book_appointment", json.dumps(book_args()))

    assert first["ok"] is True
    assert second["ok"] is True
    assert second["already_existed"] is True
    assert second["booking_id"] == first["booking_id"]
    assert len(memory_store.bookings) == 1


async def test_book_appointment_slot_taken(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    first = await executor.execute("book_appointment", json.dumps(book_args()))
    assert first["ok"] is True

    second = await executor.execute(
        "book_appointment",
        json.dumps(book_args(phone_number="9123456789")),
    )

    assert second["ok"] is False
    assert second["error"] == "slot_taken"
    assert 1 <= len(second["alternatives"]) <= cfg.max_slots_offered
    assert all("time" in alt for alt in second["alternatives"])


async def test_book_appointment_invalid_phone(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "book_appointment",
        json.dumps(book_args(phone_number="12345")),
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_phone"
    assert executor.successful_booking_ids == set()


async def test_malformed_json_is_invalid_arguments(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute("check_availability", "{not-json")

    assert result["ok"] is False
    assert result["error"] == "invalid_arguments"
    assert result["message"]


async def test_missing_fields_is_invalid_arguments(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "book_appointment", json.dumps({"patient_name": "Rahul"})
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_arguments"


async def test_unknown_tool(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute("delete_everything", "{}")

    assert result == {"ok": False, "error": "unknown_tool"}


async def test_log_callback_request_success(memory_store, cfg, fixed_clock):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "log_callback_request",
        json.dumps({"phone_number": "9876543210", "notes": "wants staff"}),
    )

    assert result["ok"] is True
    assert result["callback_id"]
    assert len(memory_store.callbacks) == 1


async def test_log_callback_request_invalid_phone(
    memory_store, cfg, fixed_clock
):
    executor = make_executor(memory_store, cfg, fixed_clock)

    result = await executor.execute(
        "log_callback_request",
        json.dumps({"phone_number": "abc", "notes": "wants staff"}),
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_phone"
    assert memory_store.callbacks == []
