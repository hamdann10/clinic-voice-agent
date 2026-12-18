import json
import logging
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.booking.clinic_bot_store import ClinicBotStore
from app.booking.models import BookingRequest
from app.brain.llm import (
    GroqLLMClient,
    LLMRateLimited,
    LLMTextDelta,
    LLMToolCall,
    ScriptedLLMClient,
)
from app.brain.receptionist import (
    APPOINTMENT_CHANGES_RULES,
    BRAIN_TOOL_SCHEMAS,
    BrainTextDelta,
    BrainToolFinished,
    BrainToolStarted,
    BrainTurnComplete,
    CALLBACK_INSTRUCTION,
    CALLER_PHONE_CONTEXT,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.prompts import build_system_prompt
from app.brain.tools import TOOL_SCHEMAS, ToolExecutor
from app.clock import FixedClock
from app.speech.tts_normalizer import normalize_for_tts


def make_brain(
    cfg,
    fixed_clock,
    memory_store,
    script,
    session_id="sess_brain",
    store=None,
):
    llm = ScriptedLLMClient(script)
    tools = ToolExecutor(memory_store, cfg, fixed_clock, session_id)
    brain = ReceptionistBrain(
        llm,
        tools,
        cfg,
        fixed_clock,
        store=store if store is not None else memory_store,
    )
    return brain, llm, tools


async def seed_booking(
    memory_store,
    *,
    phone: str = "9876543210",
    start: time = time(10, 30),
):
    return await memory_store.book(
        BookingRequest(
            patient_name="Rahul Menon",
            phone_number=phone,
            date=date(2026, 11, 25),
            start=start,
            doctor_id="dr_meera_nair",
            reason="fever",
            session_id="seed",
        )
    )


async def collect(brain, state, user_text):
    return [event async for event in brain.respond(state, user_text)]


def test_system_prompt_collects_name_without_speaking_it(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert "NEVER say, repeat, or read back the caller's name" in prompt
    assert "book_appointment.patient_name" in prompt
    assert "log_callback_request notes" in prompt
    assert (
        "Phone known? Ask once with the caller's exact selected date, time, "
        "and service: വിളിച്ച ഈ നമ്പറിൽ തന്നെ <DAY_LABEL> "
        "<PERIOD_AND_12H_TIME> <SERVICE> ബുക്ക് ചെയ്യട്ടെ?\n"
    ) in prompt
    assert (
        "Phone just collected? Ask once with the caller's exact selected "
        "date, time, and service: <DAY_LABEL> <PERIOD_AND_12H_TIME> "
        "<SERVICE> ബുക്ക് ചെയ്യട്ടെ?\n"
    ) in prompt
    assert "വിളിച്ച നമ്പറിൽ തന്നെയാണോ?" not in prompt
    assert "ശരി, നമ്പർ ഒന്ന് പറയാമോ?" in prompt
    assert (
        "Receptionist: വിളിച്ച ഈ നമ്പറിൽ തന്നെ <DAY_LABEL> "
        "<PERIOD_AND_12H_TIME> <SERVICE> ബുക്ക് ചെയ്യട്ടെ?"
    ) in prompt
    assert (
        "ശരി, <DAY_LABEL> <PERIOD_AND_12H_TIME> ബുക്ക് ചെയ്തിട്ടുണ്ട്. "
        "ഈ നമ്പറിൽ വാട്സ്ആപ്പുണ്ടെങ്കിൽ വിവരങ്ങൾ എത്തും."
    ) in prompt
    assert (
        "ശരി, അപ്പോയിന്റ്മെന്റ് <DAY_LABEL> <PERIOD_AND_12H_TIME>-ലേക്ക് "
        "മാറ്റിയിട്ടുണ്ട്. ഈ നമ്പറിൽ വാട്സ്ആപ്പുണ്ടെങ്കിൽ വിവരങ്ങൾ എത്തും."
    ) in prompt
    assert "വിവരങ്ങൾ വാട്സ്ആപ്പിൽ അയച്ചിട്ടുണ്ട്." not in prompt
    assert "[Name]" not in prompt
    assert "quick buttons" not in prompt


def test_system_prompt_asks_doctor_first_and_lists_active_roster(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert "DOCTOR-FIRST BOOKING FLOW" in prompt
    assert "ASK THE DOCTOR FIRST" in prompt
    assert "confirm that choice aloud" in prompt
    for doctor in cfg.doctors:
        assert doctor.display_name in prompt
        assert doctor.specialty in prompt
    assert "Hair, scalp, or pigmentation: Dr. Priya" in prompt
    assert "Laser or scars: Dr. Arjun" in prompt
    assert (
        "General skin, acne, anti-aging, HydraFacial, or no clear match: "
        "Dr. Meera"
    ) in prompt


def test_caller_phone_context_keeps_number_confirmation():
    text = CALLER_PHONE_CONTEXT.format(phone="9876543210")

    assert (
        "വിളിച്ച ഈ നമ്പറിൽ തന്നെ <DAY_LABEL> <PERIOD_AND_12H_TIME> "
        "<SERVICE> ബുക്ക് ചെയ്യട്ടെ?"
    ) in text
    assert "വിളിച്ച നമ്പറിൽ തന്നെയാണോ?" not in text
    assert "2 മണിക്ക്" not in text
    assert "നാളെ" not in text
    assert "ശരി, നമ്പർ ഒന്ന് പറയാമോ?" in text
    assert "NEVER reuse any placeholder or example time or date" in text
    assert "Do not ask them to say or read back the number" in text
    assert "different number" in text


def test_system_prompt_removes_hardcoded_example_times_and_adds_mapping(
    cfg, fixed_clock
):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert "2 മണിക്ക്" not in prompt
    assert "ഉച്ചയ്ക്ക് 2 മണിക്ക്" not in prompt
    assert "10:30" not in prompt
    assert "4:30" not in prompt
    assert "<DAY_LABEL>" in prompt
    assert "<PERIOD_AND_12H_TIME>" in prompt
    assert "<SERVICE>" in prompt
    assert (
        "Morning (AM): 9 AM = 09:00, 10 AM = 10:00, 11 AM = 11:00, "
        "12 PM = 12:00"
    ) in prompt
    assert (
        "Afternoon/Evening (PM): 2 PM = 14:00, 3 PM = 15:00, "
        "4 PM = 16:00, 5 PM = 17:00, 6 PM = 18:00"
    ) in prompt
    assert "NEVER reuse any placeholder, example, or earlier slot time" in prompt
    assert (
        "that exact requested time is unavailable BEFORE offering any "
        "alternatives"
    ) in prompt


def test_appointment_changes_rules_cover_doctor_readback_and_waitlist():
    assert "doctor_name" in APPOINTMENT_CHANGES_RULES
    assert "patient name" in APPOINTMENT_CHANGES_RULES
    assert (
        "never claim the freed slot is automatically sent or offered to "
        "waitlisted patients" in APPOINTMENT_CHANGES_RULES
    )


def test_callback_tool_schema_has_optional_patient_and_preferred_time():
    schema = next(
        item
        for item in TOOL_SCHEMAS
        if item["function"]["name"] == "log_callback_request"
    )
    params = schema["function"]["parameters"]
    assert set(params["properties"]) == {
        "phone_number",
        "notes",
        "patient_name",
        "preferred_time",
    }
    assert params["properties"]["patient_name"]["type"] == "string"
    assert params["properties"]["preferred_time"]["type"] == "string"
    assert params["required"] == ["phone_number", "notes"]


def test_brain_tool_descriptions_include_time_mapping():
    schemas = {
        schema["function"]["name"]: schema["function"]
        for schema in BRAIN_TOOL_SCHEMAS
    }
    for name in ("check_availability", "book_appointment"):
        description = schemas[name]["description"]
        assert "4 PM = 16:00" in description
        assert "2 PM = 14:00" in description
    availability = schemas["check_availability"]["parameters"]["properties"]
    booking = schemas["book_appointment"]["parameters"]["properties"]
    assert "4 PM = 16:00" in availability["preferred_time"]["description"]
    assert "4 PM = 16:00" in booking["time_slot"]["description"]


def test_pre_tts_normalizer_keeps_four_pm_exact():
    four = normalize_for_tts("നിങ്ങളുടെ slot 4:00 PM ആണ്.")
    assert "വൈകുന്നേരം 4 മണി" in four
    assert "ഉച്ചയ്ക്ക് 2" not in four
    assert "2 മണി" not in four

    half = normalize_for_tts("നിങ്ങളുടെ slot 4:30 PM ആണ്.")
    assert "വൈകുന്നേരം 4:30" in half
    assert "ഉച്ചയ്ക്ക് 2" not in half
    assert "4:30" in half

    assert "വൈകുന്നേരം 4 മണി" in normalize_for_tts(
        "നിങ്ങളുടെ slot 16:00 ആണ്."
    )
    assert "ഉച്ചയ്ക്ക് 2 മണി" in normalize_for_tts(
        "നിങ്ങളുടെ slot 14:00 ആണ്."
    )


async def test_book_appointment_logs_tool_slot_without_pii(
    cfg, fixed_clock, memory_store, caplog
):
    book_call = LLMToolCall(
        id="call_slot_log",
        name="book_appointment",
        arguments_json=json.dumps(
            {
                "patient_name": "Rahul Menon",
                "phone_number": "9876543210",
                "date": "2026-11-25",
                "time_slot": "4:00 PM",
                "doctor_name": "meera",
                "reason": "Skin Consultation",
            }
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[book_call], [LLMTextDelta("ശരി.")]],
    )
    state = ConversationState(
        session_id="sess_slot_log", caller_phone="9876543210"
    )
    brain.start(state)

    with caplog.at_level(logging.INFO, logger="app.brain.receptionist"):
        await collect(brain, state, "അതെ")

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.brain.receptionist"
        and record.getMessage().startswith("book_appointment_")
    ]
    assert "book_appointment_invoked tool_slot=16:00 tool_date=2026-11-25" in lines
    assert "book_appointment_confirmed tool_slot=16:00 tool_date=2026-11-25" in lines
    assert all(line.isascii() for line in lines)
    assert all(
        "Rahul" not in line and "9876543210" not in line for line in lines
    )


def test_system_prompt_has_ist_calendar_table(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert "DATE REFERENCE TABLE (Asia/Kolkata clinic time)" in prompt
    assert "Day 0: ഇന്ന് (Today) | 2026-11-24 | Tuesday | ചൊവ്വ" in prompt
    assert "Day 1: നാളെ (Tomorrow) | 2026-11-25 | Wednesday | ബുധൻ" in prompt
    assert (
        "Day 2: മറ്റന്നാൾ (Day after tomorrow) | 2026-11-26 | Thursday | വ്യാഴം"
    ) in prompt
    assert "2026-11-29 | Sunday | ഞായർ | CLOSED" in prompt
    assert "OPEN 09:00-19:00, lunch 13:00-14:00" in prompt
    assert "Never guess a weekday name" in prompt
    assert "offer Saturday or Monday slots instead" in prompt


def test_calendar_table_converts_utc_clock_to_ist(cfg):
    utc_now = datetime(2026, 11, 24, 20, 30, tzinfo=timezone.utc)

    prompt = build_system_prompt(cfg, utc_now)

    # 20:30 UTC is 02:00 IST on the next day.
    assert "Day 0: ഇന്ന് (Today) | 2026-11-25 | Wednesday | ബുധൻ" in prompt
    assert "Today is Wednesday, 2026-11-25." in prompt


def test_keyterms_cover_relative_days_and_lock_malayalam_stt(cfg):
    for term in (
        "മറ്റന്നാൾ",
        "നാളെ",
        "ഇന്ന്",
        "ശനിയാഴ്ച",
        "ഞായറാഴ്ച",
        "തിങ്കളാഴ്ച",
    ):
        assert term in cfg.keyterms
    assert cfg.speech.language_code == "ml-IN"


async def test_store_check_availability_includes_weekday():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ok": True,
                "clinic_open": False,
                "slots": [],
                "date": "2026-11-29",
            },
        )

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )

    result = await store.check_availability("2026-11-29")

    assert result["ok"] is True
    assert result["date"] == "2026-11-29"
    assert result["weekday"] == "Sunday"
    assert result["clinic_open"] is False
    await store.aclose()


async def test_text_only_reply(cfg, fixed_clock, memory_store):
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [
            [
                LLMTextDelta("നാളെ രാവിലെ 10:30 ഫ്രീ ആണ്."),
                LLMTextDelta(" ബുക്ക് ചെയ്യാം."),
            ]
        ],
    )
    state = ConversationState(session_id="s1")
    brain.start(state)

    events = await collect(brain, state, "എനിക്ക് നാളെ appointment വേണം")

    deltas = [e for e in events if isinstance(e, BrainTextDelta)]
    completes = [e for e in events if isinstance(e, BrainTurnComplete)]
    assert len(deltas) == 2
    assert len(completes) == 1
    expected = "നാളെ രാവിലെ 10:30 ഫ്രീ ആണ്. ബുക്ക് ചെയ്യാം."
    assert completes[0].spoken_text == expected
    assert any(m["role"] == "user" for m in state.messages)
    assert any(
        m["role"] == "assistant" and m.get("content") == expected
        for m in state.messages
    )


async def test_tool_round_trip(cfg, fixed_clock, memory_store):
    tool_call = LLMToolCall(
        id="call_1",
        name="check_availability",
        arguments_json='{"date":"2026-11-25","doctor_name":null}',
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[tool_call], [LLMTextDelta("നാളെ രാവിലെ 10:30 ഫ്രീ ആണ്.")]],
    )
    state = ConversationState(session_id="s2")
    brain.start(state)

    events = await collect(brain, state, "നാളെ എപ്പോൾ ഫ്രീ?")

    assert [type(e) for e in events] == [
        BrainToolStarted,
        BrainToolFinished,
        BrainTextDelta,
        BrainTurnComplete,
    ]
    roles = [m["role"] for m in state.messages]
    assert roles == ["assistant", "user", "assistant", "tool", "assistant"]
    assert state.messages[2]["tool_calls"][0]["id"] == "call_1"
    assert state.messages[3]["tool_call_id"] == "call_1"
    assert json.loads(state.messages[3]["content"])["ok"] is True


async def test_claim_guard_blocks_early_confirmation(
    cfg, fixed_clock, memory_store
):
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[LLMTextDelta("അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.")]],
    )
    state = ConversationState(session_id="s3")
    brain.start(state)

    events = await collect(brain, state, "ബുക്ക് ചെയ്യൂ")

    assert not any(isinstance(e, BrainTextDelta) for e in events)
    complete = [e for e in events if isinstance(e, BrainTurnComplete)][0]
    assert complete.spoken_text == ""


async def test_claim_guard_allows_after_booking(cfg, fixed_clock, memory_store):
    book_call = LLMToolCall(
        id="call_book",
        name="book_appointment",
        arguments_json=json.dumps(
            {
                "patient_name": "Rahul Menon",
                "phone_number": "9876543210",
                "date": "2026-11-25",
                "time_slot": "10:30",
                "doctor_name": "meera",
                "reason": "fever",
            }
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[book_call], [LLMTextDelta("അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.")]],
    )
    state = ConversationState(session_id="s4")
    brain.start(state)

    events = await collect(brain, state, "അതെ, ബുക്ക് ചെയ്യൂ")

    assert tools.successful_booking_ids
    deltas = [e for e in events if isinstance(e, BrainTextDelta)]
    assert [d.text for d in deltas] == ["അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു."]
    assert state.new_booking_created is True
    assert state.booking_succeeded is True
    assert state.patient_name == "Rahul Menon"


async def test_cancellation_drops_dangling_tool_calls(
    cfg, fixed_clock, memory_store
):
    tool_call = LLMToolCall(
        id="call_x",
        name="check_availability",
        arguments_json='{"date":"2026-11-25"}',
    )
    brain, llm, tools = make_brain(
        cfg, fixed_clock, memory_store, [[tool_call]]
    )
    state = ConversationState(session_id="s5")
    brain.start(state)

    agen = brain.respond(state, "നാളെ ഫ്രീ ഉണ്ടോ?")
    async for event in agen:
        if isinstance(event, BrainToolStarted):
            break
    await agen.aclose()

    assert not any(m.get("tool_calls") for m in state.messages)
    assert not any(m["role"] == "tool" for m in state.messages)
    assert any(m["role"] == "user" for m in state.messages)


async def test_callback_instruction_after_two_failures(
    cfg, fixed_clock, memory_store
):
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[LLMTextDelta("ഒരു നിമിഷം.")]],
    )
    state = ConversationState(session_id="s6")
    brain.start(state)
    brain.note_not_understood(state)
    brain.note_not_understood(state)
    assert state.failed_understandings == 2

    await collect(brain, state, "?")

    sent = llm.calls[0]
    assert any(m.get("content") == CALLBACK_INSTRUCTION for m in sent)


async def test_markdown_stripped(cfg, fixed_clock, memory_store):
    brain, llm, tools = make_brain(
        cfg, fixed_clock, memory_store, [[LLMTextDelta("**10:30**")]]
    )
    state = ConversationState(session_id="s7")
    brain.start(state)

    events = await collect(brain, state, "സമയം പറയൂ")

    deltas = [e.text for e in events if isinstance(e, BrainTextDelta)]
    assert deltas == ["10:30"]


async def test_llm_rate_limited_falls_back(cfg, fixed_clock, memory_store):
    brain, llm, tools = make_brain(
        cfg, fixed_clock, memory_store, [[LLMRateLimited("limited")]]
    )
    state = ConversationState(session_id="s8")
    brain.start(state)

    events = await collect(brain, state, "ഹലോ")

    deltas = [e.text for e in events if isinstance(e, BrainTextDelta)]
    assert deltas == [cfg.filler_text("tech_error")]
    complete = [e for e in events if isinstance(e, BrainTurnComplete)][0]
    assert complete.fallback_used is True


# ---- cancel / reschedule tool flows --------------------------------------


async def test_lookup_then_cancel_flow(cfg, fixed_clock, memory_store):
    booking = await seed_booking(memory_store)
    lookup_call = LLMToolCall(
        id="call_lookup",
        name="lookup_bookings",
        arguments_json='{"phone":"+919876543210"}',
    )
    cancel_call = LLMToolCall(
        id="call_cancel",
        name="cancel_appointment",
        arguments_json=json.dumps(
            {
                "phone": "+919876543210",
                "booking_id": booking.booking_id,
                "reason": "not needed",
            }
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [
            [lookup_call],
            [cancel_call],
            [LLMTextDelta("ശരി, അപ്പോയിന്റ്മെന്റ് cancel ചെയ്തു.")],
        ],
    )
    state = ConversationState(
        session_id="sess_cancel", caller_phone="+919876543210"
    )
    brain.start(state)

    events = await collect(brain, state, "എന്റെ appointment cancel ചെയ്യണം")

    finished = [e for e in events if isinstance(e, BrainToolFinished)]
    assert [e.name for e in finished] == ["lookup_bookings", "cancel_appointment"]
    assert all(e.result.get("ok") for e in finished)
    assert finished[0].result["bookings"][0]["booking_id"] == booking.booking_id
    assert finished[0].result["bookings"][0]["display_time"] == "10:30 AM"

    tool_messages = [m for m in state.messages if m["role"] == "tool"]
    assert len(tool_messages) == 2
    assert booking.booking_id in tool_messages[0]["content"]
    assert booking.booking_id not in tool_messages[1]["content"]

    assert memory_store.booking_records[booking.booking_id]["status"] == "cancelled"
    assert state.new_booking_created is False
    assert state.patient_name == "Rahul Menon"


async def test_lookup_then_reschedule_flow(cfg, fixed_clock, memory_store):
    booking = await seed_booking(memory_store)
    lookup_call = LLMToolCall(
        id="call_lookup",
        name="lookup_bookings",
        arguments_json='{"phone":"9876543210"}',
    )
    reschedule_call = LLMToolCall(
        id="call_move",
        name="reschedule_appointment",
        arguments_json=json.dumps(
            {
                "phone": "9876543210",
                "booking_id": booking.booking_id,
                "new_date": "2026-11-25",
                "new_start_time": "11:00",
            }
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [
            [lookup_call],
            [reschedule_call],
            [LLMTextDelta("ശരി, 11 മണിക്ക് rescheduled and confirmed.")],
        ],
    )
    state = ConversationState(
        session_id="sess_move", caller_phone="+919876543210"
    )
    brain.start(state)

    events = await collect(brain, state, "11 മണിക്ക് മാറ്റാമോ?")

    finished = [e for e in events if isinstance(e, BrainToolFinished)]
    assert [e.name for e in finished] == [
        "lookup_bookings",
        "reschedule_appointment",
    ]
    assert finished[1].result["ok"] is True
    assert finished[1].result["display_time"] == "11:00 AM"

    record = memory_store.booking_records[booking.booking_id]
    assert record["start_time"] == "11:00"
    assert record["display_time"] == "11:00 AM"
    assert state.new_booking_created is False
    # A confirmed reschedule may speak "confirmed" without a booking claim.
    deltas = [e.text for e in events if isinstance(e, BrainTextDelta)]
    assert deltas == ["ശരി, 11 മണിക്ക് rescheduled and confirmed."]


async def test_reschedule_slot_unavailable_returns_suggestions(
    cfg, fixed_clock, memory_store
):
    booking = await seed_booking(memory_store)
    await seed_booking(memory_store, phone="9123456789", start=time(11, 0))
    reschedule_call = LLMToolCall(
        id="call_move",
        name="reschedule_appointment",
        arguments_json=json.dumps(
            {
                "phone": "9876543210",
                "booking_id": booking.booking_id,
                "new_date": "2026-11-25",
                "new_start_time": "11:00",
            }
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [
            [reschedule_call],
            [LLMTextDelta("ആ സമയം ഫ്രീ അല്ല.")],
        ],
    )
    state = ConversationState(
        session_id="sess_move_busy", caller_phone="+919876543210"
    )
    brain.start(state)

    events = await collect(brain, state, "11 മണിക്ക് മാറ്റാമോ?")

    finished = [e for e in events if isinstance(e, BrainToolFinished)]
    assert finished[0].result["ok"] is False
    assert finished[0].result["error"] == "slot_unavailable"
    assert finished[0].result["suggested_slots"]
    assert all(
        "AM" in slot or "PM" in slot
        for slot in finished[0].result["suggested_slots"]
    )
    assert state.new_booking_created is False


async def test_callback_does_not_set_new_booking_created(
    cfg, fixed_clock, memory_store
):
    callback_call = LLMToolCall(
        id="call_cb",
        name="log_callback_request",
        arguments_json=json.dumps(
            {"phone_number": "9876543210", "notes": "wants staff"}
        ),
    )
    brain, llm, tools = make_brain(
        cfg,
        fixed_clock,
        memory_store,
        [[callback_call], [LLMTextDelta("ശരി, staff വിളിക്കും.")]],
    )
    state = ConversationState(
        session_id="sess_cb", caller_phone="+919876543210"
    )
    brain.start(state)

    await collect(brain, state, "staff-നോട് സംസാരിക്കണം")

    assert len(memory_store.callbacks) == 1
    assert state.callback_logged is True
    assert state.new_booking_created is False


# ---- availability cache / speculative date guard -------------------------


def _dec17_clock():
    return FixedClock(
        datetime(2026, 12, 17, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    )


def _availability_store(calls, slot_map):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/internal/availability"):
            requested = request.url.params.get("date", "")
            calls.append(requested)
            slots = slot_map.get(requested, [])
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "clinic_open": True,
                    "date": requested,
                    "slots": [{"time": item} for item in slots],
                },
            )
        return httpx.Response(404, json={"ok": False, "error": "not_found"})

    return ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )


def _brain_with_availability_store(cfg, clock, store, script, session_id):
    llm = ScriptedLLMClient(script)
    tools = ToolExecutor(store, cfg, clock, session_id)
    brain = ReceptionistBrain(llm, tools, cfg, clock, store=store)
    return brain, llm, tools


async def test_check_availability_same_date_service_is_cached(cfg):
    clock = _dec17_clock()
    calls: list[str] = []
    store = _availability_store(
        calls, {"2026-12-18": ["09:00", "10:00"]}
    )
    first = LLMToolCall(
        id="call_c1",
        name="check_availability",
        arguments_json='{"date":"2026-12-18","doctor_name":null}',
    )
    second = LLMToolCall(
        id="call_c2",
        name="check_availability",
        arguments_json='{"date":"2026-12-18","doctor_name":null}',
    )
    brain, _llm, _tools = _brain_with_availability_store(
        cfg,
        clock,
        store,
        [
            [first],
            [LLMTextDelta("ശരി.")],
            [second],
            [LLMTextDelta("ശരി.")],
        ],
        "sess_cache",
    )
    state = ConversationState(session_id="sess_cache")
    brain.start(state)

    first_events = await collect(brain, state, "നാളെ ഫ്രീ ഉണ്ടോ?")
    first_finished = [
        event
        for event in first_events
        if isinstance(event, BrainToolFinished)
    ][0]
    assert first_finished.result["ok"] is True
    assert "already_checked" not in first_finished.result

    second_events = await collect(brain, state, "ശരി")
    second_finished = [
        event
        for event in second_events
        if isinstance(event, BrainToolFinished)
    ][0]
    assert second_finished.result["ok"] is True
    assert second_finished.result["already_checked"] is True
    assert second_finished.result["date"] == "2026-12-18"
    assert calls == ["2026-12-18"]
    assert state.offered_dates == ["2026-12-18"]
    assert state.active_date == "2026-12-18"
    await store.aclose()


@pytest.mark.parametrize("transcript", ["നാളെ 9 മണി മതി", "ശരി"])
async def test_unprompted_other_date_check_is_blocked(
    cfg, caplog, transcript
):
    clock = _dec17_clock()
    calls: list[str] = []
    store = _availability_store(
        calls,
        {
            "2026-12-18": ["09:00", "10:00"],
            "2026-12-19": ["09:00", "10:00"],
        },
    )
    first = LLMToolCall(
        id="call_g1",
        name="check_availability",
        arguments_json='{"date":"2026-12-18","doctor_name":null}',
    )
    second = LLMToolCall(
        id="call_g2",
        name="check_availability",
        arguments_json='{"date":"2026-12-19","doctor_name":null}',
    )
    brain, _llm, _tools = _brain_with_availability_store(
        cfg,
        clock,
        store,
        [
            [first],
            [LLMTextDelta("ശരി.")],
            [second],
            [LLMTextDelta("ശരി.")],
        ],
        "sess_guard",
    )
    state = ConversationState(session_id="sess_guard")
    brain.start(state)

    await collect(brain, state, "നാളെ ഫ്രീ ഉണ്ടോ?")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.brain.receptionist"):
        events = await collect(brain, state, transcript)

    finished = [
        event for event in events if isinstance(event, BrainToolFinished)
    ]
    assert finished[0].result == {
        "ok": True,
        "blocked_reason": "caller_did_not_request_new_date",
        "active_date": "2026-12-18",
        "instruction": (
            "Continue booking on active_date without mentioning other dates."
        ),
    }
    assert calls == ["2026-12-18"]
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.brain.receptionist"
    ]
    assert (
        "availability_blocked requested_date=2026-12-19 "
        "active_date=2026-12-18"
    ) in lines
    assert all(line.isascii() for line in lines)
    tool_messages = [m for m in state.messages if m["role"] == "tool"]
    assert (
        json.loads(tool_messages[-1]["content"])["blocked_reason"]
        == "caller_did_not_request_new_date"
    )
    await store.aclose()


@pytest.mark.parametrize(
    "transcript",
    [
        "മറ്റന്നാൾ 9 മണി മതി",
        "2026-12-19 9 മണി മതി",
        "next day 9 മണി മതി",
    ],
)
async def test_caller_requested_other_date_check_is_allowed(
    cfg, transcript
):
    clock = _dec17_clock()
    calls: list[str] = []
    store = _availability_store(
        calls,
        {
            "2026-12-18": ["09:00", "10:00"],
            "2026-12-19": ["09:00", "10:00"],
        },
    )
    first = LLMToolCall(
        id="call_a1",
        name="check_availability",
        arguments_json='{"date":"2026-12-18","doctor_name":null}',
    )
    second = LLMToolCall(
        id="call_a2",
        name="check_availability",
        arguments_json='{"date":"2026-12-19","doctor_name":null}',
    )
    brain, _llm, _tools = _brain_with_availability_store(
        cfg,
        clock,
        store,
        [
            [first],
            [LLMTextDelta("ശരി.")],
            [second],
            [LLMTextDelta("ശരി.")],
        ],
        "sess_allowed",
    )
    state = ConversationState(session_id="sess_allowed")
    brain.start(state)

    await collect(brain, state, "നാളെ ഫ്രീ ഉണ്ടോ?")
    events = await collect(brain, state, transcript)

    finished = [
        event for event in events if isinstance(event, BrainToolFinished)
    ]
    assert finished[0].result["ok"] is True
    assert finished[0].result["date"] == "2026-12-19"
    assert "blocked_reason" not in finished[0].result
    assert calls == ["2026-12-18", "2026-12-19"]
    await store.aclose()


async def test_other_date_allowed_after_latest_checked_date_has_no_slots(
    cfg,
):
    clock = _dec17_clock()
    calls: list[str] = []
    store = _availability_store(calls, {"2026-12-19": ["09:00", "10:00"]})
    closed = LLMToolCall(
        id="call_z1",
        name="check_availability",
        arguments_json='{"date":"2026-12-20","doctor_name":null}',
    )
    next_day = LLMToolCall(
        id="call_z2",
        name="check_availability",
        arguments_json='{"date":"2026-12-19","doctor_name":null}',
    )
    brain, _llm, _tools = _brain_with_availability_store(
        cfg,
        clock,
        store,
        [
            [closed],
            [LLMTextDelta("ശരി.")],
            [next_day],
            [LLMTextDelta("ശരി.")],
        ],
        "sess_no_slots",
    )
    state = ConversationState(session_id="sess_no_slots")
    brain.start(state)

    first_events = await collect(brain, state, "ഞായറാഴ്ച ഫ്രീ ഉണ്ടോ?")
    first_finished = [
        event
        for event in first_events
        if isinstance(event, BrainToolFinished)
    ][0]
    assert first_finished.result["total_free"] == 0
    assert state.offered_dates == []

    second_events = await collect(brain, state, "ശരി")
    second_finished = [
        event
        for event in second_events
        if isinstance(event, BrainToolFinished)
    ][0]
    assert second_finished.result["ok"] is True
    assert second_finished.result["date"] == "2026-12-19"
    assert calls == ["2026-12-20", "2026-12-19"]
    assert state.offered_dates == ["2026-12-19"]
    await store.aclose()


def test_sarvam_payload_uses_low_temperature_and_no_parallel_tool_calls(
    settings_memory,
):
    client = GroqLLMClient(settings_memory)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "check_availability",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    kwargs = client._build_kwargs(
        client._primary,
        [{"role": "user", "content": "ഹലോ"}],
        tools,
    )

    assert kwargs["temperature"] == 0.1
    assert "top_p" not in kwargs
    assert kwargs["parallel_tool_calls"] is False


def test_prompt_forbids_proactive_future_date_checks(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert (
        "Never check future dates proactively while the requested date has "
        "open slots."
    ) in prompt
    assert "Only check another day if the current day is full or closed" in prompt
    assert "use the next open day" not in prompt


# ---- clinic-bot audit fixes: full-day slots, race, cancel, guardrails -----


def test_system_prompt_full_day_slot_and_race_rules(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    # Full-day availability: full returned list checked, never read aloud.
    assert "up to 18 thirty-minute slots" in prompt
    assert "NEVER read all 18 slots aloud" in prompt
    assert "1 morning, 1 afternoon/evening" in prompt
    assert "2 spread-out open options" in prompt
    assert (
        "Check that exact time directly against the full returned list"
        in prompt
    )
    # Double-booking race: ok must be true even on HTTP 200.
    assert 'HTTP 200 with "ok": false is a failure' in prompt
    assert (
        "ആ സമയം ഇപ്പോൾ ബുക്ക് ആയിപ്പോയി. പകരം <SUGGESTED_1> അല്ലെങ്കിൽ "
        "<SUGGESTED_2> ഒഴിവുണ്ട്, ഏതാണ് സൗകര്യം?"
    ) in prompt
    assert "display_time" in prompt


def test_system_prompt_cancel_readback_and_no_waitlist_claim(cfg, fixed_clock):
    prompt = build_system_prompt(cfg, fixed_clock.now())

    assert (
        "<DAY_LABEL> <PERIOD_AND_12H_TIME> <DOCTOR_NAME>-ന്റെ <SERVICE> "
        "അപ്പോയിന്റ്മെന്റ് ആണോ ക്യാൻസൽ ചെയ്യേണ്ടത്?"
    ) in prompt
    assert "omit the <DOCTOR_NAME>-ന്റെ phrase cleanly" in prompt
    assert (
        "ശരി, <DAY_LABEL> <PERIOD_AND_12H_TIME> അപ്പോയിന്റ്മെന്റ് "
        "ക്യാൻസൽ ചെയ്തിട്ടുണ്ട്."
    ) in prompt
    assert (
        "NEVER claim that a cancelled slot is automatically sent, offered, "
        "or released to waitlisted patients"
    ) in prompt
    # WhatsApp wording stays conditional; no placeholder numbers or buttons.
    assert "ഈ നമ്പറിൽ വാട്സ്ആപ്പുണ്ടെങ്കിൽ വിവരങ്ങൾ എത്തും." in prompt
    assert "വാട്സ്ആപ്പിൽ അയച്ചിട്ടുണ്ട്" not in prompt
    assert "+91-98470-00000" not in prompt
    assert "98470" not in prompt
    assert "quick buttons" not in prompt
    assert "2 മണിക്ക്" not in prompt
    # Urgent concerns route to the clinic or a callback, never a fake number.
    assert "contact the clinic directly" in prompt
    assert "request_callback" in prompt


def test_config_has_no_placeholder_contact_details():
    from pathlib import Path

    raw = Path("clinic_config.json").read_text(encoding="utf-8")

    assert "98470" not in raw
    assert "00000" not in raw
    assert "example.com" not in raw
    assert "placeholder" not in raw.casefold()


@pytest.mark.parametrize(
    ("english", "malayalam"),
    [
        ("Dr. Meera Nair", "ഡോക്ടർ മീര നായർ"),
        ("Dr. Arjun Menon", "ഡോക്ടർ അർജുൻ മേനോൻ"),
        ("Dr. Priya Varma", "ഡോക്ടർ പ്രിയ വർമ്മ"),
    ],
)
def test_pre_tts_normalizer_roster_doctor_names(english, malayalam):
    normalized = normalize_for_tts(f"ശരി, {english}-ന്റെ അപ്പോയിന്റ്മെന്റ് ആണ്.")

    assert malayalam in normalized
    assert english not in normalized
    assert "Nair" not in normalized
    assert "Menon" not in normalized
    assert "Varma" not in normalized


def test_pre_tts_normalizer_leaves_tool_arguments_untouched():
    arguments = '{"doctor_name": "Dr. Meera Nair", "patient_name": "Rahul"}'

    assert normalize_for_tts(arguments) == arguments


_TWENTY_FOUR_HOUR_SLOTS = [
    "09:00",
    "09:30",
    "10:00",
    "10:30",
    "11:00",
    "11:30",
    "12:00",
    "12:30",
    "14:00",
    "14:30",
    "15:00",
    "15:30",
    "16:00",
    "16:30",
    "17:00",
    "17:30",
    "18:00",
    "18:30",
]


async def test_store_check_availability_keeps_all_eighteen_slots():
    assert len(_TWENTY_FOUR_HOUR_SLOTS) == 18

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/internal/availability"
        return httpx.Response(
            200,
            json={
                "ok": True,
                "clinic_open": True,
                "date": "2026-11-25",
                "slots": [{"time": item} for item in _TWENTY_FOUR_HOUR_SLOTS],
            },
        )

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )

    result = await store.check_availability("2026-11-25")

    assert result["ok"] is True
    assert [slot["time"] for slot in result["slots"]] == _TWENTY_FOUR_HOUR_SLOTS
    assert len(result["suggested_slots"]) == 18
    assert result["suggested_slots"][0] == "9:00 AM"
    assert result["suggested_slots"][-1] == "6:30 PM"
    await store.aclose()


async def test_book_appointment_slot_unavailable_surfaces_display_time(
    cfg, fixed_clock
):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/internal/voice-booking"
        return httpx.Response(
            200,
            json={
                "ok": False,
                "error": "slot_unavailable",
                "suggested_slots": [
                    {"display_time": "11:30 AM", "time": "11:30"},
                    {"display_time": "4:00 PM", "time": "16:00"},
                ],
            },
        )

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    tools = ToolExecutor(store, cfg, fixed_clock, "sess_slot_race")

    result = await tools.execute(
        "book_appointment",
        json.dumps(
            {
                "patient_name": "Rahul Menon",
                "phone_number": "9876543210",
                "date": "2026-11-25",
                "time_slot": "10:30",
                "doctor_name": "meera",
                "reason": "Skin Consultation",
            }
        ),
    )

    assert result["ok"] is False
    assert result["error"] == "slot_taken"
    assert [alt["time"] for alt in result["alternatives"]] == [
        "11:30 AM",
        "4:00 PM",
    ]
    await store.aclose()


async def test_lookup_bookings_exposes_doctor_name_for_readback():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/internal/bookings"
        return httpx.Response(
            200,
            json={
                "ok": True,
                "bookings": [
                    {
                        "booking_id": "DERO-1001",
                        "patient_name": "Rahul Menon",
                        "service": "Skin Consultation",
                        "appointment_date": "2026-11-25",
                        "start_time": "16:00",
                        "status": "confirmed",
                        "doctor_name": "Dr. Meera Nair",
                    },
                    {
                        "booking_id": "DERO-1002",
                        "service": "Laser Treatment",
                        "appointment_date": "2026-11-26",
                        "start_time": "10:00",
                        "status": "confirmed",
                    },
                ],
            },
        )

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )

    result = await store.lookup_bookings("9876543210")

    assert result["ok"] is True
    assert result["bookings"][0]["doctor_name"] == "Dr. Meera Nair"
    assert result["bookings"][1]["doctor_name"] == ""
    await store.aclose()


async def test_request_callback_always_sends_all_four_fields():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "callback_id": "CB-77"})

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )

    minimal = await store.request_callback(phone="9876543210")

    assert minimal["ok"] is True
    assert captured["path"] == "/internal/voice-callback"
    assert set(captured["payload"]) == {
        "phone",
        "patient_name",
        "reason",
        "preferred_time",
    }
    assert captured["payload"]["phone"] == "919876543210"

    full = await store.request_callback(
        phone="9876543210",
        patient_name="Rahul",
        reason="wants staff",
        preferred_time="evening",
    )

    assert full["ok"] is True
    assert captured["payload"] == {
        "phone": "919876543210",
        "patient_name": "Rahul",
        "reason": "wants staff",
        "preferred_time": "evening",
    }
    await store.aclose()


async def test_callback_tool_payload_keeps_all_four_fields(cfg, fixed_clock):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "callback_id": "CB-88"})

    store = ClinicBotStore(
        base_url="https://clinic-bot.test",
        internal_api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    tools = ToolExecutor(store, cfg, fixed_clock, "sess_cb")

    result = await tools.execute(
        "log_callback_request",
        json.dumps(
            {"phone_number": "9876543210", "notes": "caller wants staff"}
        ),
    )

    assert result["ok"] is True
    assert captured["payload"] == {
        "phone": "919876543210",
        "patient_name": "",
        "reason": "caller wants staff",
        "preferred_time": "",
    }

    full = await tools.execute(
        "log_callback_request",
        json.dumps(
            {
                "phone_number": "9876543210",
                "notes": "caller wants staff",
                "patient_name": "Rahul",
                "preferred_time": "evening",
            }
        ),
    )

    assert full["ok"] is True
    assert captured["payload"] == {
        "phone": "919876543210",
        "patient_name": "Rahul",
        "reason": "caller wants staff",
        "preferred_time": "evening",
    }
    await store.aclose()
