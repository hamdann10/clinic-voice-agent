import json

from app.brain.llm import (
    LLMRateLimited,
    LLMTextDelta,
    LLMToolCall,
    ScriptedLLMClient,
)
from app.brain.receptionist import (
    BrainTextDelta,
    BrainToolFinished,
    BrainToolStarted,
    BrainTurnComplete,
    CALLBACK_INSTRUCTION,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.tools import ToolExecutor


def make_brain(cfg, fixed_clock, memory_store, script, session_id="sess_brain"):
    llm = ScriptedLLMClient(script)
    tools = ToolExecutor(memory_store, cfg, fixed_clock, session_id)
    brain = ReceptionistBrain(llm, tools, cfg, fixed_clock)
    return brain, llm, tools


async def collect(brain, state, user_text):
    return [event async for event in brain.respond(state, user_text)]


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
                "doctor_name": "anil",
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
