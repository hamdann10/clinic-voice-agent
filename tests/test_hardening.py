"""Milestone 5 hardening tests: Groq fallback policy and brain fallbacks."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from groq import APITimeoutError, RateLimitError
from groq.resources.chat.completions import AsyncCompletions

from app.brain.llm import (
    GroqLLMClient,
    LLMError,
    LLMRateLimited,
    LLMTextDelta,
    LLMToolCall,
    ScriptedLLMClient,
)
from app.brain.receptionist import (
    BrainTextDelta,
    BrainToolFinished,
    CALLBACK_INSTRUCTION,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.tools import ToolExecutor
from app.booking.models import StoreUnavailableError
from app.pipeline.metrics import TurnMetrics

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def _text_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text, tool_calls=None)
            )
        ]
    )


class _Stream:
    """Async-iterable double: raises any ``BaseException`` item in the script."""

    def __init__(self, items: list) -> None:
        self._items = list(items)

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for item in self._items:
            if isinstance(item, BaseException):
                raise item
            yield item


def _rate_limit() -> RateLimitError:
    request = httpx.Request("POST", _GROQ_URL)
    response = httpx.Response(
        429, headers={"retry-after": "0"}, request=request
    )
    return RateLimitError("rate limited", response=response, body=None)


def _timeout() -> APITimeoutError:
    return APITimeoutError(request=httpx.Request("POST", _GROQ_URL))


async def _collect(client: GroqLLMClient) -> list:
    return [chunk async for chunk in client.stream_chat([], [])]


async def test_primary_429_twice_then_fallback_model(settings_memory):
    client = GroqLLMClient(settings_memory)
    create = AsyncMock(
        side_effect=[
            _rate_limit(),
            _rate_limit(),
            _Stream([_text_chunk("ശരി")]),
        ]
    )

    with patch.object(AsyncCompletions, "create", new=create):
        chunks = await _collect(client)

    models = [call.kwargs["model"] for call in create.call_args_list]
    assert models == [
        settings_memory.groq_model,
        settings_memory.groq_model,
        settings_memory.groq_fallback_model,
    ]
    assert [chunk.text for chunk in chunks] == ["ശരി"]


async def test_rate_limited_everywhere_raises(settings_memory):
    client = GroqLLMClient(settings_memory)
    create = AsyncMock(
        side_effect=[_rate_limit(), _rate_limit(), _rate_limit()]
    )

    with patch.object(AsyncCompletions, "create", new=create):
        with pytest.raises(LLMRateLimited):
            await _collect(client)

    assert create.call_count == 3
    models = [call.kwargs["model"] for call in create.call_args_list]
    assert models[-1] == settings_memory.groq_fallback_model


async def test_timeout_falls_back_to_fallback_model(settings_memory):
    client = GroqLLMClient(settings_memory)
    create = AsyncMock(
        side_effect=[_timeout(), _Stream([_text_chunk("ഹലോ")])]
    )

    with patch.object(AsyncCompletions, "create", new=create):
        chunks = await _collect(client)

    assert create.call_count == 2
    assert (
        create.call_args_list[1].kwargs["model"]
        == settings_memory.groq_fallback_model
    )
    assert [chunk.text for chunk in chunks] == ["ഹലോ"]


async def test_no_retry_after_a_chunk_was_yielded(settings_memory):
    client = GroqLLMClient(settings_memory)
    create = AsyncMock(
        side_effect=[_Stream([_text_chunk("ശരി"), _rate_limit()])]
    )

    with patch.object(AsyncCompletions, "create", new=create):
        with pytest.raises(LLMError) as excinfo:
            await _collect(client)

    assert not isinstance(excinfo.value, LLMRateLimited)
    assert create.call_count == 1


class _UnavailableStore:
    async def get_availability(self, query):
        raise StoreUnavailableError("calendar down")

    async def book(self, request):
        raise StoreUnavailableError("calendar down")

    async def log_callback(self, request):
        raise StoreUnavailableError("sheets down")


def _brain(cfg, fixed_clock, store, script, session_id="sess_hardening"):
    llm = ScriptedLLMClient(script)
    tools = ToolExecutor(store, cfg, fixed_clock, session_id)
    return ReceptionistBrain(llm, tools, cfg, fixed_clock), llm


async def _respond(brain, state, user_text):
    return [event async for event in brain.respond(state, user_text)]


async def test_store_unavailable_reaches_llm_tool_messages(
    cfg, fixed_clock
):
    tool_call = LLMToolCall(
        id="call_unavailable",
        name="check_availability",
        arguments_json='{"date":"2026-11-25","doctor_name":null}',
    )
    brain, llm = _brain(
        cfg,
        fixed_clock,
        _UnavailableStore(),
        [[tool_call], [LLMTextDelta("സിസ്റ്റം ഇപ്പോൾ ലഭ്യമല്ല.")]],
    )
    state = ConversationState(session_id="s_hard_1")
    brain.start(state)

    events = await _respond(brain, state, "നാളെ ഫ്രീ ഉണ്ടോ?")

    finished = [
        event for event in events if isinstance(event, BrainToolFinished)
    ]
    assert finished[-1].result["error"] == "store_unavailable"

    tool_messages = [
        message for message in llm.calls[-1] if message["role"] == "tool"
    ]
    assert tool_messages
    assert (
        json.loads(tool_messages[-1]["content"])["error"]
        == "store_unavailable"
    )


async def test_callback_logged_stops_callback_instruction(
    cfg, fixed_clock, memory_store
):
    callback_call = LLMToolCall(
        id="call_callback",
        name="log_callback_request",
        arguments_json=json.dumps(
            {
                "phone_number": "9876543210",
                "notes": "caller wants staff",
            }
        ),
    )
    brain, llm = _brain(
        cfg,
        fixed_clock,
        memory_store,
        [
            [callback_call, LLMTextDelta("സ്റ്റാഫ് വിളിക്കും.")],
            [LLMTextDelta("ശരി.")],
        ],
    )
    state = ConversationState(session_id="s_hard_2", failed_understandings=2)
    brain.start(state)

    first_events = await _respond(brain, state, "?")
    assert any(
        isinstance(event, BrainTextDelta) for event in first_events
    )
    assert any(
        message.get("content") == CALLBACK_INSTRUCTION
        for message in llm.calls[0]
    )
    assert state.callback_logged is True

    await _respond(brain, state, "?")
    assert not any(
        message.get("content") == CALLBACK_INSTRUCTION
        for message in llm.calls[-1]
    )


def test_turn_metrics_are_published_in_milliseconds():
    metrics = TurnMetrics(
        session_id="sess_units",
        turn_id=1,
        t_speech_end=10.0,
        t_stt_final=10.25,
        t_llm_first_token=11.0,
        t_first_text_queued=11.5,
        t_tts_first_audio=11.75,
        tool_ms_total=120.0,
    )

    event = metrics.to_event()

    assert event.stt_ms == pytest.approx(250.0)
    assert event.llm_first_token_ms == pytest.approx(750.0)
    assert event.tool_ms == pytest.approx(120.0)
    assert event.tts_first_audio_ms == pytest.approx(250.0)
    assert event.e2e_ms == pytest.approx(1750.0)
