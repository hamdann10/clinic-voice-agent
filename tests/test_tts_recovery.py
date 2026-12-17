"""Recovery and telemetry regression tests for the voice pipeline."""

import asyncio
import base64
import json
import logging
import re

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from app.brain.receptionist import BrainTextDelta, BrainTurnComplete
from app.pipeline.metrics import MetricsSink
from app.speech import tts_elevenlabs
from app.speech.audio_format import BROWSER_OUTPUT
from app.speech.stt_sarvam import STTFinal, STTSpeechStarted
from app.speech.tts_elevenlabs import ElevenLabsTTSClient
from app.speech.tts_sarvam import TTSError
from app.transport.protocol import ClientStop, ServerTranscript
from tests.test_orchestrator import (
    FakeSTT,
    FakeTTS,
    FakeTransport,
    ScriptedBrain,
    SlowToolBrain,
    build_session,
    wait_until,
)


class FakeSocket:
    """Minimal stand-in for a websockets ClientConnection."""

    def __init__(self, frames: list | None = None) -> None:
        self.frames = list(frames or [])
        self.sent: list[dict] = []
        self.closed = False
        self.state = State.OPEN

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        while not self.frames:
            await asyncio.sleep(3600)
        item = self.frames.pop(0)
        if isinstance(item, BaseException):
            for _ in range(5):
                await asyncio.sleep(0)
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED


class TextGatedSocket(FakeSocket):
    """Hold server frames until the client has sent its first text chunk."""

    async def recv(self) -> str:
        while not any("inputs" in frame for frame in self.sent):
            await asyncio.sleep(0)
        return await super().recv()


def _audio_frame(pcm: bytes) -> str:
    return json.dumps({"audio": base64.b64encode(pcm).decode()})


def _final_frame() -> str:
    return json.dumps({"is_final_audio_for_turn": True})


def _client(cfg) -> ElevenLabsTTSClient:
    return ElevenLabsTTSClient(
        "test-key",
        cfg,
        BROWSER_OUTPUT,
        voice_id="voice_123",
        model_id="eleven_v4_turbo",
    )


@pytest.fixture
def no_warm(monkeypatch):
    monkeypatch.setattr(
        ElevenLabsTTSClient, "_schedule_warm", lambda self: None
    )


def _patch_sockets(monkeypatch, sockets: list[FakeSocket]) -> list[str]:
    calls: list[str] = []

    async def fake_connect(url: str, **kwargs):
        calls.append(url)
        return sockets[len(calls) - 1]

    monkeypatch.setattr(tts_elevenlabs, "connect", fake_connect)
    return calls


async def test_input_timeout_reconnects_and_replays_text_before_audio(
    cfg, monkeypatch, no_warm
):
    first = TextGatedSocket(
        [json.dumps({"error": "input_timeout_exceeded"})]
    )
    second = TextGatedSocket([_audio_frame(b"\x01\x02"), _final_frame()])
    calls = _patch_sockets(monkeypatch, [first, second])
    client = _client(cfg)

    async def texts():
        yield "ശരി, ഒന്ന് നോക്കട്ടെ"

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    assert chunks == [b"\x01\x02"]
    assert len(calls) == 2
    assert first.closed
    assert second.closed
    first_inputs = [frame for frame in first.sent if "inputs" in frame]
    second_inputs = [frame for frame in second.sent if "inputs" in frame]
    assert len(first_inputs) == 1
    assert second_inputs == first_inputs
    await client.aclose()


async def test_closed_socket_before_first_audio_reconnects_once(
    cfg, monkeypatch, no_warm
):
    first = TextGatedSocket([ConnectionClosedError(None, None)])
    second = TextGatedSocket([_audio_frame(b"\x03"), _final_frame()])
    calls = _patch_sockets(monkeypatch, [first, second])
    client = _client(cfg)

    async def texts():
        yield "ശരി"

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    assert chunks == [b"\x03"]
    assert len(calls) == 2
    assert first.closed
    await client.aclose()


async def test_error_after_audio_is_not_retried(cfg, monkeypatch, no_warm):
    first = TextGatedSocket(
        [
            _audio_frame(b"\x07"),
            json.dumps({"error": "input_timeout_exceeded"}),
        ]
    )
    calls = _patch_sockets(monkeypatch, [first])
    client = _client(cfg)

    async def texts():
        yield "ശരി"

    stream = client.synthesize_stream(texts())
    assert await anext(stream) == b"\x07"
    with pytest.raises(TTSError):
        await anext(stream)
    assert len(calls) == 1
    assert first.closed
    await client.aclose()


async def test_stale_warm_spare_is_replaced_before_sending_text(
    cfg, monkeypatch, no_warm
):
    monkeypatch.setattr(tts_elevenlabs, "IDLE_RECONNECT_S", 0.01)
    spare = TextGatedSocket()
    fresh = TextGatedSocket([_audio_frame(b"\x09"), _final_frame()])
    calls = _patch_sockets(monkeypatch, [spare, fresh])
    client = _client(cfg)

    await client.warm()
    assert client._spare is spare
    await asyncio.sleep(0.03)

    async def texts():
        yield "ശരി"

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    assert chunks == [b"\x09"]
    assert len(calls) == 2
    assert spare.closed
    assert any("inputs" in frame for frame in fresh.sent)
    await client.aclose()


async def test_turn_metrics_tool_ms_is_milliseconds(tmp_path, cfg, caplog):
    transport = FakeTransport()
    stt = FakeSTT(
        [STTFinal(utterance_idx=0, text="എനിക്ക് appointment വേണം")]
    )
    tts = FakeTTS(["ശരി"])
    brain = SlowToolBrain(
        tool_name="check_availability", delay_s=0.08, text="ശരി"
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    with caplog.at_level(logging.INFO, logger="app.pipeline.orchestrator"):
        run_task = asyncio.create_task(session.run())
        ok = await wait_until(
            lambda: any(
                isinstance(e, ServerTranscript)
                and e.final
                and e.role == "assistant"
                and e.turn_id == 1
                for e in transport.sent_events
            )
        )
        assert ok
        ok = await wait_until(
            lambda: session._turn_task is not None
            and session._turn_task.done()
        )
        assert ok
        transport.incoming_queue.put_nowait(ClientStop(type="stop"))
        await asyncio.wait_for(run_task, timeout=1.0)

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.pipeline.orchestrator"
        and record.getMessage().startswith("turn_metrics turn=1 ")
    ]
    assert len(lines) == 1
    match = re.search(
        r"tool=check_availability tool_ms=(\d+)", lines[0]
    )
    assert match is not None
    tool_ms = int(match.group(1))
    assert 40 <= tool_ms <= 2000


async def test_ghost_turn_skips_metrics_log_and_caller_turn_count(
    tmp_path, cfg, caplog
):
    transport = FakeTransport()
    stt = FakeSTT(
        [
            STTFinal(utterance_idx=0, text="നമസ്കാരം ഒന്ന്"),
            STTSpeechStarted(utterance_idx=1),
            STTFinal(utterance_idx=2, text="എനിക്ക് appointment വേണം"),
        ]
    )
    tts = FakeTTS(["ശരി"])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="ശരി"),
                BrainTurnComplete(
                    spoken_text="ശരി",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    with caplog.at_level(logging.INFO, logger="app.pipeline.orchestrator"):
        run_task = asyncio.create_task(session.run())
        ok = await wait_until(
            lambda: any(
                isinstance(e, ServerTranscript)
                and e.final
                and e.role == "assistant"
                and e.turn_id == 2
                for e in transport.sent_events
            )
        )
        assert ok
        ok = await wait_until(
            lambda: session._turn_task is not None
            and session._turn_task.done()
        )
        assert ok
        transport.incoming_queue.put_nowait(ClientStop(type="stop"))
        await asyncio.wait_for(run_task, timeout=1.0)

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.pipeline.orchestrator"
        and record.getMessage().startswith("turn_metrics ")
    ]
    assert all("turn=1 " not in line for line in lines)
    assert len([line for line in lines if "turn=2 " in line]) == 1
    assert session._user_turns == 1
