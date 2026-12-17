import asyncio
import json
import logging
import re
import time
from typing import AsyncIterator

import pytest

from app.brain.receptionist import (
    BrainHangupRequested,
    BrainTextDelta,
    BrainToolFinished,
    BrainToolStarted,
    BrainTurnComplete,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.tools import ToolExecutor
from app.brain.llm import LLMTextDelta, LLMToolCall, ScriptedLLMClient
from app.config import ClinicConfig
from app.pipeline.metrics import MetricsSink
from app.pipeline.orchestrator import VoiceSession, _drain_sentences
from app.speech.audio_format import BROWSER_INPUT, BROWSER_OUTPUT
from app.speech.stt_sarvam import STTFailure, STTSpeechStarted, STTFinal
from app.speech.tts_sarvam import TTSError
from app.transport.base import AudioTransport
from app.transport.protocol import (
    ClientPlaybackDone,
    ClientStop,
    ServerAudioEnd,
    ServerAudioStart,
    ServerClear,
    ServerError,
    ServerHangup,
    ServerState,
    ServerTranscript,
)


FILLER_CHECKING_PCM = bytes([0x02]) * 4800


class FakeTransport(AudioTransport):
    input_format = BROWSER_INPUT
    output_format = BROWSER_OUTPUT
    MAX_FRAME_BYTES = 6400

    def __init__(self) -> None:
        self.incoming_queue: asyncio.Queue = asyncio.Queue()
        self.sent_events: list = []
        self.sent_frames: list[tuple[int, bytes]] = []
        self.accepted = False
        self.closed = False
        self.close_code: int | None = None
        self.close_reason = ""
        self.caller_phone: str | None = "+919876543210"

    async def accept(self) -> None:
        self.accepted = True

    async def incoming(self) -> AsyncIterator[object]:
        while True:
            item = await self.incoming_queue.get()
            if item is None:
                return
            yield item

    async def send_audio(self, pcm: bytes, turn_id: int) -> None:
        if self.closed:
            return
        self.sent_frames.append((turn_id, pcm))

    async def send_event(self, event) -> None:
        if self.closed:
            return
        self.sent_events.append(event)

    async def clear_playback(self, turn_id: int) -> None:
        if self.closed:
            return
        await self.send_event(ServerClear(turn_id=turn_id))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_code = code
        self.close_reason = reason


class FakeSTT:
    def __init__(self, script: list | None = None) -> None:
        self._script = list(script or [])
        self._idx = 0
        self._end = asyncio.Event()
        self.send_audio_calls: list[bytes] = []
        self.close_called = False
        self.connect_called = False

    async def connect(self) -> None:
        self.connect_called = True

    async def send_audio(self, chunk: bytes) -> None:
        self.send_audio_calls.append(chunk)

    async def events(self) -> AsyncIterator[object]:
        while True:
            if self._idx < len(self._script):
                yield self._script[self._idx]
                self._idx += 1
                continue
            try:
                await asyncio.wait_for(self._end.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            return

    async def close(self) -> None:
        self.close_called = True
        self._end.set()


class FakeTTS:
    CHUNK_BYTES = 4800

    def __init__(self, texts: list[str] | None = None) -> None:
        self._texts = list(texts or [])
        self._idx = 0
        self.warm_called = False
        self.aclose_called = False
        self.sent_audio: list[bytes] = []

    async def warm(self) -> None:
        self.warm_called = True

    def synthesize_stream(self, text_chunks):
        async def agen():
            while True:
                if self._idx < len(self._texts):
                    self._idx += 1
                    for i in range(2):
                        pcm = bytes([0x40 + i]) * self.CHUNK_BYTES
                        self.sent_audio.append(pcm)
                        yield pcm
                        await asyncio.sleep(0.05)
                else:
                    return

        return agen()

    async def aclose(self) -> None:
        self.aclose_called = True


class FailingTTS(FakeTTS):
    """Yields one chunk, then fails like a real mid-stream Sarvam error."""

    def synthesize_stream(self, text_chunks):
        async def agen():
            yield bytes([0x41]) * self.CHUNK_BYTES
            raise TTSError("first_audio_timeout")

        return agen()


class FirstAudioDeadlineTTS(FakeTTS):
    """ElevenLabs-style client: the first-audio countdown starts at stream start.

    A 7 s tool call therefore used to consume the whole budget before any text
    existed. The orchestrator must not open this stream until text is ready.
    """

    FIRST_AUDIO_S = 0.4

    def __init__(self, texts: list[str] | None = None) -> None:
        super().__init__(texts)
        self.stream_started_at: float | None = None

    def synthesize_stream(self, text_chunks):
        async def agen():
            self.stream_started_at = time.monotonic()
            deadline = self.stream_started_at + self.FIRST_AUDIO_S
            async for _text in text_chunks:
                pass
            if time.monotonic() > deadline:
                raise TTSError("first_audio_timeout")
            pcm = bytes([0x40]) * self.CHUNK_BYTES
            self.sent_audio.append(pcm)
            yield pcm

        return agen()


class SlowToolBrain:
    """One turn that stalls inside a booking write, then speaks."""

    def __init__(self, tool_name: str, delay_s: float, text: str) -> None:
        self._tool_name = tool_name
        self._delay_s = delay_s
        self._text = text
        self.tool_started_at: float | None = None

    def start(self, state: ConversationState) -> None:
        state.messages.append({"role": "assistant", "content": "നമസ്കാരം"})

    def note_not_understood(self, state: ConversationState) -> None:
        state.failed_understandings += 1

    async def respond(self, state: ConversationState, user_text: str):
        self.tool_started_at = time.monotonic()
        yield BrainToolStarted(name=self._tool_name, arguments={})
        await asyncio.sleep(self._delay_s)
        yield BrainToolFinished(
            name=self._tool_name,
            result={"ok": True, "booking_id": "DERO-1"},
            duration_ms=self._delay_s * 1000.0,
        )
        yield BrainTextDelta(text=self._text)
        yield BrainTurnComplete(
            spoken_text=self._text,
            llm_first_token_ms=self._delay_s * 1000.0,
            fallback_used=False,
        )


class FakeFillerBank:
    def __init__(self, clips: dict) -> None:
        self._clips = dict(clips)

    def get(self, filler_id: str) -> bytes:
        return self._clips[filler_id]


class RecordingStore:
    """Minimal store used to observe call-end unbooked logging."""

    def __init__(self) -> None:
        self.unbooked_calls: list[dict[str, str]] = []

    async def log_unbooked_call(
        self, phone: str, patient_name: str = ""
    ) -> dict:
        self.unbooked_calls.append(
            {"phone": phone, "patient_name": patient_name}
        )
        return {"ok": True, "logged": True}


class ScriptedBrain:
    def __init__(self, script: list) -> None:
        self.script = [list(turn) for turn in script]
        self.states: list[ConversationState] = []

    def start(self, state: ConversationState) -> None:
        self.states.append(state)
        state.messages.append({"role": "assistant", "content": "നമസ്കാരം"})

    def note_not_understood(self, state: ConversationState) -> None:
        state.failed_understandings += 1
        self.states.append(state)

    async def respond(self, state: ConversationState, user_text: str):
        turn = self.script.pop(0) if self.script else []
        for event in turn:
            yield event


async def wait_until(cond, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return False


def build_session(
    transport: FakeTransport,
    stt: FakeSTT,
    tts: FakeTTS,
    brain: ScriptedBrain,
    metrics,
    cfg: ClinicConfig,
) -> VoiceSession:
    return build_session_with(
        transport,
        lambda fmt: stt,
        lambda fmt: tts,
        brain,
        metrics,
        cfg,
    )


def build_session_with(
    transport: FakeTransport,
    stt_factory,
    tts_factory,
    brain: ScriptedBrain,
    metrics,
    cfg: ClinicConfig,
    store=None,
) -> VoiceSession:
    return VoiceSession(
        transport=transport,
        stt_factory=stt_factory,
        tts_factory=tts_factory,
        brain=brain,
        fillers=FakeFillerBank(
            {
                "greeting": b"\x01" * 4800,
                "checking": FILLER_CHECKING_PCM,
                "booking": bytes([0x03]) * 4800,
                "still_there": bytes([0x04]) * 4800,
                "tech_error": bytes([0x05]) * 4800,
            }
        ),
        cfg=cfg,
        metrics=metrics,
        session_id="sess_test",
        max_session_s=900,
        store=store,
    )


def test_sentence_buffer_waits_for_terminal_punctuation():
    assert _drain_sentences("waiting waiting") == ([], "waiting waiting")
    assert _drain_sentences("waiting waiting.") == (
        ["waiting waiting."],
        "",
    )
    assert _drain_sentences("first? second!") == (["first?", "second!"], "")


async def test_greeting_plays_as_turn_0(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT()
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(
        lambda: any(
            isinstance(e, ServerAudioEnd) and e.turn_id == 0
            for e in transport.sent_events
        )
    )
    assert ok
    assert any(
        isinstance(e, ServerAudioStart) and e.turn_id == 0
        for e in transport.sent_events
    )
    turn0_frames = [f for f in transport.sent_frames if f[0] == 0]
    assert len(turn0_frames) >= 1
    assert len(turn0_frames[0][1]) <= 4800

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)
    assert stt.close_called
    assert transport.accepted


async def test_final_transcript_runs_turn_and_writes_metrics(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="നമസ്കാരം, എനിക്ക് appointment വേണം")])
    tts = FakeTTS(["നമസ്കാരം, എനിക്ക് appointment വേണം"])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="നമസ്കാരം, എനിക്ക് appointment വേണം"),
                BrainTurnComplete(
                    spoken_text="നമസ്കാരം, എനിക്ക് appointment വേണം",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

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

    states = [e for e in transport.sent_events if isinstance(e, ServerState)]
    assert any(s.state == "thinking" for s in states)
    assert any(s.state == "speaking" for s in states)

    turn1_frames = [f for f in transport.sent_frames if f[0] == 1]
    ok = await wait_until(
        lambda: any(f[0] == 1 for f in transport.sent_frames)
    )
    assert ok
    turn1_frames = [f for f in transport.sent_frames if f[0] == 1]
    assert len(turn1_frames) >= 1

    metrics_path = tmp_path / "metrics.jsonl"
    ok = await wait_until(
        lambda: metrics_path.exists() and metrics_path.read_text().strip() != ""
    )
    assert ok
    data = json.loads(metrics_path.read_text().strip())
    assert data["turn_id"] == 1
    assert data["llm_first_token_ms"] is not None

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)


async def test_slow_tool_call_plays_checking_filler_once_before_tts(
    tmp_path, cfg
):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="എനിക്ക് appointment വേണം")])
    tts = FakeTTS(["ശരി"])
    brain = SlowToolBrain(
        tool_name="check_availability", delay_s=0.4, text="ശരി"
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(
        lambda: any(
            isinstance(e, ServerTranscript) and e.final and e.role == "assistant"
            for e in transport.sent_events
        )
    )
    assert ok

    ok = await wait_until(
        lambda: any(
            f[0] == 1 and f[1][0] == 0x40 for f in transport.sent_frames
        )
    )
    assert ok
    filler_frames = [
        f for f in transport.sent_frames if f[0] == 1 and f[1][0] == 0x02
    ]
    assert len(filler_frames) == 1
    tts_frames = [f for f in transport.sent_frames if f[0] == 1 and f[1][0] == 0x40]
    assert len(tts_frames) >= 1
    assert transport.sent_frames.index(filler_frames[0]) < transport.sent_frames.index(
        tts_frames[0]
    )

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)


async def test_fast_tool_cancels_micro_ack_before_it_plays(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="എനിക്ക് appointment വേണം")])
    tts = FakeTTS(["ശരി"])
    brain = ScriptedBrain(
        [
            [
                BrainToolStarted(name="check_availability", arguments={}),
                BrainToolFinished(
                    name="check_availability",
                    result={
                        "ok": True,
                        "date": "2026-11-25",
                        "slots": [],
                        "total_free": 0,
                    },
                    duration_ms=1.0,
                ),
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

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(
        lambda: any(
            f[0] == 1 and f[1][0] == 0x40 for f in transport.sent_frames
        )
    )
    assert ok
    filler_frames = [
        f
        for f in transport.sent_frames
        if f[0] == 1 and f[1][0] in (0x02, 0x03)
    ]
    assert filler_frames == []

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)


async def test_missing_micro_ack_wav_logs_ascii_warning_and_continues(
    tmp_path, cfg, caplog
):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="എനിക്ക് appointment വേണം")])
    tts = FakeTTS(["ശരി"])
    brain = SlowToolBrain(
        tool_name="check_availability", delay_s=0.4, text="ശരി"
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)
    session.fillers = FakeFillerBank(
        {
            "greeting": b"\x01" * 4800,
            "still_there": b"\x04" * 4800,
            "tech_error": b"\x05" * 4800,
        }
    )

    with caplog.at_level(logging.WARNING, logger="app.pipeline.orchestrator"):
        run_task = asyncio.create_task(session.run())
        ok = await wait_until(
            lambda: any(
                isinstance(e, ServerTranscript)
                and e.final
                and e.role == "assistant"
                for e in transport.sent_events
            )
        )
        assert ok
        audio_ok = await wait_until(
            lambda: any(
                f[0] == 1 and f[1][0] == 0x40
                for f in transport.sent_frames
            )
        )
        assert audio_ok
        transport.incoming_queue.put_nowait(ClientStop(type="stop"))
        await asyncio.wait_for(run_task, timeout=1.0)

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.pipeline.orchestrator"
        and "micro_ack_missing" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert warnings[0].isascii()


async def test_turn_metrics_log_line_is_ascii_and_pii_free(
    tmp_path, cfg, caplog
):
    transport = FakeTransport()
    stt = FakeSTT(
        [STTFinal(utterance_idx=0, text="എന്റെ പേര് Rahul, നമ്പർ 9876543210")]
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
                f[0] == 1 and f[1][0] == 0x40
                for f in transport.sent_frames
            )
        )
        assert ok
        transport.incoming_queue.put_nowait(ClientStop(type="stop"))
        await asyncio.wait_for(run_task, timeout=1.0)

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.pipeline.orchestrator"
        and record.getMessage().startswith("turn_metrics ")
        and "turn=1 " in record.getMessage()
    ]
    assert len(lines) == 1
    line = lines[0]
    assert line.isascii()
    assert re.fullmatch(
        r"turn_metrics turn=1 stt_ms=\d+ llm_ttft_ms=\d+ tool=none "
        r"tool_ms=0 tts_ttfb_ms=\d+ total_ms=\d+ interrupted=false",
        line,
    )
    assert "Rahul" not in line
    assert "9876543210" not in line


async def test_slow_booking_tool_does_not_trip_first_audio_timeout(
    tmp_path, cfg, caplog
):
    """A >5 s write must not consume the TTS first-audio budget."""
    caplog.set_level("ERROR", logger="app.pipeline.orchestrator")

    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="അതെ, ബുക്ക് ചെയ്യൂ")])
    tts = FirstAudioDeadlineTTS(["അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു."])
    brain = SlowToolBrain(
        tool_name="book_appointment",
        delay_s=5.2,
        text="അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.",
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())

    transcript_ok = await wait_until(
        lambda: any(
            isinstance(e, ServerTranscript)
            and e.final
            and e.role == "assistant"
            and e.turn_id == 1
            for e in transport.sent_events
        ),
        timeout=10.0,
    )
    assert transcript_ok

    audio_ok = await wait_until(
        lambda: any(
            f[0] == 1 and f[1][0] == 0x40 for f in transport.sent_frames
        ),
        timeout=5.0,
    )
    assert audio_ok, "no TTS audio after the slow booking write"

    # The stream (and its countdown) may only open after the write finished.
    assert brain.tool_started_at is not None
    assert tts.stream_started_at is not None
    assert tts.stream_started_at - brain.tool_started_at > 5.0

    # The caller heard the cached booking reassurance during the write.
    booking_filler = [
        f for f in transport.sent_frames if f[0] == 1 and f[1][0] == 0x03
    ]
    assert booking_filler
    tts_frames = [
        f for f in transport.sent_frames if f[0] == 1 and f[1][0] == 0x40
    ]
    assert transport.sent_frames.index(booking_filler[0]) < (
        transport.sent_frames.index(tts_frames[0])
    )

    # No timeout, no tech-error filler, no fatal session error.
    assert "first_audio_timeout" not in caplog.text
    assert not any(
        f[0] == 1 and f[1][0] == 0x05 for f in transport.sent_frames
    )
    assert not any(isinstance(e, ServerError) for e in transport.sent_events)

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)


async def test_barge_in_cancels_turn_and_starts_next(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT(
        [
            STTFinal(utterance_idx=0, text="നമസ്കാരം, എനിക്ക് appointment വേണം"),
            STTSpeechStarted(utterance_idx=1),
            STTFinal(utterance_idx=2, text="എനിക്ക് doctor-നോട് സംസാരിക്കണം"),
        ]
    )
    tts = FakeTTS(["നമസ്കാരം", "നമസ്കാരം"])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="നമസ്കാരം"),
                BrainTurnComplete(
                    spoken_text="നമസ്കാരം",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ],
            [
                BrainTextDelta(text="ശരി"),
                BrainTurnComplete(
                    spoken_text="ശരി", llm_first_token_ms=0.05, fallback_used=False
                ),
            ],
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())

    ok = await wait_until(
        lambda: session._current_metrics is not None and session._current_metrics.turn_id == 1
    )
    turn1_metrics = session._current_metrics
    assert turn1_metrics is not None

    ok = await wait_until(
        lambda: any(
            isinstance(e, ServerClear) and e.turn_id == 1 for e in transport.sent_events
        )
    )
    assert ok
    assert turn1_metrics.interrupted is True

    await wait_until(lambda: any(f[0] == 2 for f in transport.sent_frames))
    turn1_frames = [f for f in transport.sent_frames if f[0] == 1]
    assert not turn1_frames

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)


async def test_empty_final_is_not_a_turn(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="")])
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(
        lambda: bool(brain.states) and brain.states[-1].failed_understandings == 1
    )
    assert ok

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)

    assistant_finals = [
        e
        for e in transport.sent_events
        if isinstance(e, ServerTranscript) and e.final and e.role == "assistant"
    ]
    assert assistant_finals == []
    assert session._state == "listening"


async def test_single_char_final_is_not_a_turn(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="?")])
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(
        lambda: bool(brain.states) and brain.states[-1].failed_understandings == 1
    )
    assert ok

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)

    assistant_finals = [
        e
        for e in transport.sent_events
        if isinstance(e, ServerTranscript) and e.final and e.role == "assistant"
    ]
    assert assistant_finals == []
    assert session._state == "listening"


async def test_client_stop_ends_session(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT()
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(lambda: transport.accepted)
    assert ok
    await asyncio.sleep(0.1)

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)
    assert stt.close_called


async def test_stt_fatal_reconnects_once_and_continues(tmp_path, cfg):
    transport = FakeTransport()
    first = FakeSTT(
        [STTFailure(code="socket_drop", message="drop", fatal=True)]
    )
    second = FakeSTT(
        [STTFinal(utterance_idx=0, text="??????? appointment ????")]
    )
    tts = FakeTTS(["???"])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="???"),
                BrainTurnComplete(
                    spoken_text="???", llm_first_token_ms=0.05, fallback_used=False
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    factory_calls = []

    def stt_factory(fmt):
        factory_calls.append(fmt)
        return first if len(factory_calls) == 1 else second

    session = build_session_with(
        transport, stt_factory, lambda fmt: tts, brain, metrics, cfg
    )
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
    assert len(factory_calls) == 2
    assert first.close_called

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)


async def test_stt_fatal_twice_sends_error_and_closes(tmp_path, cfg):
    transport = FakeTransport()
    first = FakeSTT(
        [STTFailure(code="socket_drop", message="drop", fatal=True)]
    )
    second = FakeSTT(
        [STTFailure(code="socket_drop", message="drop again", fatal=True)]
    )
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    factory_calls = []

    def stt_factory(fmt):
        factory_calls.append(fmt)
        return first if len(factory_calls) == 1 else second

    session = build_session_with(
        transport, stt_factory, lambda fmt: tts, brain, metrics, cfg
    )
    run_task = asyncio.create_task(session.run())

    ok = await wait_until(
        lambda: any(
            isinstance(e, ServerError) and e.code == "stt_unavailable"
            for e in transport.sent_events
        )
    )
    assert ok
    assert len(factory_calls) == 2
    assert transport.closed
    assert any(frame[1][0] == 0x05 for frame in transport.sent_frames)

    await asyncio.wait_for(run_task, timeout=2.0)


async def test_tts_error_mid_turn_plays_filler_and_keeps_session(
    tmp_path, cfg
):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="??????? appointment ????")])
    tts = FailingTTS()
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="???"),
                BrainTurnComplete(
                    spoken_text="???", llm_first_token_ms=0.05, fallback_used=False
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)
    run_task = asyncio.create_task(session.run())

    ok = await wait_until(
        lambda: any(
            frame[0] == 1 and frame[1][0] == 0x05
            for frame in transport.sent_frames
        )
    )
    assert ok
    assert not run_task.done()
    assert not transport.closed
    assert not any(isinstance(e, ServerError) for e in transport.sent_events)

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)


async def test_inactivity_prompts_then_hangs_up(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(VoiceSession, "INACTIVITY_PROMPT_S", 0.2)
    monkeypatch.setattr(VoiceSession, "INACTIVITY_HANGUP_S", 0.4)

    transport = FakeTransport()
    stt = FakeSTT()
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)
    run_task = asyncio.create_task(session.run())

    prompted = await wait_until(
        lambda: any(frame[1][0] == 0x04 for frame in transport.sent_frames),
        timeout=2.5,
    )
    assert prompted

    toasted = await wait_until(
        lambda: any(
            isinstance(e, ServerError) and e.code == "session_timeout"
            for e in transport.sent_events
        ),
        timeout=2.5,
    )
    assert toasted
    assert transport.closed

    await asyncio.wait_for(run_task, timeout=2.0)


async def test_metrics_line_written_for_interrupted_turn(tmp_path, cfg):
    transport = FakeTransport()
    stt = FakeSTT(
        [
            STTFinal(utterance_idx=0, text="????????"),
            STTSpeechStarted(utterance_idx=1),
        ]
    )
    tts = FakeTTS(["????????", "???"])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="????????"),
                BrainTurnComplete(
                    spoken_text="????????",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ]
        ]
    )
    metrics_path = tmp_path / "metrics.jsonl"
    metrics = MetricsSink(metrics_path)
    session = build_session(transport, stt, tts, brain, metrics, cfg)
    run_task = asyncio.create_task(session.run())

    ok = await wait_until(
        lambda: any(
            isinstance(e, ServerClear) and e.turn_id == 1
            for e in transport.sent_events
        )
    )
    assert ok

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)

    lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines
    turns = [json.loads(line) for line in lines]
    assert any(
        turn["turn_id"] == 1 and turn["interrupted"] is True for turn in turns
    )


# ---- caller ID + graceful hangup -----------------------------------------


async def test_caller_phone_reaches_conversation_state(tmp_path, cfg):
    transport = FakeTransport()
    transport.caller_phone = "+919812345678"
    stt = FakeSTT()
    tts = FakeTTS()
    brain = ScriptedBrain([])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())
    ok = await wait_until(lambda: bool(brain.states))
    assert ok
    assert session.caller_phone == "+919812345678"
    assert brain.states[0].caller_phone == "+919812345678"

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=1.0)


async def test_call_end_without_new_booking_logs_unbooked_call(
    tmp_path, cfg
):
    transport = FakeTransport()
    transport.caller_phone = "+919812345678"
    stt = FakeSTT(
        [STTFinal(utterance_idx=0, text="നാളെ appointment ഉണ്ടോ?")]
    )
    tts = FakeTTS(["നാളെ രാവിലെ slots ഉണ്ട്."])
    brain = ScriptedBrain(
        [
            [
                BrainTextDelta(text="നാളെ രാവിലെ slots ഉണ്ട്."),
                BrainTurnComplete(
                    spoken_text="നാളെ രാവിലെ slots ഉണ്ട്.",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    store = RecordingStore()
    session = build_session_with(
        transport,
        lambda fmt: stt,
        lambda fmt: tts,
        brain,
        metrics,
        cfg,
        store=store,
    )

    run_task = asyncio.create_task(session.run())
    answered = await wait_until(
        lambda: any(
            isinstance(e, ServerTranscript)
            and e.final
            and e.role == "assistant"
            and e.turn_id == 1
            for e in transport.sent_events
        )
    )
    assert answered

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)

    assert session.has_new_booking is False
    assert store.unbooked_calls == [
        {"phone": "+919812345678", "patient_name": ""}
    ]


async def test_call_end_with_new_booking_skips_unbooked_logging(
    tmp_path, cfg
):
    transport = FakeTransport()
    transport.caller_phone = "+919812345678"
    stt = FakeSTT(
        [STTFinal(utterance_idx=0, text="അതെ, book ചെയ്യൂ")]
    )
    tts = FakeTTS(["അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു."])
    brain = ScriptedBrain(
        [
            [
                BrainToolStarted(name="book_appointment", arguments={}),
                BrainToolFinished(
                    name="book_appointment",
                    result={
                        "ok": True,
                        "booked": True,
                        "booking_id": "DERO-1",
                    },
                    duration_ms=1.0,
                ),
                BrainTextDelta(text="അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു."),
                BrainTurnComplete(
                    spoken_text="അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.",
                    llm_first_token_ms=0.05,
                    fallback_used=False,
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    store = RecordingStore()
    session = build_session_with(
        transport,
        lambda fmt: stt,
        lambda fmt: tts,
        brain,
        metrics,
        cfg,
        store=store,
    )

    run_task = asyncio.create_task(session.run())
    answered = await wait_until(
        lambda: any(
            isinstance(e, ServerTranscript)
            and e.final
            and e.role == "assistant"
            and e.turn_id == 1
            for e in transport.sent_events
        )
    )
    assert answered

    transport.incoming_queue.put_nowait(ClientStop(type="stop"))
    await asyncio.wait_for(run_task, timeout=2.0)

    assert session.has_new_booking is True
    assert store.unbooked_calls == []


def _end_call_turn(text: str = "ശരി, നന്ദി!") -> list:
    return [
        BrainTextDelta(text=text),
        BrainHangupRequested(reason="completed"),
        BrainTurnComplete(
            spoken_text=text,
            llm_first_token_ms=0.05,
            fallback_used=False,
        ),
    ]


async def test_end_call_finishes_audio_waits_for_playback_then_hangs_up(
    tmp_path, cfg
):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="ഇല്ല, വേറെ ഒന്നും വേണ്ട")])
    tts = FakeTTS(["ശരി, നന്ദി!"])
    brain = ScriptedBrain([_end_call_turn()])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())

    audio_done = await wait_until(
        lambda: any(
            isinstance(e, ServerAudioEnd) and e.turn_id == 1
            for e in transport.sent_events
        )
    )
    assert audio_done
    await asyncio.sleep(0.1)
    assert not any(isinstance(e, ServerHangup) for e in transport.sent_events)
    assert not transport.closed

    transport.incoming_queue.put_nowait(
        ClientPlaybackDone(type="playback_done", turn_id=1)
    )
    closed = await wait_until(lambda: transport.closed)
    assert closed
    assert transport.close_reason == "completed"
    hangups = [e for e in transport.sent_events if isinstance(e, ServerHangup)]
    assert [e.reason for e in hangups] == ["completed"]
    assert not any(isinstance(e, ServerError) for e in transport.sent_events)

    await asyncio.wait_for(run_task, timeout=2.0)
    assert session._state == "idle"


async def test_end_call_hangup_falls_back_without_playback_done(
    tmp_path, cfg, monkeypatch
):
    monkeypatch.setattr(VoiceSession, "HANGUP_PLAYBACK_MIN_S", 0.2)
    monkeypatch.setattr(VoiceSession, "HANGUP_PLAYBACK_PAD_S", 0.0)

    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="വേണ്ട, നന്ദി")])
    tts = FakeTTS(["ശരി, നന്ദി!"])
    brain = ScriptedBrain([_end_call_turn()])
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())

    closed = await wait_until(lambda: transport.closed, timeout=3.0)
    assert closed
    assert transport.close_reason == "completed"
    assert any(isinstance(e, ServerHangup) for e in transport.sent_events)
    assert not any(isinstance(e, ServerError) for e in transport.sent_events)

    await asyncio.wait_for(run_task, timeout=2.0)


async def test_end_call_without_text_speaks_farewell_then_hangs_up(
    tmp_path, cfg
):
    transport = FakeTransport()
    stt = FakeSTT([STTFinal(utterance_idx=0, text="ഇല്ല, നന്ദി")])
    tts = FakeTTS([VoiceSession.FAREWELL_TEXT])
    brain = ScriptedBrain(
        [
            [
                BrainToolStarted(
                    name="end_call", arguments={"reason": "completed"}
                ),
                BrainToolFinished(
                    name="end_call",
                    result={"ok": True, "call_ended": True},
                    duration_ms=0.0,
                ),
                BrainHangupRequested(reason="completed"),
                BrainTurnComplete(
                    spoken_text="", llm_first_token_ms=0.05, fallback_used=False
                ),
            ]
        ]
    )
    metrics = MetricsSink(tmp_path / "metrics.jsonl")
    session = build_session(transport, stt, tts, brain, metrics, cfg)

    run_task = asyncio.create_task(session.run())

    transcript_ok = await wait_until(
        lambda: any(
            isinstance(e, ServerTranscript)
            and e.final
            and e.role == "assistant"
            and e.turn_id == 1
            and e.text == VoiceSession.FAREWELL_TEXT
            for e in transport.sent_events
        )
    )
    assert transcript_ok

    audio_done = await wait_until(
        lambda: any(
            isinstance(e, ServerAudioEnd) and e.turn_id == 1
            for e in transport.sent_events
        )
    )
    assert audio_done
    farewell_frames = [
        frame
        for frame in transport.sent_frames
        if frame[0] == 1 and frame[1][0] == 0x40
    ]
    assert farewell_frames
    await asyncio.sleep(0.1)
    assert not any(isinstance(e, ServerHangup) for e in transport.sent_events)
    assert not transport.closed

    transport.incoming_queue.put_nowait(
        ClientPlaybackDone(type="playback_done", turn_id=1)
    )
    closed = await wait_until(lambda: transport.closed)
    assert closed
    assert transport.close_reason == "completed"
    hangups = [e for e in transport.sent_events if isinstance(e, ServerHangup)]
    assert [e.reason for e in hangups] == ["completed"]
    assert not any(isinstance(e, ServerError) for e in transport.sent_events)

    assistant_texts = [
        e.text
        for e in transport.sent_events
        if isinstance(e, ServerTranscript)
        and e.final
        and e.role == "assistant"
    ]
    assert assistant_texts == [VoiceSession.FAREWELL_TEXT]

    await asyncio.wait_for(run_task, timeout=2.0)


# ---- pacing: first-clause flush + filler rotation ------------------------


def test_first_clause_splits_on_comma_only_when_eager():
    text = "one two three four five six, seven, eight"

    assert _drain_sentences(text) == ([], text)
    assert _drain_sentences(text, eager=True) == (
        ["one two three four five six"],
        "seven, eight",
    )
    assert _drain_sentences("hello, world", eager=True) == (
        [],
        "hello, world",
    )


def test_ellipsis_is_a_sentence_boundary():
    assert _drain_sentences("ആഹ്, ഒരു സെക്കന്റ്... ശരി") == (
        ["ആഹ്, ഒരു സെക്കന്റ്..."],
        "ശരി",
    )


def test_checking_fillers_rotate_without_repeating(tmp_path, cfg):
    transport = FakeTransport()
    session = build_session(
        transport,
        FakeSTT(),
        FakeTTS(),
        ScriptedBrain([]),
        MetricsSink(tmp_path / "metrics.jsonl"),
        cfg,
    )
    session.fillers = FakeFillerBank(
        {
            "checking": b"\x00",
            **{
                f"checking_{index}": bytes([0x10 + index])
                for index in range(1, 6)
            },
        }
    )

    picks = [session._next_checking_clip() for _ in range(6)]

    assert all(a != b for a, b in zip(picks, picks[1:]))
    assert picks[0] == picks[5]
    assert set(picks[:5]) == {
        bytes([0x10 + index]) for index in range(1, 6)
    }



# ---- brain-level invariants (redaction + end_call) ------------------------


async def test_booking_tool_result_hides_booking_id(
    cfg, fixed_clock, memory_store
):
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
    llm = ScriptedLLMClient(
        [[book_call], [LLMTextDelta("അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.")]]
    )
    tools = ToolExecutor(memory_store, cfg, fixed_clock, "sess_hide")
    brain = ReceptionistBrain(llm, tools, cfg, fixed_clock)
    state = ConversationState(session_id="sess_hide")
    brain.start(state)

    events = [event async for event in brain.respond(state, "അതെ, ബുക്ക് ചെയ്യൂ")]

    assert any(isinstance(e, BrainToolFinished) for e in events)
    assert tools.successful_booking_ids
    booking_id = next(iter(tools.successful_booking_ids))

    tool_messages = [m for m in state.messages if m["role"] == "tool"]
    assert tool_messages
    payload = json.loads(tool_messages[-1]["content"])
    assert payload["ok"] is True
    assert "booking_id" not in payload
    assert booking_id not in tool_messages[-1]["content"]


async def test_end_call_yields_hangup_request(cfg, fixed_clock, memory_store):
    end_call = LLMToolCall(
        id="call_end", name="end_call", arguments_json='{"reason":"completed"}'
    )
    llm = ScriptedLLMClient(
        [[LLMTextDelta("ശരി, നന്ദി! നാളെ കാണാം."), end_call]]
    )
    tools = ToolExecutor(memory_store, cfg, fixed_clock, "sess_end")
    brain = ReceptionistBrain(llm, tools, cfg, fixed_clock)
    state = ConversationState(session_id="sess_end")
    brain.start(state)

    events = [event async for event in brain.respond(state, "ഇല്ല, നന്ദി")]

    hangups = [e for e in events if isinstance(e, BrainHangupRequested)]
    assert [h.reason for h in hangups] == ["completed"]
    roles = [m["role"] for m in state.messages]
    assert roles == ["assistant", "user", "assistant", "tool", "assistant"]
    result = json.loads(state.messages[3]["content"])
    assert result == {"ok": True, "call_ended": True}


async def test_caller_phone_is_injected_into_system_context(
    cfg, fixed_clock, memory_store
):
    llm = ScriptedLLMClient([[LLMTextDelta("ശരി.")]])
    tools = ToolExecutor(memory_store, cfg, fixed_clock, "sess_phone")
    brain = ReceptionistBrain(llm, tools, cfg, fixed_clock)
    state = ConversationState(
        session_id="sess_phone", caller_phone="+919876543210"
    )
    brain.start(state)

    _ = [event async for event in brain.respond(state, "ഹലോ")]

    system_texts = [
        m["content"] for m in llm.calls[0] if m["role"] == "system"
    ]
    assert any("+919876543210" in text for text in system_texts)

