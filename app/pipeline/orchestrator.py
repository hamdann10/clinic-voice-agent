"""VoiceSession: wires transport, STT, TTS, brain and metrics into one turn loop."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Callable

from app.brain.receptionist import (
    BrainTextDelta,
    BrainToolFinished,
    BrainToolStarted,
    BrainTurnComplete,
    ConversationState,
    ReceptionistBrain,
)
from app.config import ClinicConfig
from app.pipeline.metrics import MetricsSink, TurnMetrics
from app.speech.audio_format import AudioFormat
from app.speech.filler import FillerBank
from app.speech.stt_sarvam import (
    STTClient,
    STTFailure,
    STTFinal,
    STTPartial,
    STTSpeechEnded,
    STTSpeechStarted,
)
from app.speech.tts_sarvam import TTSClient
from app.transport.base import AudioTransport, TransportClosed
from app.transport.protocol import (
    ClientPlaybackDone,
    ClientStop,
    ServerAudioEnd,
    ServerAudioStart,
    ServerClear,
    ServerError,
    ServerMetrics,
    ServerSession,
    ServerState,
    ServerTranscript,
    ServerTool,
)

logger = logging.getLogger(__name__)

STTFactory = Callable[[AudioFormat], STTClient]
TTSFactory = Callable[[AudioFormat], TTSClient]

TURN_FRAME_MS = 100


class VoiceSession:
    INACTIVITY_PROMPT_S: float = 20.0       # play "still_there" once
    INACTIVITY_HANGUP_S: float = 45.0       # after prompt: send ServerError(session_timeout, fatal=True), close

    def __init__(
        self,
        transport: AudioTransport,
        stt_factory: STTFactory,
        tts_factory: TTSFactory,
        brain: ReceptionistBrain,
        fillers: FillerBank,
        cfg: ClinicConfig,
        metrics: MetricsSink,
        session_id: str,
        max_session_s: int,
    ) -> None:
        self.transport = transport
        self._stt_factory = stt_factory
        self._tts_factory = tts_factory
        self.brain = brain
        self.fillers = fillers
        self.cfg = cfg
        self.metrics_sink = metrics
        self.session_id = session_id
        self.max_session_s = max_session_s

        self.turn_id: int = 0
        self._state = "idle"
        self._conversation_state: ConversationState | None = None
        self._turn_task: asyncio.Task | None = None
        self._tts_task: asyncio.Task | None = None
        self._current_metrics: TurnMetrics | None = None
        self._stt_failures = 0
        self._speech_end_at: float | None = None

        self._stop_event = asyncio.Event()
        self._idle_since: float | None = None
        self._hangup_at: float = 0.0
        self._inactivity_prompted: bool = False

    # ---- public API ----------------------------------------------------
    async def run(self) -> None:
        await self.transport.accept()
        await self.transport.send_event(
            ServerSession(
                session_id=self.session_id,
                output_sample_rate=24000,
                output_encoding="linear16",
            )
        )
        self._conversation_state = ConversationState(session_id=self.session_id)
        self.brain.start(self._conversation_state)

        self.turn_id = 0
        await self._play_pcm(0, self.fillers.get("greeting"))
        await self._set_state("listening")

        stt = self._stt_factory(self.transport.input_format)
        self._stt_client = stt
        await stt.connect()
        tts = self._tts_factory(self.transport.output_format)
        self._tts_client = tts

        async def pump_mic() -> None:
            try:
                async for item in self.transport.incoming():
                    if self._stop_event.is_set():
                        return
                    if isinstance(item, ClientStop):
                        self._stop_event.set()
                        await stt.close()
                        await self._cancel_turn_task()
                        return
                    if isinstance(item, ClientPlaybackDone):
                        if item.turn_id == self.turn_id:
                            await self._set_state("listening")
                        continue
                    if isinstance(item, bytes):
                        await stt.send_audio(item)
            except TransportClosed:
                # The caller hung up: end the session quietly, not with an ASGI error.
                logger.info("transport_closed %s", self.session_id)
                self._stop_event.set()
                await stt.close()
                await self._cancel_turn_task()

        async def pump_stt() -> None:
            async for event in stt.events():
                if self._stop_event.is_set():
                    return
                if isinstance(event, STTSpeechStarted):
                    self._speech_end_at = None
                    await self._handle_speech_started()
                elif isinstance(event, STTPartial):
                    await self.transport.send_event(
                        ServerTranscript(
                            role="user",
                            text=event.text,
                            final=False,
                            turn_id=self.turn_id,
                        )
                    )
                elif isinstance(event, STTSpeechEnded):
                    # The caller stopped talking; the turn itself starts at STTFinal.
                    self._speech_end_at = time.perf_counter()
                elif isinstance(event, STTFinal):
                    if event.text.strip():
                        await self.transport.send_event(
                            ServerTranscript(
                                role="user",
                                text=event.text,
                                final=True,
                                turn_id=self.turn_id,
                            )
                        )
                        await self._start_turn(event.text)
                    else:
                        self.brain.note_not_understood(self._conversation_state)
                elif isinstance(event, STTFailure) and event.fatal:
                    await self._handle_stt_failure(event)

        async def watchdog() -> None:
            while not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=self.INACTIVITY_PROMPT_S
                    )
                except asyncio.TimeoutError:
                    await self._inactivity_tick()

        async with asyncio.TaskGroup() as tg:
            tg.create_task(pump_mic())
            tg.create_task(pump_stt())
            tg.create_task(watchdog())

        await self._stt_client.close()
        await self._cancel_turn_task()

    # ---- state ---------------------------------------------------------
    async def _set_state(self, new_state: str) -> None:
        self._state = new_state
        if new_state in ("idle", "listening"):
            self._idle_since = time.perf_counter()
        await self.transport.send_event(ServerState(state=new_state))

    # ---- barge-in -------------------------------------------------------
    async def _handle_speech_started(self) -> None:
        metrics = self._current_metrics
        task = self._turn_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if metrics is not None:
                metrics.interrupted = True
        await self.transport.clear_playback(self.turn_id)
        await self._set_state("listening")

    # ---- turns ---------------------------------------------------------
    async def _start_turn(self, user_text: str) -> None:
        self.turn_id += 1
        turn_id = self.turn_id
        metrics = TurnMetrics(session_id=self.session_id, turn_id=turn_id)
        metrics.t_speech_end = self._speech_end_at
        self._speech_end_at = None
        metrics.t_stt_final = time.perf_counter()
        self._current_metrics = metrics
        task = asyncio.create_task(self._run_turn(turn_id, user_text, metrics))
        self._turn_task = task

    async def _run_turn(
        self, turn_id: int, user_text: str, metrics: TurnMetrics
    ) -> None:
        self._current_metrics = metrics
        self._state = "thinking"
        await self.transport.send_event(ServerState(state="thinking"))
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task = asyncio.create_task(self._run_tts(turn_id, tts_queue, metrics))
        self._tts_task = tts_task
        try:
            async for event in self.brain.respond(
                self._conversation_state, user_text
            ):
                if isinstance(event, BrainTextDelta):
                    if metrics.t_llm_first_token is None:
                        metrics.t_llm_first_token = time.perf_counter()
                    if metrics.t_first_text_queued is None:
                        metrics.t_first_text_queued = time.perf_counter()
                        await self.transport.send_event(
                            ServerAudioStart(turn_id=turn_id)
                        )
                        await self._set_state("speaking")
                    await tts_queue.put(event.text)
                elif isinstance(event, BrainToolStarted):
                    metrics.t_tool_start = time.perf_counter()
                    metrics.tools.append(event.name)
                    await self.transport.send_event(
                        ServerTool(name=event.name, status="started")
                    )
                    if metrics.t_first_text_queued is None:
                        filler_id = (
                            "checking"
                            if event.name == "check_availability"
                            else "booking"
                            if event.name == "book_appointment"
                            else None
                        )
                        if filler_id is not None:
                            await self._play_pcm(
                                turn_id, self.fillers.get(filler_id)
                            )
                elif isinstance(event, BrainToolFinished):
                    metrics.t_tool_end = time.perf_counter()
                    if metrics.t_tool_start is not None:
                        metrics.tool_ms_total += max(
                            0.0, metrics.t_tool_end - metrics.t_tool_start
                        )
                    await self.transport.send_event(
                        ServerTool(
                            name=event.name,
                            status="ok" if event.result.get("ok") else "error",
                        )
                    )
                elif isinstance(event, BrainTurnComplete):
                    await self.transport.send_event(
                        ServerTranscript(
                            role="assistant",
                            text=event.spoken_text,
                            final=True,
                            turn_id=turn_id,
                        )
                    )
                    await tts_queue.put(None)
            await tts_task
            await self.transport.send_event(metrics.to_event())
        finally:
            if not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
            self.metrics_sink.write(metrics)

    async def _run_tts(
        self,
        turn_id: int,
        queue: asyncio.Queue,
        metrics: TurnMetrics,
    ) -> None:
        async def text_chunks() -> AsyncIterator[str]:
            while True:
                item = await queue.get()
                if item is None:
                    return
                yield item

        async for pcm in self._tts_client.synthesize_stream(text_chunks()):
            if metrics.t_tts_first_audio is None:
                metrics.t_tts_first_audio = time.perf_counter()
            await self.transport.send_audio(pcm, turn_id)
        await self.transport.send_event(ServerAudioEnd(turn_id=turn_id))

    # ---- playback -------------------------------------------------------
    async def _play_pcm(self, turn_id: int, pcm: bytes) -> None:
        fmt = self.transport.output_format
        chunk_size = fmt.bytes_for_ms(TURN_FRAME_MS)
        if len(pcm) > 0:
            await self.transport.send_event(ServerAudioStart(turn_id=turn_id))
        for offset in range(0, len(pcm), chunk_size):
            await self.transport.send_audio(pcm[offset : offset + chunk_size], turn_id)
        if len(pcm) > 0:
            await self.transport.send_event(ServerAudioEnd(turn_id=turn_id))

    # ---- lifecycle helpers ----------------------------------------------
    async def _cancel_turn_task(self) -> None:
        task = self._turn_task
        if task is None or task.done():
            return
        self._turn_task = None
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _handle_stt_failure(self, event: STTFailure) -> None:
        self._stt_failures += 1
        if self._stt_failures > 1:
            await self.transport.send_event(
                ServerError(
                    code="stt_unavailable",
                    message="speech recognition unavailable",
                    fatal=True,
                )
            )
            await self._play_pcm(
                self.turn_id, self.fillers.get("tech_error")
            )
            return
        logger.warning("stt_failure_reconnect %s", event.code)

    async def _inactivity_tick(self) -> None:
        if self._state not in ("idle", "listening"):
            return
        now = time.perf_counter()
        if self._idle_since is None or now - self._idle_since < self.INACTIVITY_PROMPT_S:
            return
        if not self._inactivity_prompted:
            self._inactivity_prompted = True
            await self._play_pcm(self.turn_id, self.fillers.get("still_there"))
            self._hangup_at = time.perf_counter() + self.INACTIVITY_HANGUP_S
            return
        if time.perf_counter() - self._hangup_at >= self.INACTIVITY_HANGUP_S:
            self._inactivity_prompted = False
            self._stop_event.set()
            await self.transport.send_event(
                ServerError(
                    code="session_timeout",
                    message="caller went silent",
                    fatal=True,
                )
            )
            await self.transport.close(code=1000, reason="session_timeout")
