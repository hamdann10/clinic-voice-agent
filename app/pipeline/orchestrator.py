"""VoiceSession: wires transport, STT, TTS, brain and metrics into one turn loop."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import AsyncIterator, Callable

from app.brain.receptionist import (
    BrainHangupRequested,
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
from app.speech.tts_sarvam import TTSClient, TTSError
from app.transport.base import AudioTransport, TransportClosed
from app.transport.protocol import (
    ClientPlaybackDone,
    ClientStop,
    ServerAudioEnd,
    ServerAudioStart,
    ServerClear,
    ServerError,
    ServerHangup,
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
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:\s+|$)")


def _ascii(value: object) -> str:
    """Keep every log payload encodable on a Windows cp1252 console."""
    return str(value).encode("ascii", "backslashreplace").decode("ascii")


def _drain_sentences(buffer: str) -> tuple[list[str], str]:
    """Split complete sentences off ``buffer``; return (sentences, remainder)."""
    sentences: list[str] = []
    while True:
        match = _SENTENCE_BOUNDARY_RE.search(buffer)
        if match is None:
            break
        sentence = buffer[: match.start()].strip()
        buffer = buffer[match.end() :]
        if sentence:
            sentences.append(sentence)
    return sentences, buffer


class VoiceSession:
    INACTIVITY_PROMPT_S: float = 20.0       # play "still_there" once
    INACTIVITY_HANGUP_S: float = 45.0       # after prompt: send ServerError(session_timeout, fatal=True), close
    HANGUP_PLAYBACK_PAD_S: float = 1.0      # grace after the goodbye finishes playing
    HANGUP_PLAYBACK_MIN_S: float = 1.5
    HANGUP_PLAYBACK_MAX_S: float = 10.0
    OUTPUT_BYTES_PER_S: int = 24000 * 2     # PCM16 mono output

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
        self.caller_phone: str | None = None
        self._state = "idle"
        self._conversation_state: ConversationState | None = None
        self._turn_task: asyncio.Task | None = None
        self._tts_task: asyncio.Task | None = None
        self._current_metrics: TurnMetrics | None = None
        self._stt_client: STTClient | None = None
        self._tts_client: TTSClient | None = None
        self._stt_failures = 0
        self._speech_end_at: float | None = None
        self._session_started_at: float | None = None

        self._stop_event = asyncio.Event()
        self._idle_since: float | None = None
        self._hangup_at: float = 0.0
        self._inactivity_prompted: bool = False

        self._playback_events: dict[int, asyncio.Event] = {}
        self._audio_bytes: dict[int, int] = {}
        self._hangup_requested: bool = False
        self._hangup_reason: str = "completed"

    # ---- public API ----------------------------------------------------
    async def run(self) -> None:
        await self.transport.accept()
        self.caller_phone = getattr(self.transport, "caller_phone", None)
        await self.transport.send_event(
            ServerSession(
                session_id=self.session_id,
                output_sample_rate=24000,
                output_encoding="linear16",
            )
        )
        self._conversation_state = ConversationState(
            session_id=self.session_id, caller_phone=self.caller_phone
        )
        self.brain.start(self._conversation_state)

        self.turn_id = 0
        self._session_started_at = time.perf_counter()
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
                        await self._close_stt()
                        await self._cancel_turn_task()
                        return
                    if isinstance(item, ClientPlaybackDone):
                        done_event = self._playback_events.get(item.turn_id)
                        if done_event is not None:
                            done_event.set()
                        if item.turn_id == self.turn_id:
                            await self._set_state("listening")
                        continue
                    if isinstance(item, bytes):
                        client = self._stt_client
                        if client is None:
                            continue
                        try:
                            await client.send_audio(item)
                        except Exception:  # noqa: BLE001 - audio is best effort
                            logger.warning(
                                "stt_send_failed session_id=%s",
                                self.session_id,
                            )
            except TransportClosed:
                # The caller hung up: end the session quietly, not with an ASGI error.
                logger.info("transport_closed %s", self.session_id)
                self._stop_event.set()
                await self._close_stt()
                await self._cancel_turn_task()

        async def pump_stt() -> None:
            while not self._stop_event.is_set():
                client = self._stt_client
                if client is None:
                    return
                reconnected = False
                try:
                    async for event in client.events():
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
                            if len(event.text.strip()) >= 2:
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
                                self.brain.note_not_understood(
                                    self._conversation_state
                                )
                        elif isinstance(event, STTFailure) and event.fatal:
                            if not await self._handle_stt_failure(event):
                                return
                            # Switch to the reconnected client.
                            reconnected = True
                            break
                except Exception as exc:  # noqa: BLE001 - event stream boundary
                    logger.error(
                        "stt_stream_failed session_id=%s error=%s",
                        self.session_id,
                        type(exc).__name__,
                    )
                    return
                if not reconnected:
                    return

        async def watchdog() -> None:
            interval = max(0.02, min(1.0, self.INACTIVITY_PROMPT_S / 4.0))
            while not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=interval
                    )
                    return
                except asyncio.TimeoutError:
                    await self._inactivity_tick()

        tasks = [
            asyncio.create_task(pump_mic()),
            asyncio.create_task(pump_stt()),
            asyncio.create_task(watchdog()),
        ]
        stop_task = asyncio.create_task(self._stop_event.wait())
        try:
            done, _pending = await asyncio.wait(
                [*tasks, stop_task], return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                if task is stop_task or task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    logger.error(
                        "session_task_failed session_id=%s error=%s",
                        self.session_id,
                        type(exc).__name__,
                    )
        finally:
            for task in [*tasks, stop_task]:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, stop_task, return_exceptions=True)

        await self._close_stt()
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
            # Mark before cancelling: the done-callback writes the metrics line.
            if metrics is not None:
                metrics.interrupted = True
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self.transport.clear_playback(self.turn_id)
        await self._set_state("listening")

    # ---- turns ---------------------------------------------------------
    async def _start_turn(self, user_text: str) -> None:
        self.turn_id += 1
        turn_id = self.turn_id
        self._playback_events[turn_id] = asyncio.Event()
        self._audio_bytes[turn_id] = 0
        self._hangup_requested = False
        self._hangup_reason = "completed"
        metrics = TurnMetrics(session_id=self.session_id, turn_id=turn_id)
        metrics.t_speech_end = self._speech_end_at
        self._speech_end_at = None
        metrics.t_stt_final = time.perf_counter()
        self._current_metrics = metrics
        task = asyncio.create_task(self._run_turn(turn_id, user_text, metrics))
        task.add_done_callback(
            lambda _task, m=metrics: self._write_metrics(m)
        )
        self._turn_task = task

    def _write_metrics(self, metrics: TurnMetrics) -> None:
        """Write one line per turn, including turns cancelled before running."""
        self.metrics_sink.write(metrics)
        logger.info(
            "turn_metrics session_id=%s %s",
            self.session_id,
            metrics.to_json_line(),
        )

    async def _run_turn(
        self, turn_id: int, user_text: str, metrics: TurnMetrics
    ) -> None:
        self._current_metrics = metrics
        self._state = "thinking"
        await self.transport.send_event(ServerState(state="thinking"))
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task = asyncio.create_task(self._run_tts(turn_id, tts_queue, metrics))
        self._tts_task = tts_task
        tech_error_text = self.cfg.filler_text("tech_error")
        tts_buffer = ""

        async def queue_text(text: str, *, flush: bool = False) -> None:
            nonlocal tts_buffer
            tts_buffer += text
            sentences, tts_buffer = _drain_sentences(tts_buffer)
            if flush and tts_buffer.strip():
                sentences.append(tts_buffer.strip())
                tts_buffer = ""
            for sentence in sentences:
                if metrics.t_first_text_queued is None:
                    metrics.t_first_text_queued = time.perf_counter()
                    await self.transport.send_event(
                        ServerAudioStart(turn_id=turn_id)
                    )
                    await self._set_state("speaking")
                await tts_queue.put(sentence)

        try:
            async for event in self.brain.respond(
                self._conversation_state, user_text
            ):
                if isinstance(event, BrainTextDelta):
                    if event.text == tech_error_text:
                        # SPEC §3: LLM fallback speaks the filler PCM, not TTS.
                        await self._play_pcm(
                            turn_id, self.fillers.get("tech_error")
                        )
                        continue
                    if metrics.t_llm_first_token is None:
                        metrics.t_llm_first_token = time.perf_counter()
                    await queue_text(event.text)
                elif isinstance(event, BrainToolStarted):
                    # Speak any pending fragment before the hold filler.
                    await queue_text("", flush=True)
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
                    metrics.tool_ms_total += max(0.0, event.duration_ms)
                    await self.transport.send_event(
                        ServerTool(
                            name=event.name,
                            status="ok" if event.result.get("ok") else "error",
                        )
                    )
                elif isinstance(event, BrainHangupRequested):
                    # Keep streaming the goodbye; hang up after audio playback.
                    self._hangup_requested = True
                    self._hangup_reason = event.reason
                elif isinstance(event, BrainTurnComplete):
                    await queue_text("", flush=True)
                    metrics.fallback_used = event.fallback_used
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
            if self._hangup_requested:
                await self._shielded_terminate(turn_id, self._hangup_reason)
        finally:
            if not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise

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

        try:
            async for pcm in self._tts_client.synthesize_stream(text_chunks()):
                if metrics.t_tts_first_audio is None:
                    metrics.t_tts_first_audio = time.perf_counter()
                self._audio_bytes[turn_id] = (
                    self._audio_bytes.get(turn_id, 0) + len(pcm)
                )
                await self.transport.send_audio(pcm, turn_id)
        except TTSError as exc:
            logger.error(
                "tts_error session_id=%s turn_id=%d code=%s",
                self.session_id,
                turn_id,
                _ascii(str(exc)[:120]),
            )
            await self._play_pcm(
                turn_id, self.fillers.get("tech_error")
            )
            return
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
            self._audio_bytes[turn_id] = (
                self._audio_bytes.get(turn_id, 0) + len(pcm)
            )
            await self.transport.send_event(ServerAudioEnd(turn_id=turn_id))

    # ---- graceful hangup -------------------------------------------------
    def _playback_timeout_s(self, turn_id: int) -> float:
        duration = self._audio_bytes.get(turn_id, 0) / self.OUTPUT_BYTES_PER_S
        return min(
            self.HANGUP_PLAYBACK_MAX_S,
            max(
                self.HANGUP_PLAYBACK_MIN_S,
                duration + self.HANGUP_PLAYBACK_PAD_S,
            ),
        )

    async def _await_playback(self, turn_id: int) -> None:
        done_event = self._playback_events.get(turn_id)
        if done_event is None:
            return
        try:
            await asyncio.wait_for(
                done_event.wait(), timeout=self._playback_timeout_s(turn_id)
            )
        except asyncio.TimeoutError:
            logger.info(
                "hangup_playback_timeout session_id=%s turn_id=%d",
                self.session_id,
                turn_id,
            )

    async def _terminate_call(self, turn_id: int, reason: str) -> None:
        """Hang up after the goodbye audio played, without an error frame."""
        await self._await_playback(turn_id)
        logger.info(
            "call_completed session_id=%s turn_id=%d reason=%s",
            self.session_id,
            turn_id,
            _ascii(reason),
        )
        await self.transport.send_event(ServerHangup(reason=reason))
        await self._set_state("idle")
        await self.transport.close(code=1000, reason="completed")
        self._stop_event.set()

    async def _shielded_terminate(self, turn_id: int, reason: str) -> None:
        """A barge-in cancels the turn task; never truncate the hangup."""
        terminate = asyncio.ensure_future(
            self._terminate_call(turn_id, reason)
        )
        try:
            await asyncio.shield(terminate)
        except asyncio.CancelledError:
            await terminate
            raise

    # ---- lifecycle helpers ----------------------------------------------
    async def _close_stt(self) -> None:
        client = self._stt_client
        if client is None:
            return
        try:
            await client.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            logger.warning(
                "stt_close_failed session_id=%s", self.session_id
            )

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

    async def _reconnect_stt(self) -> bool:
        old = self._stt_client
        if old is not None:
            try:
                await old.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                logger.warning(
                    "stt_close_failed session_id=%s", self.session_id
                )
        try:
            client = self._stt_factory(self.transport.input_format)
            await client.connect()
        except Exception as exc:  # noqa: BLE001 - factory boundary
            logger.error(
                "stt_reconnect_failed session_id=%s error=%s",
                self.session_id,
                type(exc).__name__,
            )
            return False
        self._stt_client = client
        return True

    async def _handle_stt_failure(self, event: STTFailure) -> bool:
        """Reconnect once; return True if the session can continue."""
        self._stt_failures += 1
        if self._stt_failures > 1:
            logger.error(
                "stt_unavailable session_id=%s code=%s",
                self.session_id,
                _ascii(event.code),
            )
            await self._fail_session(
                "stt_unavailable",
                "speech recognition unavailable",
                filler_id="tech_error",
            )
            return False
        logger.warning(
            "stt_reconnect session_id=%s code=%s",
            self.session_id,
            _ascii(event.code),
        )
        if await self._reconnect_stt():
            return True
        # A failed reconnect counts as the second failure.
        return await self._handle_stt_failure(event)

    async def _fail_session(
        self, code: str, message: str, filler_id: str | None = None
    ) -> None:
        if self._stop_event.is_set():
            return
        logger.warning(
            "session_end session_id=%s code=%s", self.session_id, code
        )
        self._inactivity_prompted = False
        try:
            await self.transport.send_event(
                ServerError(code=code, message=message, fatal=True)
            )
            if filler_id is not None:
                await self._play_pcm(
                    self.turn_id, self.fillers.get(filler_id)
                )
            await self.transport.close(code=1000, reason=code)
        finally:
            # Signal the supervisor only after the terminal frames are out.
            self._stop_event.set()

    async def _inactivity_tick(self) -> None:
        now = time.perf_counter()
        if (
            self._session_started_at is not None
            and self.max_session_s > 0
            and now - self._session_started_at >= self.max_session_s
        ):
            await self._fail_session(
                "session_timeout", "session time limit reached"
            )
            return
        if self._state not in ("idle", "listening"):
            return
        if self._idle_since is None:
            self._idle_since = now
            return
        if not self._inactivity_prompted:
            if now - self._idle_since >= self.INACTIVITY_PROMPT_S:
                self._inactivity_prompted = True
                self._hangup_at = now + self.INACTIVITY_HANGUP_S
                await self._play_pcm(
                    self.turn_id, self.fillers.get("still_there")
                )
            return
        if now >= self._hangup_at:
            await self._fail_session(
                "session_timeout", "caller went silent"
            )
