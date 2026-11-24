"""Sarvam realtime streaming STT client (SPEC §2.6).

The client owns one WebSocket per connection, buffers caller audio into 100 ms
frames, and exposes a small event stream of VAD/transcript/error dataclasses so
the orchestrator never sees raw wire JSON.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator, Protocol
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from app.config import ClinicConfig
from app.speech.audio_format import AudioFormat

logger = logging.getLogger(__name__)

STT_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

AUDIO_FRAME_MS = 100
PING_INTERVAL_S = 20.0


@dataclass(frozen=True)
class STTSpeechStarted:
    utterance_idx: int


@dataclass(frozen=True)
class STTSpeechEnded:
    utterance_idx: int


@dataclass(frozen=True)
class STTPartial:
    utterance_idx: int
    text: str


@dataclass(frozen=True)
class STTFinal:
    utterance_idx: int
    text: str


@dataclass(frozen=True)
class STTFailure:
    code: str
    message: str
    fatal: bool


STTEvent = (
    STTSpeechStarted | STTSpeechEnded | STTPartial | STTFinal | STTFailure
)


class STTClient(Protocol):
    async def connect(self) -> None:
        ...

    async def send_audio(self, chunk: bytes) -> None:
        ...

    def events(self) -> AsyncIterator[STTEvent]:
        ...

    async def close(self) -> None:
        ...


def build_stt_url(cfg: ClinicConfig, fmt: AudioFormat) -> str:
    params = {
        "language_code": cfg.speech.language_code,
        "model": cfg.speech.stt_model,
        "mode": cfg.speech.stt_mode,
        "stream_type": cfg.speech.stt_stream_type,
        "endpointing": "vad",
        "encoding": fmt.encoding,
        "sample_rate": fmt.sample_rate,
        "threshold": cfg.speech.stt_vad_threshold,
        "silence_duration_ms": cfg.speech.stt_silence_duration_ms,
        "min_speech_duration_ms": cfg.speech.stt_min_speech_duration_ms,
        "keyterms": json.dumps(cfg.keyterms, ensure_ascii=False),
    }
    return f"{STT_URL}?{urlencode(params)}"


def _utterance_idx(message: dict) -> int:
    try:
        return int(message.get("utterance_idx", 0))
    except (TypeError, ValueError):
        return 0


def parse_stt_message(raw: str) -> STTEvent | None:
    """Map one server frame to an ``STTEvent``; unknown events return ``None``."""
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(message, dict):
        return None

    event = message.get("event")
    if event == "vad.speech_start":
        return STTSpeechStarted(_utterance_idx(message))
    if event == "vad.speech_end":
        return STTSpeechEnded(_utterance_idx(message))
    if event == "transcript.partial":
        return STTPartial(
            _utterance_idx(message), str(message.get("text", ""))
        )
    if event == "transcript.final":
        return STTFinal(
            _utterance_idx(message), str(message.get("text", ""))
        )
    if event == "error":
        return STTFailure(
            code=str(message.get("code", "unknown")),
            message=str(message.get("message", "")),
            fatal=bool(message.get("is_fatal", False)),
        )
    return None


class SarvamSTTClient:
    def __init__(
        self, api_key: str, cfg: ClinicConfig, fmt: AudioFormat
    ) -> None:
        self._api_key = api_key
        self._cfg = cfg
        self._fmt = fmt
        self._ws: ClientConnection | None = None
        self._ping_task: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()
        self._buffer = bytearray()
        self._frame_bytes = fmt.bytes_for_ms(AUDIO_FRAME_MS)

    def _url(self) -> str:
        return build_stt_url(self._cfg, self._fmt)

    async def connect(self) -> None:
        if self._ws is not None:
            return
        ws = await connect(
            self._url(),
            additional_headers={"Api-Subscription-Key": self._api_key},
            max_size=2**20,
            open_timeout=10,
            ping_interval=None,
        )
        self._ws = ws
        self._ping_task = asyncio.create_task(self._ping_loop(ws))

    async def _ping_loop(self, ws: ClientConnection) -> None:
        try:
            while True:
                await asyncio.sleep(PING_INTERVAL_S)
                async with self._send_lock:
                    await ws.send(json.dumps({"event": "ping"}))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the reader will surface closure
            return

    async def _send_frame(self, frame: bytes) -> None:
        ws = self._ws
        if ws is None:
            raise RuntimeError("STT client is not connected")
        payload = {
            "event": "audio_input",
            "audio": base64.b64encode(frame).decode("ascii"),
        }
        async with self._send_lock:
            await ws.send(json.dumps(payload))

    async def send_audio(self, chunk: bytes) -> None:
        if self._ws is None:
            raise RuntimeError("STT client is not connected")
        self._buffer.extend(chunk)
        while len(self._buffer) >= self._frame_bytes:
            frame = bytes(self._buffer[: self._frame_bytes])
            del self._buffer[: self._frame_bytes]
            await self._send_frame(frame)

    async def events(self) -> AsyncIterator[STTEvent]:
        ws = self._ws
        if ws is None:
            raise RuntimeError("STT client is not connected")
        try:
            async for raw in ws:
                event = parse_stt_message(raw)
                if event is not None:
                    yield event
                else:
                    logger.debug("stt_ignored_event %s", raw[:120])
        except ConnectionClosed as exc:
            if exc.code == 4000:
                yield STTFailure(
                    "invalid_config",
                    "unsupported sample_rate (close code 4000)",
                    True,
                )
            else:
                yield STTFailure(
                    "connection_closed", str(exc), True
                )

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        ping, self._ping_task = self._ping_task, None
        if ping is not None:
            ping.cancel()
            try:
                await ping
            except (asyncio.CancelledError, Exception):
                pass
        if ws is None:
            return
        try:
            if self._buffer:
                frame = bytes(self._buffer)
                self._buffer.clear()
                payload = {
                    "event": "audio_input",
                    "audio": base64.b64encode(frame).decode("ascii"),
                }
                await ws.send(json.dumps(payload))
            await ws.send(json.dumps({"event": "end"}))
        except Exception:  # noqa: BLE001 - best effort on a dying socket
            pass
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - best effort
            pass
