"""Sarvam streaming TTS client (SPEC §2.6).

One WebSocket per utterance. ``warm()`` keeps a configured spare connection so
the next turn skips the handshake; ``synthesize_stream`` always closes its
connection in ``finally`` so a cancelled turn cannot leak stale audio.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from contextlib import suppress
from typing import AsyncIterator, Literal, Protocol

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from app.config import ClinicConfig
from app.speech.audio_format import AudioFormat, strip_wav_header

TTS_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"
TTS_REST_URL = "https://api.sarvam.ai/text-to-speech"

MAX_TEXT_CHARS = 2500
FIRST_AUDIO_TIMEOUT_S = 8.0
KEEPALIVE_INTERVAL_S = 30.0
TTS_SAMPLE_RATE = 24000
TTS_TEMPERATURE = 0.65
TTS_PITCH = -0.05


class TTSError(Exception):
    ...


class TTSClient(Protocol):
    async def warm(self) -> None:
        ...

    def synthesize_stream(
        self, text_chunks: AsyncIterator[str]
    ) -> AsyncIterator[bytes]:
        ...

    async def aclose(self) -> None:
        ...


def _resolve_speaker(model: str, configured: str) -> str:
    """Pick the voice that matches the configured Sarvam TTS model."""
    if model == "bulbul:v4-flash":
        return "simran_en_customer"
    if model == "bulbul:v3":
        return "priya"
    return configured


def build_tts_config_message(cfg: ClinicConfig, fmt: AudioFormat) -> dict:
    """Build the mandatory first message sent after the WebSocket opens."""
    return {
        "type": "config",
        "data": {
            "language_code": cfg.speech.language_code,
            "speaker": _resolve_speaker(
                cfg.speech.tts_model, cfg.speech.tts_speaker
            ),
            "pace": cfg.speech.tts_pace,
            "temperature": TTS_TEMPERATURE,
            "pitch": TTS_PITCH,
            # v1 output is fixed at 24 kHz to match the browser player.
            "speech_sample_rate": str(TTS_SAMPLE_RATE),
            "output_audio_codec": fmt.encoding,
            "enable_preprocessing": True,
            "min_buffer_size": 30,
            "max_chunk_length": 150,
        },
    }


def parse_tts_message(
    raw: str,
) -> tuple[Literal["audio", "final", "error", "other"], bytes | str | None]:
    """Map one server frame to ``(kind, payload)``; never raises."""
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return "other", None
    if not isinstance(message, dict):
        return "other", None

    msg_type = message.get("type")
    data = message.get("data")
    if not isinstance(data, dict):
        data = {}

    if msg_type == "audio":
        encoded = data.get("audio")
        if not isinstance(encoded, str):
            return "other", None
        try:
            return "audio", base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return "other", None

    if msg_type == "event":
        event_type = data.get("event_type")
        if event_type == "final":
            return "final", None
        return "other", event_type

    if msg_type == "error":
        code = data.get("code", "error")
        text = data.get("message", "")
        return "error", f"{code}: {text}"

    return "other", None


class SarvamTTSClient:
    def __init__(
        self, api_key: str, cfg: ClinicConfig, fmt: AudioFormat
    ) -> None:
        self._api_key = api_key
        self._cfg = cfg
        self._fmt = fmt
        self._spare: ClientConnection | None = None
        self._spare_ping: asyncio.Task[None] | None = None
        self._warm_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    def _url(self) -> str:
        model = self._cfg.speech.tts_model
        return f"{TTS_WS_URL}?model={model}&send_completion_event=true"

    async def _open(self) -> ClientConnection:
        ws = await connect(
            self._url(),
            additional_headers={"Api-Subscription-Key": self._api_key},
            max_size=2**20,
            open_timeout=10,
            ping_interval=None,
        )
        try:
            await ws.send(
                json.dumps(build_tts_config_message(self._cfg, self._fmt))
            )
        except Exception:
            await self._close_ws(ws)
            raise
        return ws

    async def _keepalive(self, ws: ClientConnection) -> None:
        try:
            while True:
                await asyncio.sleep(KEEPALIVE_INTERVAL_S)
                await ws.send(json.dumps({"type": "ping"}))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a dead spare is simply discarded
            return

    async def _close_ws(self, ws: ClientConnection) -> None:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - best effort
            pass

    async def _drop_spare_locked(self) -> None:
        ping, self._spare_ping = self._spare_ping, None
        ws, self._spare = self._spare, None
        if ping is not None:
            ping.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await ping
        if ws is not None:
            await self._close_ws(ws)

    async def _take_spare(self) -> ClientConnection | None:
        async with self._lock:
            ws = self._spare
            if ws is None:
                return None
            if ws.state is not State.OPEN:
                await self._drop_spare_locked()
                return None
            ping, self._spare_ping = self._spare_ping, None
            self._spare = None
            if ping is not None:
                ping.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await ping
            return ws

    def _schedule_warm(self) -> None:
        if self._closed or self._spare is not None:
            return
        if self._warm_task is not None and not self._warm_task.done():
            return
        self._warm_task = asyncio.create_task(self.warm())

    async def warm(self) -> None:
        """Open and configure one spare connection for the next turn."""
        if self._closed:
            return
        async with self._lock:
            if self._closed:
                return
            if self._spare is not None:
                if self._spare.state is State.OPEN:
                    return
                await self._drop_spare_locked()
            try:
                ws = await self._open()
            except Exception:  # noqa: BLE001 - warming is best effort
                return
            self._spare = ws
            self._spare_ping = asyncio.create_task(self._keepalive(ws))

    async def synthesize_stream(
        self, text_chunks: AsyncIterator[str]
    ) -> AsyncIterator[bytes]:
        if self._closed:
            raise TTSError("client_closed")

        ws = await self._take_spare()
        if ws is None:
            try:
                ws = await self._open()
            except TTSError:
                raise
            except Exception as exc:  # noqa: BLE001 - boundary
                raise TTSError(f"connect_failed: {exc}") from exc

        self._schedule_warm()
        try:
            async for chunk in text_chunks:
                if not chunk:
                    continue
                if len(chunk) > MAX_TEXT_CHARS:
                    raise TTSError("text_too_long")
                await ws.send(
                    json.dumps({"type": "text", "data": {"text": chunk}})
                )
            await ws.send(json.dumps({"type": "flush"}))

            first_audio = True
            while True:
                try:
                    if first_audio:
                        raw = await asyncio.wait_for(
                            ws.recv(), FIRST_AUDIO_TIMEOUT_S
                        )
                    else:
                        raw = await ws.recv()
                except asyncio.TimeoutError as exc:
                    raise TTSError("first_audio_timeout") from exc
                except ConnectionClosed as exc:
                    raise TTSError(f"connection_closed: {exc}") from exc

                kind, payload = parse_tts_message(raw)
                if kind == "audio":
                    pcm = strip_wav_header(payload)  # type: ignore[arg-type]
                    if pcm:
                        first_audio = False
                        yield pcm
                elif kind == "final":
                    return
                elif kind == "error":
                    raise TTSError(str(payload))
        finally:
            await self._close_ws(ws)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        task, self._warm_task = self._warm_task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        async with self._lock:
            await self._drop_spare_locked()


async def synthesize_rest_wav(
    api_key: str,
    text: str,
    cfg: ClinicConfig,
    sample_rate: int = TTS_SAMPLE_RATE,
) -> bytes:
    """Synthesize one short text through the REST API; returns WAV bytes."""
    payload = {
        "text": text,
        "target_language_code": cfg.speech.language_code,
        "speaker": _resolve_speaker(
            cfg.speech.tts_model, cfg.speech.tts_speaker
        ),
        "model": cfg.speech.tts_model,
        "pace": cfg.speech.tts_pace,
        "temperature": TTS_TEMPERATURE,
        "pitch": TTS_PITCH,
        "speech_sample_rate": sample_rate,
        "enable_preprocessing": True,
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                TTS_REST_URL,
                headers={"api-subscription-key": api_key},
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise TTSError(f"request_failed: {exc}") from exc

    if response.status_code >= 400:
        raise TTSError(f"{response.status_code}: {response.text[:200]}")
    try:
        audios = response.json()["audios"]
        return base64.b64decode(audios[0])
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        binascii.Error,
    ) as exc:
        raise TTSError(f"invalid_response: {response.text[:200]}") from exc
