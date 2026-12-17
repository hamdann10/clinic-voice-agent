"""ElevenLabs streaming TTS client (drop-in for ``SarvamTTSClient``).

Two streaming protocols, picked from the model id:

* ``eleven_v3*`` / ``eleven_v4*`` models only exist on the Text-to-Dialogue
  WebSocket (``/v1/text-to-dialogue/stream-input``); the realtime TTS
  ``stream-input`` endpoint rejects them with HTTP 400.
* Older realtime models (``eleven_flash_v2_5``, ``eleven_turbo_v2_5``, ...)
  keep the original ``/v1/text-to-speech/{voice_id}/stream-input`` flow.

One WebSocket per utterance, with an optional warmed spare so the next turn
skips the handshake. Audio is requested as raw 24 kHz PCM16 (``pcm_24000``) so
frames go straight to the browser ``pcm-player`` with no resampling, decoding,
or background mixing.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
from contextlib import suppress
from typing import AsyncIterator, Literal

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from app.config import ClinicConfig
from app.speech.audio_format import AudioFormat
from app.speech.tts_sarvam import TTSError

logger = logging.getLogger(__name__)

TTS_WS_URL = "wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input"
DIALOGUE_WS_URL = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
ELEVENLABS_REST_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
DEFAULT_MODEL_ID = "eleven_v4_turbo"
DIALOGUE_MODEL_PREFIXES = ("eleven_v3", "eleven_v4")
DIALOGUE_LANGUAGE_CODE = "ml"
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_FORMAT = "pcm_24000"
MAX_TEXT_CHARS = 2500
FIRST_AUDIO_TIMEOUT_S = 8.0
# ElevenLabs closes an idle stream-input socket once its input timeout fires
# (normally ~15 s). Reopen proactively before sending new text on a stale
# socket, and retry one pre-audio failure transparently.
IDLE_RECONNECT_S = 15.0
# Lower than the [120, 160, 250, 290] default: short clinic replies should
# start speaking as soon as the first clause arrives.
CHUNK_LENGTH_SCHEDULE = [50, 120, 200, 260]

_SPEED_MIN = 0.7
_SPEED_MAX = 1.2

# Steady, professional clinic delivery: high stability keeps the read calm and
# suppresses breathy, sigh-like variation between turns.
VOICE_STABILITY = 0.65
VOICE_SIMILARITY_BOOST = 0.80
VOICE_STYLE = 0.0


def _ascii(value: object) -> str:
    """Keep every log payload encodable on a Windows cp1252 console."""
    return str(value).encode("ascii", "backslashreplace").decode("ascii")


def _paced_speed(pace: float) -> float:
    return max(_SPEED_MIN, min(_SPEED_MAX, pace))


def uses_dialogue_protocol(model_id: str) -> bool:
    """True for models that only speak the Text-to-Dialogue WebSocket."""
    return model_id.startswith(DIALOGUE_MODEL_PREFIXES)


def build_stream_url(
    voice_id: str,
    model_id: str = DEFAULT_MODEL_ID,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    language_code: str = DIALOGUE_LANGUAGE_CODE,
) -> str:
    if uses_dialogue_protocol(model_id):
        return (
            f"{DIALOGUE_WS_URL}"
            f"?model_id={model_id}&output_format=pcm_{sample_rate}"
            f"&language_code={language_code}"
        )
    return (
        f"{TTS_WS_URL.format(voice_id=voice_id)}"
        f"?model_id={model_id}&output_format=pcm_{sample_rate}"
    )


def build_dialogue_init_message(voice_id: str) -> dict:
    """First frame for the Text-to-Dialogue socket: voices + steady settings."""
    return {
        "voices": [voice_id],
        "voice_settings": {
            "stability": VOICE_STABILITY,
            "similarity_boost": VOICE_SIMILARITY_BOOST,
            "style": VOICE_STYLE,
        },
    }


def build_init_message(cfg: ClinicConfig) -> dict:
    """First frame for the realtime TTS socket (``{"text": " "}`` BOS)."""
    return {
        "text": " ",
        "voice_settings": {
            "stability": VOICE_STABILITY,
            "similarity_boost": VOICE_SIMILARITY_BOOST,
            "style": VOICE_STYLE,
            "use_speaker_boost": True,
            "speed": _paced_speed(cfg.speech.tts_pace),
        },
        "generation_config": {"chunk_length_schedule": CHUNK_LENGTH_SCHEDULE},
    }


def describe_handshake_failure(
    exc: InvalidStatus, *, model_id: str = ""
) -> str:
    """ASCII-safe ``model=... http_<status> <reason>: <body>`` summary."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    reason = getattr(response, "reason_phrase", "") or ""
    body = getattr(response, "body", b"") or b""
    if isinstance(body, (bytes, bytearray)):
        body_text = bytes(body).decode("utf-8", "replace")
    else:
        body_text = str(body)
    body_text = " ".join(body_text.split())[:300]
    prefix = f"model={model_id} " if model_id else ""
    detail = _ascii(f"{prefix}http_{status} {reason}: {body_text}".strip())
    logger.error("elevenlabs_ws_handshake_failed %s", detail)
    return detail


def parse_elevenlabs_message(
    raw: str,
) -> tuple[Literal["audio", "final", "error", "other"], bytes | str | None]:
    """Map one server frame to ``(kind, payload)``; never raises."""
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return "other", None
    if not isinstance(message, dict):
        return "other", None

    error = message.get("error")
    if error:
        return "error", error if isinstance(error, str) else json.dumps(error)

    encoded = message.get("audio")
    if isinstance(encoded, str) and encoded:
        try:
            return "audio", base64.b64decode(encoded)
        except (binascii.Error, ValueError):
            return "other", None

    if (
        message.get("isFinal") is True
        or message.get("is_final") is True
        or message.get("is_final_audio_for_turn") is True
    ):
        return "final", None

    return "other", None


class _RetryableTTSFailure(TTSError):
    """Pre-audio socket failure that may be retried on a fresh connection."""


class _StaleSocket(Exception):
    """Raised when a socket has been idle too long before sending text."""

    def __init__(self, next_index: int) -> None:
        super().__init__("stale_socket")
        self.next_index = next_index


class _ReplayableTextStream:
    """Buffer text chunks so a retry can resend everything from the start."""

    def __init__(self, source: AsyncIterator[str]) -> None:
        self._source = source
        self._chunks: list[str] = []
        self._done = False
        self._error: BaseException | None = None
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = asyncio.create_task(
            self._read()
        )

    async def _read(self) -> None:
        try:
            async for chunk in self._source:
                self._chunks.append(chunk)
                self._wake.set()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - replay reader boundary
            self._error = exc
        finally:
            self._done = True
            self._wake.set()

    async def get(self, index: int) -> str | None:
        while True:
            if index < len(self._chunks):
                return self._chunks[index]
            if self._error is not None:
                raise self._error
            if self._done:
                return None
            self._wake.clear()
            if (
                index < len(self._chunks)
                or self._done
                or self._error is not None
            ):
                continue
            await self._wake.wait()

    async def aclose(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        close = getattr(self._source, "aclose", None)
        if close is not None:
            with suppress(asyncio.CancelledError, Exception):
                await close()


class ElevenLabsTTSClient:
    def __init__(
        self,
        api_key: str,
        cfg: ClinicConfig,
        fmt: AudioFormat,
        *,
        voice_id: str,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        if fmt.sample_rate != OUTPUT_SAMPLE_RATE:
            raise ValueError(
                f"ElevenLabs PCM output is {OUTPUT_SAMPLE_RATE} Hz, "
                f"got {fmt.sample_rate}"
            )
        if not voice_id:
            raise ValueError("ElevenLabs voice_id is required")
        self._api_key = api_key
        self._cfg = cfg
        self._fmt = fmt
        self._voice_id = voice_id
        self._model_id = model_id
        self._dialogue = uses_dialogue_protocol(model_id)
        self._spare: ClientConnection | None = None
        self._warm_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._last_text_sent_at: float | None = None
        self._ws_last_text_sent_at: dict[int, float] = {}

    def _url(self) -> str:
        return build_stream_url(self._voice_id, self._model_id)

    def _mark_text_sent(self, ws: ClientConnection) -> None:
        now = time.monotonic()
        self._last_text_sent_at = now
        self._ws_last_text_sent_at[id(ws)] = now

    def _ws_is_idle(self, ws: ClientConnection) -> bool:
        last = self._ws_last_text_sent_at.get(id(ws))
        if last is None:
            # A connection without an activity stamp is not trusted as fresh.
            return True
        return (time.monotonic() - last) >= IDLE_RECONNECT_S

    async def _open(self) -> ClientConnection:
        try:
            ws = await connect(
                self._url(),
                additional_headers={"xi-api-key": self._api_key},
                max_size=2**20,
                open_timeout=10,
                ping_interval=20,
                ping_timeout=10,
            )
        except InvalidStatus as exc:
            # Surface the HTTP status and body: auth, quota and voice_id
            # problems are otherwise a bare "HTTP 400".
            raise TTSError(
                describe_handshake_failure(exc, model_id=self._model_id)
            ) from exc
        except OSError as exc:
            raise TTSError(f"connect_failed: {_ascii(exc)}") from exc
        try:
            if self._dialogue:
                init = build_dialogue_init_message(self._voice_id)
            else:
                init = build_init_message(self._cfg)
            await ws.send(json.dumps(init))
            # The initial handshake is enough activity to keep the socket
            # fresh; a spare older than IDLE_RECONNECT_S will be replaced.
            self._mark_text_sent(ws)
        except Exception:
            await self._close_ws(ws)
            raise
        return ws

    async def _close_ws(self, ws: ClientConnection) -> None:
        self._ws_last_text_sent_at.pop(id(ws), None)
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - best effort
            pass

    async def _drop_spare_locked(self) -> None:
        ws, self._spare = self._spare, None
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
            self._spare = None
            return ws

    def _schedule_warm(self) -> None:
        if self._closed or self._spare is not None:
            return
        if self._warm_task is not None and not self._warm_task.done():
            return
        self._warm_task = asyncio.create_task(self.warm())

    async def warm(self) -> None:
        """Open and initialise one spare connection for the next turn."""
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
                self._spare = await self._open()
            except Exception:  # noqa: BLE001 - warming is best effort
                return

    async def _acquire_socket(self) -> ClientConnection:
        ws = await self._take_spare()
        if ws is not None and self._ws_is_idle(ws):
            logger.info("elevenlabs_ws_idle_reconnect")
            await self._close_ws(ws)
            ws = None
        if ws is None:
            ws = await self._open()
        return ws

    async def _pump_text(
        self,
        ws: ClientConnection,
        reader: _ReplayableTextStream,
        flush_sent: asyncio.Event,
        start_index: int = 0,
    ) -> None:
        index = start_index
        while True:
            chunk = await reader.get(index)
            if chunk is None:
                break
            text = (chunk or "").strip()
            if text:
                if self._ws_is_idle(ws):
                    # The chunk at ``index`` has not been sent yet; leave it
                    # for the fresh socket so no text is dropped.
                    raise _StaleSocket(index)
                if len(text) > MAX_TEXT_CHARS:
                    raise TTSError("text_too_long")
                if self._dialogue:
                    # Text-to-Dialogue: each input names the voice it belongs to.
                    await ws.send(
                        json.dumps(
                            {
                                "inputs": [
                                    {
                                        "text": f"{text} ",
                                        "voice_id": self._voice_id,
                                    }
                                ]
                            }
                        )
                    )
                else:
                    # Realtime TTS expects each text message to end with a space.
                    await ws.send(json.dumps({"text": f"{text} "}))
                self._mark_text_sent(ws)
            index += 1
        if self._dialogue:
            # Flushes the remaining audio and ends the turn.
            flush_sent.set()
            await ws.send(json.dumps({"close_socket": True}))
        else:
            # Empty text closes the context and flushes the last audio.
            flush_sent.set()
            await ws.send(json.dumps({"text": ""}))

    async def _stream_once(
        self,
        ws: ClientConnection,
        reader: _ReplayableTextStream,
        start_index: int,
    ) -> AsyncIterator[bytes]:
        # Set once the flush frame is on the wire, so a plain socket close
        # afterwards is the normal end of a turn rather than an error.
        flush_sent = asyncio.Event()
        send_task: asyncio.Task[None] | None = asyncio.create_task(
            self._pump_text(ws, reader, flush_sent, start_index)
        )
        recv_task: asyncio.Task[str] = asyncio.create_task(ws.recv())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + FIRST_AUDIO_TIMEOUT_S
        first_audio = True
        try:
            while True:
                pending = {recv_task}
                if send_task is not None and not send_task.done():
                    pending.add(send_task)
                timeout = (
                    max(0.0, deadline - loop.time()) if first_audio else None
                )
                done, _ = await asyncio.wait(
                    pending,
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    raise TTSError("first_audio_timeout")

                if send_task is not None and send_task in done:
                    send_error = send_task.exception()
                    if send_error is not None:
                        if isinstance(send_error, (_StaleSocket, TTSError)):
                            raise send_error
                        if isinstance(send_error, ConnectionClosed):
                            detail = (
                                f"connection_closed: {_ascii(send_error)}"
                            )
                            if first_audio:
                                raise _RetryableTTSFailure(
                                    detail
                                ) from send_error
                            raise TTSError(detail) from send_error
                        raise TTSError(
                            f"send_failed: {send_error}"
                        ) from send_error
                    send_task = None

                if recv_task not in done:
                    continue
                try:
                    raw = recv_task.result()
                except ConnectionClosed as exc:
                    # A close after the flush is normal only once audio was
                    # delivered; a pre-audio drop retries on a fresh socket.
                    if flush_sent.is_set() and not first_audio:
                        return
                    detail = f"connection_closed: {_ascii(exc)}"
                    if first_audio:
                        raise _RetryableTTSFailure(detail) from exc
                    raise TTSError(detail) from exc
                recv_task = asyncio.create_task(ws.recv())

                kind, payload = parse_elevenlabs_message(raw)
                if kind == "audio":
                    if payload:
                        first_audio = False
                        yield payload
                elif kind == "final":
                    return
                elif kind == "error":
                    detail = _ascii(payload)
                    if "input_timeout_exceeded" in detail.lower():
                        raise _RetryableTTSFailure(detail)
                    logger.error("elevenlabs_ws_error %s", detail)
                    raise TTSError(detail)
        finally:
            for task in (send_task, recv_task):
                if task is None:
                    continue
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            await self._close_ws(ws)

    async def synthesize_stream(
        self, text_chunks: AsyncIterator[str]
    ) -> AsyncIterator[bytes]:
        if self._closed:
            raise TTSError("client_closed")

        reader = _ReplayableTextStream(text_chunks)
        reconnects_used = 0
        proactive_reconnects = 0
        start_index = 0
        yielded_audio = False
        try:
            while True:
                try:
                    ws = await self._acquire_socket()
                except TTSError:
                    raise
                except Exception as exc:  # noqa: BLE001 - boundary
                    raise TTSError(f"connect_failed: {exc}") from exc
                self._schedule_warm()

                inner = self._stream_once(ws, reader, start_index)
                try:
                    try:
                        async for pcm in inner:
                            yielded_audio = True
                            yield pcm
                        return
                    except _StaleSocket as stale:
                        proactive_reconnects += 1
                        if proactive_reconnects > 2:
                            raise TTSError("stale_socket") from stale
                        logger.info("elevenlabs_ws_idle_reconnect")
                        # Before any audio, replay the buffered text on the
                        # fresh socket; after audio, continue with what is left.
                        start_index = (
                            stale.next_index if yielded_audio else 0
                        )
                        continue
                    except _RetryableTTSFailure as exc:
                        if not yielded_audio and reconnects_used < 1:
                            reconnects_used += 1
                            logger.warning(
                                "elevenlabs_ws_reconnect reason=%s",
                                _ascii(str(exc))[:120],
                            )
                            start_index = 0
                            continue
                        logger.error(
                            "elevenlabs_ws_error %s",
                            _ascii(str(exc))[:200],
                        )
                        raise TTSError(str(exc)) from exc
                finally:
                    with suppress(asyncio.CancelledError, Exception):
                        await inner.aclose()
        finally:
            await reader.aclose()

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


async def synthesize_elevenlabs_pcm(
    api_key: str,
    text: str,
    voice_id: str,
    model_id: str = DEFAULT_MODEL_ID,
    *,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    speed: float = 1.0,
    stability: float = VOICE_STABILITY,
    similarity_boost: float = VOICE_SIMILARITY_BOOST,
    style: float = VOICE_STYLE,
    timeout_s: float = 30.0,
) -> bytes:
    """Synthesize one short text via REST; returns raw PCM16 at ``sample_rate``."""
    if sample_rate not in (16000, 22050, 24000, 44100):
        raise TTSError(f"unsupported_sample_rate: {sample_rate}")
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
            "style": style,
            "speed": _paced_speed(speed),
        },
    }
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(
                f"{ELEVENLABS_REST_URL.format(voice_id=voice_id)}"
                f"?output_format=pcm_{sample_rate}",
                headers={"xi-api-key": api_key},
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise TTSError(f"request_failed: {exc}") from exc

    if response.status_code >= 400:
        raise TTSError(f"{response.status_code}: {response.text[:200]}")
    if not response.content:
        raise TTSError("empty_audio")
    return response.content
